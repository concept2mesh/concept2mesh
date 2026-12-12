"""Branch 2: Headless Blender auto-retopology (Decimate) + Smart UV + Cycles Texture Baking.

Invoked by ``concept2mesh optimize`` via::

    blender --background --python blender_retopo.py -- <mesh_path> <out_dir> <target_tris> <bake_res> [bake_ao]

Steps performed inside headless Blender:
1. Import ``.glb`` / ``.gltf`` / ``.fbx`` / ``.obj`` / ``.stl`` / ``.ply``.
2. Join imported meshes into ``high_poly``, duplicate to ``low_poly``.
3. Decimate ``low_poly`` to ``target_tris`` via a ``DECIMATE`` (Collapse) modifier.
4. Unwrap ``low_poly`` using ``Smart UV Project``.
5. Configure Cycles on CPU and bake ``NORMAL``, ``DIFFUSE`` (color only), and optionally
   ``AO`` from ``high_poly`` -> ``low_poly`` (``use_selected_to_active=True``) with
   auto-scaled cage extrusion and ray distance.
6. Save baked textures, pack them into the material, remove ``high_poly``, and export
   ``optimized.glb`` (+ ``optimized.blend`` and ``optimize_report.json``).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import addon_utils
import bpy
from mathutils import Vector


def _parse_args() -> tuple[Path, Path, int, int, bool]:
    if "--" not in sys.argv:
        raise SystemExit(
            "Usage: blender --background --python blender_retopo.py -- "
            "<mesh_path> <out_dir> <target_tris> <bake_res> [bake_ao]"
        )
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) < 4:
        raise SystemExit(
            "Expected at least 4 arguments after `--`: <mesh_path> <out_dir> <target_tris> <bake_res>"
        )
    mesh_path = Path(args[0]).resolve()
    out_dir = Path(args[1]).resolve()
    target_tris = int(args[2])
    bake_res = int(args[3])
    bake_ao = args[4].lower() in ("1", "true", "yes") if len(args) >= 5 else True
    return mesh_path, out_dir, target_tris, bake_res, bake_ao


def _ensure_addons() -> None:
    for mod_name in ("io_scene_gltf2", "io_scene_fbx"):
        try:
            addon_utils.enable(mod_name, default_set=False, persistent=False)
        except Exception:
            pass


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)


def _import_mesh(mesh_path: Path) -> list[bpy.types.Object]:
    ext = mesh_path.suffix.lower()
    before = set(bpy.data.objects)

    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(mesh_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(mesh_path))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(mesh_path))
        else:
            bpy.ops.import_scene.obj(filepath=str(mesh_path))
    elif ext == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=str(mesh_path))
        else:
            bpy.ops.import_mesh.stl(filepath=str(mesh_path))
    elif ext == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=str(mesh_path))
        else:
            bpy.ops.import_mesh.ply(filepath=str(mesh_path))
    else:
        raise ValueError(
            f"Unsupported mesh format {ext!r}. Supported formats: .glb, .gltf, .fbx, .obj, .stl, .ply"
        )

    bpy.context.view_layer.update()
    imported_meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not imported_meshes:
        raise RuntimeError(f"No mesh objects were found after importing {mesh_path}")
    return imported_meshes


def _select_only(objects: list[bpy.types.Object], active: bpy.types.Object | None = None) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active
    elif objects:
        bpy.context.view_layer.objects.active = objects[0]


def _count_tris(mesh: bpy.types.Mesh) -> int:
    return sum(max(0, len(poly.vertices) - 2) for poly in mesh.polygons)


def _ensure_source_material(obj: bpy.types.Object) -> None:
    """Guarantee ``high_poly`` has a valid Principled BSDF so Cycles DIFFUSE baking works."""
    if obj.data.materials and any(m is not None for m in obj.data.materials):
        return
    mat = bpy.data.materials.new(name="HighPoly_Default")
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.7, 0.7, 0.7, 1.0)
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.8
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _bbox_diagonal(obj: bpy.types.Object) -> float:
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    min_v = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    max_v = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return float((max_v - min_v).length)


def _configure_cycles_cpu(scene: bpy.types.Scene, samples: int = 16) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = True
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = False


def _create_bake_image(name: str, res: int, *, non_color: bool) -> bpy.types.Image:
    img = bpy.data.images.new(name=name, width=res, height=res, alpha=False)
    img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
    return img


def _run_bake(
    high_poly: bpy.types.Object,
    low_poly: bpy.types.Object,
    tex_node: bpy.types.ShaderNodeTexImage,
    node_tree: bpy.types.NodeTree,
    *,
    bake_type: str,
    cage_extrusion: float,
    max_ray_distance: float,
    pass_filter: set[str] | None = None,
) -> None:
    for node in node_tree.nodes:
        node.select = False
    tex_node.select = True
    node_tree.nodes.active = tex_node

    _select_only([high_poly, low_poly], active=low_poly)

    kwargs: dict[str, object] = {
        "type": bake_type,
        "use_selected_to_active": True,
        "cage_extrusion": cage_extrusion,
        "max_ray_distance": max_ray_distance,
        "margin": 16,
        "use_clear": True,
    }
    if pass_filter is not None:
        kwargs["pass_filter"] = pass_filter

    bpy.ops.object.bake(**kwargs)


def optimize_mesh(
    mesh_path: Path,
    out_dir: Path,
    target_tris: int,
    bake_res: int,
    bake_ao: bool = True,
) -> None:
    if target_tris < 4:
        raise ValueError(f"target_tris must be >= 4, got {target_tris}")
    if bake_res < 64:
        raise ValueError(f"bake_res must be >= 64, got {bake_res}")

    _ensure_addons()
    _clear_scene()

    imported_meshes = _import_mesh(mesh_path)

    # Clear parenting while preserving world transforms before joining
    for obj in imported_meshes:
        if obj.parent is not None:
            world_mat = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = world_mat

    _select_only(imported_meshes, active=imported_meshes[0])
    if len(imported_meshes) > 1:
        bpy.ops.object.join()

    high_poly = bpy.context.view_layer.objects.active
    high_poly.name = "high_poly"
    _select_only([high_poly], active=high_poly)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    _ensure_source_material(high_poly)

    # Duplicate high_poly -> low_poly
    low_poly = high_poly.copy()
    low_poly.data = high_poly.data.copy()
    low_poly.name = "low_poly"
    bpy.context.scene.collection.objects.link(low_poly)

    original_tris = _count_tris(low_poly.data)

    # Decimate low_poly to strict triangle budget
    if original_tris > target_tris:
        ratio = max(0.005, min(1.0, target_tris / float(original_tris)))
        decimate = low_poly.modifiers.new(name="Concept2Mesh_Decimate", type="DECIMATE")
        decimate.decimate_type = "COLLAPSE"
        decimate.ratio = ratio
        decimate.use_collapse_triangulate = True

        _select_only([low_poly], active=low_poly)
        bpy.ops.object.modifier_apply(modifier=decimate.name)

    optimized_tris = _count_tris(low_poly.data)

    # Smart UV Project on low_poly
    if not low_poly.data.uv_layers:
        low_poly.data.uv_layers.new(name="UVMap")
    low_poly.data.uv_layers.active_index = 0

    _select_only([low_poly], active=low_poly)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(66.0),
        island_margin=0.02,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=False,
    )
    bpy.ops.object.mode_set(mode="OBJECT")

    # Prepare clean Cycles bake material on low_poly (nodes left disconnected while baking
    # to avoid circular dependency warnings in Cycles)
    low_mat = bpy.data.materials.new(name="Optimized_Baked_Material")
    if getattr(low_mat, "node_tree", None) is None:
        low_mat.use_nodes = True

    nt = low_mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 0)
    output_node = nodes.new(type="ShaderNodeOutputMaterial")
    output_node.location = (600, 0)
    links.new(bsdf.outputs["BSDF"], output_node.inputs["Surface"])

    low_poly.data.materials.clear()
    low_poly.data.materials.append(low_mat)

    out_dir.mkdir(parents=True, exist_ok=True)
    textures_dir = out_dir / "textures"
    textures_dir.mkdir(parents=True, exist_ok=True)

    # Auto-scale ray distance & cage extrusion from mesh bounding-box diagonal
    diag = max(1e-3, _bbox_diagonal(high_poly))
    cage_extrusion = max(1e-4, diag * 0.02)
    max_ray_distance = max(1e-3, diag * 0.08)

    _configure_cycles_cpu(bpy.context.scene, samples=16)

    # 1. Bake Normal map
    normal_img = _create_bake_image("baked_normal", bake_res, non_color=True)
    normal_tex = nodes.new(type="ShaderNodeTexImage")
    normal_tex.location = (-350, -250)
    normal_tex.image = normal_img
    _run_bake(
        high_poly,
        low_poly,
        normal_tex,
        nt,
        bake_type="NORMAL",
        cage_extrusion=cage_extrusion,
        max_ray_distance=max_ray_distance,
    )
    normal_path = textures_dir / "baked_normal.png"
    normal_img.filepath_raw = str(normal_path)
    normal_img.file_format = "PNG"
    normal_img.save()

    # 2. Bake Diffuse (Albedo color only)
    albedo_img = _create_bake_image("baked_albedo", bake_res, non_color=False)
    albedo_tex = nodes.new(type="ShaderNodeTexImage")
    albedo_tex.location = (-350, 200)
    albedo_tex.image = albedo_img
    _run_bake(
        high_poly,
        low_poly,
        albedo_tex,
        nt,
        bake_type="DIFFUSE",
        cage_extrusion=cage_extrusion,
        max_ray_distance=max_ray_distance,
        pass_filter={"COLOR"},
    )
    albedo_path = textures_dir / "baked_albedo.png"
    albedo_img.filepath_raw = str(albedo_path)
    albedo_img.file_format = "PNG"
    albedo_img.save()

    # 3. Optionally bake Ambient Occlusion
    ao_path: Path | None = None
    ao_tex: bpy.types.ShaderNodeTexImage | None = None
    if bake_ao:
        ao_img = _create_bake_image("baked_ao", bake_res, non_color=True)
        ao_tex = nodes.new(type="ShaderNodeTexImage")
        ao_tex.location = (-350, -20)
        ao_tex.image = ao_img
        _run_bake(
            high_poly,
            low_poly,
            ao_tex,
            nt,
            bake_type="AO",
            cage_extrusion=cage_extrusion,
            max_ray_distance=max_ray_distance,
        )
        ao_path = textures_dir / "baked_ao.png"
        ao_img.filepath_raw = str(ao_path)
        ao_img.file_format = "PNG"
        ao_img.save()

    # Wire baked maps into Principled BSDF
    normal_map_node = nodes.new(type="ShaderNodeNormalMap")
    normal_map_node.location = (0, -250)
    links.new(normal_tex.outputs["Color"], normal_map_node.inputs["Color"])
    links.new(normal_map_node.outputs["Normal"], bsdf.inputs["Normal"])

    if ao_tex is not None:
        try:
            mix_node = nodes.new(type="ShaderNodeMix")
            mix_node.data_type = "RGBA"
            mix_node.blend_type = "MULTIPLY"
            mix_node.location = (0, 120)
            mix_node.inputs["Factor"].default_value = 0.35
            links.new(albedo_tex.outputs["Color"], mix_node.inputs["A"])
            links.new(ao_tex.outputs["Color"], mix_node.inputs["B"])
            links.new(mix_node.outputs["Result"], bsdf.inputs["Base Color"])
        except Exception:
            # Fallback to direct albedo if ShaderNodeMix differs in older Blender versions
            links.new(albedo_tex.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        links.new(albedo_tex.outputs["Color"], bsdf.inputs["Base Color"])

    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.85

    # Pack all baked textures into the blend/GLB
    bpy.ops.file.pack_all()

    # Delete high_poly and clean up unused meshes
    bpy.data.objects.remove(high_poly, do_unlink=True)

    low_poly.name = mesh_path.stem + "_optimized"
    low_poly["original_tris"] = int(original_tris)
    low_poly["optimized_tris"] = int(optimized_tris)
    low_poly["target_tris"] = int(target_tris)
    low_poly["bake_res"] = int(bake_res)

    blend_path = out_dir / "optimized.blend"
    glb_path = out_dir / "optimized.glb"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    _select_only([low_poly], active=low_poly)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_extras=True,
        export_apply=True,
    )

    report = {
        "source_mesh": str(mesh_path),
        "original_tris": original_tris,
        "optimized_tris": optimized_tris,
        "target_tris": target_tris,
        "bake_res": bake_res,
        "cage_extrusion": round(cage_extrusion, 5),
        "max_ray_distance": round(max_ray_distance, 5),
        "textures": {
            "normal": str(normal_path),
            "albedo": str(albedo_path),
            "ao": str(ao_path) if ao_path is not None else None,
        },
        "blend_path": str(blend_path),
        "glb_path": str(glb_path),
    }
    report_path = out_dir / "optimize_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[concept2mesh] {json.dumps(report)}")


if __name__ == "__main__":
    m_path, o_dir, t_tris, b_res, b_ao = _parse_args()
    optimize_mesh(m_path, o_dir, t_tris, b_res, bake_ao=b_ao)
