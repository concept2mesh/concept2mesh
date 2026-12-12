"""Stage 4: Headless Blender (``bpy``) script that builds a 3D scene from ``scene_manifest.json``.

Invoked by ``concept2mesh`` via::

    blender --background --python blender_scene.py -- <manifest_path> <out_dir>

This script intentionally imports ONLY Python standard library modules plus Blender's
built-in ``bpy`` / ``bmesh`` / ``mathutils`` / ``addon_utils`` so it runs inside any
local Blender installation (3.6+, 4.x, 5.x) without extra packages.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import addon_utils
import bmesh
import bpy
from mathutils import Vector


def _peak_rss_mb() -> float:
    if os.name == "nt":
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
        return 0.0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(usage / divisor, 2)


def _parse_args() -> tuple[Path, Path, str | None]:
    if "--" not in sys.argv:
        raise SystemExit(
            "Usage: blender --background --python blender_scene.py -- "
            "<manifest_path> <out_dir> [engine]"
        )
    user_args = sys.argv[sys.argv.index("--") + 1 :]
    if len(user_args) < 2:
        raise SystemExit(
            "Expected at least 2 arguments after `--`: <manifest_path> <out_dir> [engine]"
        )
    engine_override = user_args[2].strip().lower() if len(user_args) >= 3 and user_args[2].strip() else None
    return Path(user_args[0]).resolve(), Path(user_args[1]).resolve(), engine_override


def _ensure_addons() -> None:
    for mod_name in ("io_curve_svg", "io_scene_gltf2"):
        try:
            addon_utils.enable(mod_name, default_set=False, persistent=False)
        except Exception:
            # Built-in core operators in newer Blender versions may not need addon_utils.enable
            pass


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for collection in list(bpy.data.collections):
        bpy.data.collections.remove(collection)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    for curve in list(bpy.data.curves):
        bpy.data.curves.remove(curve)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)
    for cam in list(bpy.data.cameras):
        bpy.data.cameras.remove(cam)


def _srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _hex_to_linear_rgba(hex_color: str) -> tuple[float, float, float, float]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return (0.5, 0.5, 0.5, 1.0)
    r = _srgb_channel_to_linear(int(cleaned[0:2], 16) / 255.0)
    g = _srgb_channel_to_linear(int(cleaned[2:4], 16) / 255.0)
    b = _srgb_channel_to_linear(int(cleaned[4:6], 16) / 255.0)
    return (r, g, b, 1.0)


def _create_stylized_material(
    name: str,
    hex_color: str,
    *,
    roughness: float = 0.85,
    metallic: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True

    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        nodes.clear()
        bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
        output = nodes.new(type="ShaderNodeOutputMaterial")
        mat.node_tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    rgba = _hex_to_linear_rgba(hex_color)
    # Set Viewport Display color so layers are color-coded even in Solid shading mode
    mat.diffuse_color = rgba
    bsdf.inputs["Base Color"].default_value = rgba
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25

    return mat


def _create_textured_front_material(
    name: str,
    source_image: bpy.types.Image,
    hex_color: str,
    *,
    roughness: float = 0.85,
    metallic: float = 0.0,
) -> bpy.types.Material:
    """Create a painted stylized Principled BSDF wired to the packed concept-art texture."""
    mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    tex_node = nodes.new(type="ShaderNodeTexImage")
    tex_node.location = (-350, 0)
    tex_node.image = source_image
    tex_node.extension = "EXTEND"

    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)

    output = nodes.new(type="ShaderNodeOutputMaterial")
    output.location = (320, 0)

    links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    # Keep Solid viewport color-coded by layer while Material Preview / GLB shows the painting
    mat.diffuse_color = _hex_to_linear_rgba(hex_color)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.15

    return mat


def _apply_planar_uvs(
    mesh: bpy.types.Mesh,
    canvas_width_m: float,
    canvas_height_m: float,
    *,
    center_z_m: float | None = None,
) -> None:
    """Map upright mesh vertices to planar UVs in [0, 1] for a frustum-scaled canvas.

    The canvas spans ``[-canvas_width_m / 2, +canvas_width_m / 2]`` in X and
    ``[center_z_m - canvas_height_m / 2, center_z_m + canvas_height_m / 2]`` in Z.
    """
    uv_layer = mesh.uv_layers.active or mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = uv_layer

    half_w = canvas_width_m * 0.5
    half_h = canvas_height_m * 0.5
    cz = half_h if center_z_m is None else center_z_m
    min_z = cz - half_h

    inv_w = 1.0 / max(1e-6, canvas_width_m)
    inv_h = 1.0 / max(1e-6, canvas_height_m)

    verts = mesh.vertices
    uv_data = uv_layer.data
    for loop in mesh.loops:
        co = verts[loop.vertex_index].co
        u = min(1.0, max(0.0, (co.x + half_w) * inv_w))
        v = min(1.0, max(0.0, (co.z - min_z) * inv_h))
        uv_data[loop.index].uv = (u, v)


def _setup_parallax_camera(
    width_px: int,
    height_px: int,
    cam_y: float,
    cam_z: float,
    depth_span_m: float,
    *,
    lens_mm: float = 35.0,
    sensor_width_mm: float = 36.0,
) -> bpy.types.Object:
    """Create and activate a front-facing parallax camera framing the full canvas."""
    scene = bpy.context.scene
    scene.render.resolution_x = int(width_px)
    scene.render.resolution_y = int(height_px)
    scene.render.resolution_percentage = 100

    cam_data = bpy.data.cameras.new(name="ParallaxCamera")
    cam_data.lens = lens_mm
    cam_data.sensor_width = sensor_width_mm
    cam_data.sensor_fit = "HORIZONTAL"

    cam_data.clip_start = 0.1
    cam_data.clip_end = max(100.0, abs(cam_y) + depth_span_m * 4.0)

    cam_obj = bpy.data.objects.new(name="ParallaxCamera", object_data=cam_data)
    cam_obj.location = (0.0, cam_y, cam_z)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)

    studio_col = bpy.data.collections.new("Concept2Mesh_Studio")
    scene.collection.children.link(studio_col)
    studio_col.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def _world_bbox_2d(objects: list[bpy.types.Object]) -> tuple[float, float, float, float]:
    min_x = float("inf")
    max_x = float("-inf")
    min_y = float("inf")
    max_y = float("-inf")
    for obj in objects:
        for corner in obj.bound_box:
            world_pt = obj.matrix_world @ Vector(corner)
            min_x = min(min_x, world_pt.x)
            max_x = max(max_x, world_pt.x)
            min_y = min(min_y, world_pt.y)
            max_y = max(max_y, world_pt.y)
    return min_x, max_x, min_y, max_y


def _calibrate_svg_canvas(width_px: int, height_px: int) -> tuple[float, float, float, float]:
    """Measure the exact Blender-space canvas bounds produced by ``import_curve.svg``."""
    calib_svg = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}px" height="{height_px}px" '
        f'viewBox="0 0 {width_px} {height_px}">\n'
        f'  <path d="M 0,0 L {width_px},0 L {width_px},{height_px} L 0,{height_px} Z" fill="#000000" />\n'
        "</svg>\n"
    )
    before_objs = set(bpy.data.objects)
    before_cols = set(bpy.data.collections)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".svg", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(calib_svg)
        tmp_path = Path(tmp.name)

    try:
        bpy.ops.import_curve.svg(filepath=str(tmp_path))
        bpy.context.view_layer.update()
        new_objs = [o for o in bpy.data.objects if o not in before_objs and o.type == "CURVE"]
        if not new_objs:
            # Fallback to Blender's historical 90 DPI SVG scale (1 px = 0.0254/90 m)
            px_scale = 0.0254 / 90.0
            return (0.0, width_px * px_scale, 0.0, height_px * px_scale)
        bounds = _world_bbox_2d(new_objs)
    finally:
        for obj in list(bpy.data.objects):
            if obj not in before_objs:
                bpy.data.objects.remove(obj, do_unlink=True)
        for col in list(bpy.data.collections):
            if col not in before_cols:
                bpy.data.collections.remove(col)
        tmp_path.unlink(missing_ok=True)

    return bounds


def _clean_mesh_topology(mesh: bpy.types.Mesh, *, flat_shading: bool = True) -> None:
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.dissolve_limit(
        bm,
        angle_limit=math.radians(3.0),
        use_dissolve_boundaries=False,
        verts=bm.verts,
        edges=bm.edges,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    mesh.update()
    if flat_shading:
        for poly in mesh.polygons:
            poly.use_smooth = False


def _select_only(objects: list[bpy.types.Object], active: bpy.types.Object | None = None) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active
    elif objects:
        bpy.context.view_layer.objects.active = objects[0]


def _load_packed_image(
    img_path: Path,
    cache: dict[Path, bpy.types.Image],
) -> bpy.types.Image | None:
    resolved = img_path.resolve()
    if resolved in cache:
        return cache[resolved]
    if not resolved.is_file():
        print(
            f"[concept2mesh] Warning: texture image not found ({resolved}); falling back.",
            file=sys.stderr,
        )
        return None
    img = bpy.data.images.load(str(resolved), check_existing=True)
    img.colorspace_settings.name = "sRGB"
    img.pack()
    cache[resolved] = img
    return img


def _import_layer_svg(
    svg_path: Path,
    layer: dict[str, Any],
    *,
    center_x: float,
    center_y: float,
    scale_factor: float,
    frustum_scale: float,
    canvas_width_m: float,
    canvas_height_m: float,
    cam_z: float,
    roughness: float,
    metallic: float,
    flat_shading: bool,
    style: str,
    engine: str,
    layer_image: bpy.types.Image | None,
    target_collection: bpy.types.Collection,
) -> bpy.types.Object | None:
    before_objs = set(bpy.data.objects)
    before_cols = set(bpy.data.collections)

    bpy.ops.import_curve.svg(filepath=str(svg_path))
    bpy.context.view_layer.update()

    new_curves = [o for o in bpy.data.objects if o not in before_objs and o.type == "CURVE"]
    if not new_curves:
        print(f"[concept2mesh] Warning: No curves imported from {svg_path}", file=sys.stderr)
        return None

    # Move curves into our clean scene collection and drop the temporary SVG collection
    for obj in new_curves:
        if obj.name not in target_collection.objects:
            target_collection.objects.link(obj)
        for col in list(obj.users_collection):
            if col != target_collection:
                col.objects.unlink(obj)

    for col in list(bpy.data.collections):
        if col not in before_cols and col != target_collection:
            bpy.data.collections.remove(col)

    # Ensure curves are 2D filled polygons before joining
    for obj in new_curves:
        obj.data.dimensions = "2D"
        obj.data.fill_mode = "BOTH"
        obj.data.resolution_u = 1

    # Join all curves belonging to this depth layer
    _select_only(new_curves, active=new_curves[0])
    if len(new_curves) > 1:
        bpy.ops.object.join()
    layer_obj = bpy.context.view_layer.objects.active
    raw_layer_id = str(layer["id"])
    is_collider = bool(layer.get("collider", False))
    obj_name = raw_layer_id
    if engine == "godot" and is_collider and not obj_name.endswith("-col"):
        obj_name = f"{obj_name}-col"
    layer_obj.name = obj_name

    # Normalize SVG canvas coordinates to real-world meters with camera frustum scaling
    # around canvas center (X=0, Y=cam_z -> becomes Z=cam_z after +90° X rotation).
    # Applying frustum_scale here before extrude/bevel keeps layer thickness in exact
    # 1:1 meters while expanding deeper layers to fill the 16:9 camera frustum.
    effective_scale = scale_factor * frustum_scale
    layer_obj.location.x = (layer_obj.location.x - center_x) * effective_scale
    layer_obj.location.y = cam_z + (layer_obj.location.y - center_y) * effective_scale
    layer_obj.location.z = 0.0
    layer_obj.scale = (
        layer_obj.scale.x * effective_scale,
        layer_obj.scale.y * effective_scale,
        1.0,
    )
    _select_only([layer_obj], active=layer_obj)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Apply 3D extrusion & bevel in exact 1:1 real-world meters.
    # Critical: transform_apply(scale=True) on a Curve scales every spline point's
    # `radius` by sqrt((sx^2 + sy^2 + sz^2)/3), which would otherwise blow up
    # extrude and bevel_depth by ~25-40x when curve.use_radius is True.
    extrude_depth = float(layer.get("extrude_depth", 0.35))
    bevel_width = float(layer.get("bevel_width", 0.025))
    bevel_res = int(layer.get("bevel_resolution", 1))

    curve_data = layer_obj.data
    curve_data.dimensions = "2D"
    curve_data.fill_mode = "BOTH"
    curve_data.resolution_u = 1
    curve_data.use_radius = False
    for spline in curve_data.splines:
        for bp in spline.bezier_points:
            bp.radius = 1.0
        for pt in spline.points:
            pt.radius = 1.0
    curve_data.extrude = max(0.0, extrude_depth * 0.5)
    curve_data.bevel_depth = max(0.0, bevel_width)
    curve_data.bevel_resolution = max(0, bevel_res)

    # Convert Curve -> Mesh
    _select_only([layer_obj], active=layer_obj)
    bpy.ops.object.convert(target="MESH")
    layer_obj = bpy.context.view_layer.objects.active

    # Clean topology with limited dissolve
    _clean_mesh_topology(layer_obj.data, flat_shading=flat_shading)

    # Bake normalized 2D canvas offset into mesh vertices around world origin,
    # then rotate upright (+90° around X) so image Y becomes Blender +Z (up)
    _select_only([layer_obj], active=layer_obj)
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    layer_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    # Position along Blender's depth axis (+Y recedes from camera, maps to -Z in glTF)
    z_offset_val = float(layer.get("z_offset", 0.0))
    layer_obj.location = (0.0, z_offset_val, 0.0)

    hex_color = str(layer.get("base_color_hex", "#808080"))

    layer_obj.data.materials.clear()
    if layer_image is not None:
        # Planar UV projection using this layer's frustum-scaled canvas bounds
        # so projected artwork stays 1:1 aligned with camera rays from ParallaxCamera.
        _apply_planar_uvs(
            layer_obj.data,
            canvas_width_m * frustum_scale,
            canvas_height_m * frustum_scale,
            center_z_m=cam_z,
        )
        front_mat = _create_textured_front_material(
            name=f"mat_{raw_layer_id}_front",
            source_image=layer_image,
            hex_color=hex_color,
            roughness=roughness,
            metallic=metallic,
        )
        if style == "seamless":
            # In seamless mode, side walls also sample the UV-projected texture so
            # slight perspective edges blend naturally without solid-color stripes.
            side_mat = _create_textured_front_material(
                name=f"mat_{raw_layer_id}_side",
                source_image=layer_image,
                hex_color=hex_color,
                roughness=min(1.0, roughness + 0.05),
                metallic=metallic,
            )
        else:
            side_mat = _create_stylized_material(
                name=f"mat_{raw_layer_id}_side",
                hex_color=hex_color,
                roughness=roughness,
                metallic=metallic,
            )
        layer_obj.data.materials.append(front_mat)  # Slot 0
        layer_obj.data.materials.append(side_mat)  # Slot 1
        for poly in layer_obj.data.polygons:
            poly.material_index = 0 if abs(poly.normal.y) > 0.5 else 1
    else:
        side_mat = _create_stylized_material(
            name=f"mat_{raw_layer_id}_side",
            hex_color=hex_color,
            roughness=roughness,
            metallic=metallic,
        )
        layer_obj.data.materials.append(side_mat)

    # Tag engine-native metadata (survives GLB export when export_extras=True)
    layer_obj["layer_id"] = raw_layer_id
    layer_obj["role"] = str(layer.get("role", "midground"))
    layer_obj["collider"] = is_collider
    layer_obj["z_offset"] = z_offset_val
    layer_obj["mean_depth"] = float(layer.get("mean_depth", 0.5))
    layer_obj["frustum_scale"] = round(float(frustum_scale), 4)

    return layer_obj


def build_scene(
    manifest_path: Path,
    out_dir: Path,
    engine_override: str | None = None,
) -> None:
    _ensure_addons()
    _clear_scene()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    image_size = manifest["image_size"]
    width_px = int(image_size["width"])
    height_px = int(image_size["height"])

    config = manifest.get("config", {})
    world_width = float(config.get("world_width_meters", 10.0))
    depth_span = float(config.get("depth_span_meters", 8.0))
    roughness = float(config.get("roughness", 0.85))
    metallic = float(config.get("metallic", 0.0))
    flat_shading = bool(config.get("flat_shading", True))
    project_texture = bool(config.get("project_texture", True))
    use_frustum_scaling = bool(config.get("frustum_scaling", True))
    style = str(config.get("style", "seamless")).lower()
    engine = (engine_override or str(config.get("engine", "generic"))).lower()

    min_x, max_x, min_y, max_y = _calibrate_svg_canvas(width_px, height_px)
    canvas_width = max(1e-6, max_x - min_x)
    scale_factor = world_width / canvas_width
    canvas_height_m = world_width * (float(height_px) / max(1.0, float(width_px)))
    center_x = (min_x + max_x) * 0.5
    center_y = (min_y + max_y) * 0.5

    # Compute parallax camera pose first so deeper layers can be frustum-scaled
    # to project onto the exact same 16:9 screen bounds from ParallaxCamera.
    lens_mm = 35.0
    sensor_width_mm = 36.0
    cam_dist = world_width * (lens_mm / sensor_width_mm)
    layers_list = manifest.get("layers", [])
    ref_y = float(layers_list[0].get("z_offset", 0.0)) if layers_list else 0.0
    cam_y = ref_y - cam_dist
    cam_z = canvas_height_m * 0.5
    d_ref = max(1e-6, abs(ref_y - cam_y))

    manifest_dir = manifest_path.parent
    image_cache: dict[Path, bpy.types.Image] = {}
    fallback_image: bpy.types.Image | None = None
    if project_texture:
        raw_src = manifest.get("source_image_path") or manifest.get("source_image")
        if raw_src:
            src_candidate = Path(raw_src)
            if not src_candidate.is_absolute():
                src_candidate = (manifest_dir / src_candidate).resolve()
            fallback_image = _load_packed_image(src_candidate, image_cache)

    scene_collection = bpy.data.collections.new("Concept2Mesh_Scene")
    bpy.context.scene.collection.children.link(scene_collection)

    created_objects: list[bpy.types.Object] = []

    for layer in layers_list:
        raw_svg_path = Path(layer["svg_path"])
        svg_path = raw_svg_path if raw_svg_path.is_absolute() else (manifest_dir / raw_svg_path)
        svg_path = svg_path.resolve()
        if not svg_path.is_file():
            raise FileNotFoundError(
                f"Layer {layer.get('id')} references missing SVG: {svg_path}"
            )

        layer_image: bpy.types.Image | None = None
        if project_texture:
            raw_tex = layer.get("texture_path")
            if raw_tex:
                tex_candidate = Path(raw_tex)
                if not tex_candidate.is_absolute():
                    tex_candidate = (manifest_dir / tex_candidate).resolve()
                layer_image = _load_packed_image(tex_candidate, image_cache)
            if layer_image is None:
                layer_image = fallback_image

        y_i = float(layer.get("z_offset", 0.0))
        frustum_scale = max(0.05, abs(y_i - cam_y) / d_ref) if use_frustum_scaling else 1.0

        obj = _import_layer_svg(
            svg_path,
            layer,
            center_x=center_x,
            center_y=center_y,
            scale_factor=scale_factor,
            frustum_scale=frustum_scale,
            canvas_width_m=world_width,
            canvas_height_m=canvas_height_m,
            cam_z=cam_z,
            roughness=roughness,
            metallic=metallic,
            flat_shading=flat_shading,
            style=style,
            engine=engine,
            layer_image=layer_image,
            target_collection=scene_collection,
        )
        if obj is not None:
            created_objects.append(obj)

    if not created_objects:
        raise RuntimeError("No 3D layer meshes were generated from scene_manifest.json.")

    max_z_offset = max(float(layer.get("z_offset", 0.0)) for layer in layers_list)
    _setup_parallax_camera(
        width_px=width_px,
        height_px=height_px,
        cam_y=cam_y,
        cam_z=cam_z,
        depth_span_m=max(depth_span, max_z_offset),
        lens_mm=lens_mm,
        sensor_width_mm=sensor_width_mm,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    blend_path = out_dir / "scene.blend"
    glb_path = out_dir / "scene.glb"

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    _select_only(created_objects, active=created_objects[0])
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_extras=True,
        export_apply=True,
    )

    total_tris = sum(
        sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)
        for obj in created_objects
        if obj.type == "MESH"
    )
    summary = {
        "layers_built": len(created_objects),
        "total_tris": total_tris,
        "style": style,
        "engine": engine,
        "blender_peak_rss_mb": _peak_rss_mb(),
        "blend_path": str(blend_path),
        "glb_path": str(glb_path),
    }
    print(f"[concept2mesh] {json.dumps(summary)}")


if __name__ == "__main__":
    m_path, o_dir, eng_override = _parse_args()
    build_scene(m_path, o_dir, engine_override=eng_override)
