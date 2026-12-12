"""Headless Blender (``bpy``) script that sculpts an inflated, watertight 3D prop ``.glb``.

Invoked by ``concept2mesh prop`` via::

    blender --background --factory-startup --python-exit-code 1 --python blender_prop.py -- \
        <albedo_path> <alpha_path> <heightmap_path> <out_dir> <height_m> <thickness_m> \
        <target_tris> <engine> <prop_name>

Uses ONLY Python standard library + Blender's bundled ``bpy`` / ``bmesh`` / ``numpy`` /
``addon_utils`` so it runs cleanly in any local Blender installation (3.6+, 4.x, 5.x).
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

import addon_utils
import bmesh
import bpy
import numpy as np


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


def _parse_args() -> tuple[Path, Path, Path, Path, float, float, int, str, str]:
    if "--" not in sys.argv:
        raise SystemExit(
            "Usage: blender --background --python blender_prop.py -- "
            "<albedo> <alpha> <heightmap> <out_dir> <height_m> <thickness_m> "
            "<target_tris> <engine> <prop_name>"
        )
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) < 9:
        raise SystemExit(f"Expected 9 arguments after `--`, got {len(args)}")
    return (
        Path(args[0]).resolve(),
        Path(args[1]).resolve(),
        Path(args[2]).resolve(),
        Path(args[3]).resolve(),
        float(args[4]),
        float(args[5]),
        int(args[6]),
        args[7].strip().lower(),
        args[8].strip(),
    )


def _ensure_addons() -> None:
    try:
        addon_utils.enable("io_scene_gltf2", default_set=False, persistent=False)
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


def _select_only(objects: list[bpy.types.Object], active: bpy.types.Object | None = None) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active
    elif objects:
        bpy.context.view_layer.objects.active = objects[0]


def _load_grayscale_array(path: Path) -> np.ndarray:
    """Load an image into a bottom-up float32 ``(H, W)`` array in ``[0.0, 1.0]``."""
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size[0], img.size[1]
    pixels = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    gray = pixels[:, :, 0].copy()
    bpy.data.images.remove(img)
    return gray


def _sample_bilinear(arr: np.ndarray, u: float, v: float) -> float:
    """Sample a bottom-up ``(H, W)`` array at normalized ``(u, v)`` in ``[0, 1]``."""
    h, w = arr.shape
    fx = min(max(u * (w - 1), 0.0), float(w - 1))
    fy = min(max(v * (h - 1), 0.0), float(h - 1))
    x0 = int(fx)
    y0 = int(fy)
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    tx = fx - x0
    ty = fy - y0
    v00 = float(arr[y0, x0])
    v10 = float(arr[y0, x1])
    v01 = float(arr[y1, x0])
    v11 = float(arr[y1, x1])
    return (
        v00 * (1.0 - tx) * (1.0 - ty)
        + v10 * tx * (1.0 - ty)
        + v01 * (1.0 - tx) * ty
        + v11 * tx * ty
    )


def _count_tris(mesh: bpy.types.Mesh) -> int:
    return sum(max(0, len(p.vertices) - 2) for p in mesh.polygons)


def _build_inflated_shell_mesh(
    name: str,
    alpha_arr: np.ndarray,
    height_arr: np.ndarray,
    *,
    height_m: float,
    thickness_m: float,
    grid_res: int = 128,
) -> tuple[bpy.types.Mesh, float, float]:
    """Build a watertight front+back inflated quad shell in ``bmesh`` with planar UVs."""
    img_h, img_w = alpha_arr.shape
    aspect = float(img_w) / max(1.0, float(img_h))

    if img_w >= img_h:
        nx = grid_res
        ny = max(24, int(round(grid_res / max(1e-4, aspect))))
    else:
        ny = grid_res
        nx = max(24, int(round(grid_res * aspect)))

    plane_h = 1.0
    plane_w = aspect

    # Evaluate which grid cells fall inside the opaque silhouette
    kept = np.zeros((ny, nx), dtype=bool)
    for iy in range(ny):
        v_c = (iy + 0.5) / ny
        for ix in range(nx):
            u_c = (ix + 0.5) / nx
            if _sample_bilinear(alpha_arr, u_c, v_c) >= 0.5:
                kept[iy, ix] = True

    if not np.any(kept):
        raise RuntimeError("No foreground cells survived alpha masking in blender_prop.py.")

    # Eliminate 2x2 diagonal checkerboard pinch configurations so the 2D silhouette
    # boundary is strictly 2-manifold (every boundary vertex has perimeter degree 2).
    for _ in range(8):
        tl = kept[:-1, :-1]
        tr = kept[:-1, 1:]
        bl = kept[1:, :-1]
        br = kept[1:, 1:]
        diag1 = tl & br & (~tr) & (~bl)
        diag2 = tr & bl & (~tl) & (~br)
        if not (np.any(diag1) or np.any(diag2)):
            break
        kept[:-1, 1:][diag1] = True
        kept[:-1, :-1][diag2] = True

    # Compute kept Z span in local plane coordinates so thickness scales cleanly
    kept_ys = np.nonzero(kept)[0]
    actual_z_span = max(1e-4, float(kept_ys.max() - kept_ys.min() + 1) / ny * plane_h)
    half_thick_local = 0.5 * thickness_m * (actual_z_span / max(1e-4, height_m))
    rim_eps = max(1.5e-3, half_thick_local * 0.04)

    # Create distinct front & back vertices (separated by >= 2*rim_eps) and bridge
    # every exterior cell boundary with a closed perimeter ribbon quad so the shell
    # is strictly 2-manifold and watertight before and after decimation.
    front_verts: dict[tuple[int, int], bmesh.types.BMVert] = {}
    back_verts: dict[tuple[int, int], bmesh.types.BMVert] = {}

    bm = bmesh.new()

    def _is_kept(iy: int, ix: int) -> bool:
        return 0 <= iy < ny and 0 <= ix < nx and bool(kept[iy, ix])

    for gy in range(ny + 1):
        for gx in range(nx + 1):
            c00 = _is_kept(gy - 1, gx - 1)
            c10 = _is_kept(gy - 1, gx)
            c01 = _is_kept(gy, gx - 1)
            c11 = _is_kept(gy, gx)
            if not (c00 or c10 or c01 or c11):
                continue

            u = gx / nx
            v = gy / ny
            x = (u - 0.5) * plane_w
            z = v * plane_h

            is_boundary = not (c00 and c10 and c01 and c11)
            h_val = 0.0 if is_boundary else _sample_bilinear(height_arr, u, v)
            y_off = max(rim_eps, half_thick_local * h_val)
            front_verts[(gy, gx)] = bm.verts.new((x, -y_off, z))
            back_verts[(gy, gx)] = bm.verts.new((x, +y_off, z))

    for iy in range(ny):
        for ix in range(nx):
            if not kept[iy, ix]:
                continue
            f00 = front_verts[(iy, ix)]
            f10 = front_verts[(iy, ix + 1)]
            f11 = front_verts[(iy + 1, ix + 1)]
            f01 = front_verts[(iy + 1, ix)]

            b00 = back_verts[(iy, ix)]
            b10 = back_verts[(iy, ix + 1)]
            b11 = back_verts[(iy + 1, ix + 1)]
            b01 = back_verts[(iy + 1, ix)]

            # Front quad (normal -Y) and Back quad (normal +Y)
            bm.faces.new((f00, f10, f11, f01))
            bm.faces.new((b00, b01, b11, b10))

            # Closed perimeter bridge quads along exposed cardinal edges
            if not _is_kept(iy - 1, ix):
                bm.faces.new((f00, b00, b10, f10))
            if not _is_kept(iy, ix + 1):
                bm.faces.new((f10, b10, b11, f11))
            if not _is_kept(iy + 1, ix):
                bm.faces.new((f11, b11, b01, f01))
            if not _is_kept(iy, ix - 1):
                bm.faces.new((f01, b01, b00, f00))

    # Light Laplacian smooth rounds off grid staircase silhouettes and rim bevels organically
    for _ in range(2):
        bmesh.ops.smooth_vert(
            bm,
            verts=list(bm.verts),
            factor=0.35,
            use_axis_x=True,
            use_axis_y=True,
            use_axis_z=True,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Assign planar UVs mapped directly to cropped albedo coordinates
    uv_layer = bm.loops.layers.uv.new("UVMap")
    inv_w = 1.0 / max(1e-6, plane_w)
    inv_h = 1.0 / max(1e-6, plane_h)
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            u = min(1.0, max(0.0, co.x * inv_w + 0.5))
            v = min(1.0, max(0.0, co.z * inv_h))
            loop[uv_layer].uv = (u, v)

    mesh = bpy.data.meshes.new(name=name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh, plane_w, plane_h


def _create_prop_material(name: str, albedo_path: Path) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    img = bpy.data.images.load(str(albedo_path), check_existing=True)
    img.colorspace_settings.name = "sRGB"
    img.pack()

    tex = nodes.new(type="ShaderNodeTexImage")
    tex.location = (-350, 0)
    tex.image = img
    tex.extension = "EXTEND"

    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.80
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.15

    output = nodes.new(type="ShaderNodeOutputMaterial")
    output.location = (320, 0)

    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return mat


def _normalize_bottom_center(mesh: bpy.types.Mesh, target_height_m: float) -> tuple[float, float, float]:
    """Scale uniformly to ``target_height_m`` and shift origin to bottom-center (X=0, Y=0, Z_min=0)."""
    verts = mesh.vertices
    xs = [v.co.x for v in verts]
    ys = [v.co.y for v in verts]
    zs = [v.co.z for v in verts]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    cur_h = max(1e-6, max_z - min_z)
    scale = target_height_m / cur_h
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5

    for v in verts:
        v.co.x = (v.co.x - cx) * scale
        v.co.y = (v.co.y - cy) * scale
        v.co.z = (v.co.z - min_z) * scale

    mesh.update()
    return (
        (max_x - min_x) * scale,
        (max_y - min_y) * scale,
        (max_z - min_z) * scale,
    )


def _farthest_point_sample(coords: np.ndarray, k: int) -> np.ndarray:
    """Deterministically select ``k`` extreme vertices preserving the convex silhouette."""
    n = len(coords)
    if n <= k:
        return np.arange(n, dtype=np.int32)
    centroid = coords.mean(axis=0)
    first = int(np.argmax(np.sum((coords - centroid) ** 2, axis=1)))
    selected = [first]
    min_d2 = np.sum((coords - coords[first]) ** 2, axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d2))
        selected.append(nxt)
        d2 = np.sum((coords - coords[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return np.array(selected, dtype=np.int32)


def _build_convex_hull_collider(
    prop_obj: bpy.types.Object,
    collider_name: str,
    collection: bpy.types.Collection,
    max_tris: int = 128,
) -> bpy.types.Object:
    """Create a strictly <= ``max_tris`` convex-hull collider child for Godot (``<prop_name>-col``).

    By Euler's formula for a triangulated convex polyhedron (``F = 2V - 4``), capping the
    hull vertex set via farthest-point sampling at ``V <= (max_tris // 2) + 2`` mathematically
    guarantees a convex, watertight collider with ``<= max_tris`` triangles.
    """
    bm = bmesh.new()
    bm.from_mesh(prop_obj.data)
    res = bmesh.ops.convex_hull(bm, input=list(bm.verts))

    hull_verts = [elem for elem in res.get("geom", []) if isinstance(elem, bmesh.types.BMVert)]
    unused_verts = [v for v in bm.verts if v not in set(hull_verts)]
    if unused_verts:
        bmesh.ops.delete(bm, geom=unused_verts, context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces)

    max_verts = max(4, (max_tris // 2) + 2)
    if len(bm.faces) > max_tris and len(bm.verts) > max_verts:
        coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
        keep_idx = _farthest_point_sample(coords, max_verts)
        bm.free()
        bm = bmesh.new()
        for idx in keep_idx:
            bm.verts.new(tuple(coords[int(idx)]))
        bm.verts.ensure_lookup_table()
        res2 = bmesh.ops.convex_hull(bm, input=list(bm.verts))
        hv2 = {elem for elem in res2.get("geom", []) if isinstance(elem, bmesh.types.BMVert)}
        drop2 = [v for v in bm.verts if v not in hv2]
        if drop2:
            bmesh.ops.delete(bm, geom=drop2, context="VERTS")
        bmesh.ops.triangulate(bm, faces=bm.faces)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    col_mesh = bpy.data.meshes.new(name=collider_name)
    bm.to_mesh(col_mesh)
    bm.free()
    col_mesh.update()

    col_obj = bpy.data.objects.new(name=collider_name, object_data=col_mesh)
    collection.objects.link(col_obj)
    col_obj.parent = prop_obj

    col_obj["collider"] = True
    col_obj["role"] = "prop_collider"
    return col_obj


def build_prop(
    albedo_path: Path,
    alpha_path: Path,
    heightmap_path: Path,
    out_dir: Path,
    height_m: float,
    thickness_m: float,
    target_tris: int,
    engine: str,
    prop_name: str,
) -> None:
    _ensure_addons()
    _clear_scene()

    alpha_arr = _load_grayscale_array(alpha_path)
    height_arr = _load_grayscale_array(heightmap_path)

    mesh, _, _ = _build_inflated_shell_mesh(
        name=prop_name,
        alpha_arr=alpha_arr,
        height_arr=height_arr,
        height_m=height_m,
        thickness_m=thickness_m,
        grid_res=128,
    )

    prop_col = bpy.data.collections.new("Concept2Mesh_Prop")
    bpy.context.scene.collection.children.link(prop_col)

    prop_obj = bpy.data.objects.new(name=prop_name, object_data=mesh)
    prop_col.objects.link(prop_obj)

    initial_tris = _count_tris(prop_obj.data)

    # Decimate (Collapse) to hit strict triangle budget while preserving UVs
    if initial_tris > target_tris and target_tris >= 16:
        decimate = prop_obj.modifiers.new(name="Prop_Decimate", type="DECIMATE")
        decimate.decimate_type = "COLLAPSE"
        decimate.ratio = max(0.005, min(1.0, target_tris / float(initial_tris)))
        decimate.use_collapse_triangulate = True
        _select_only([prop_obj], active=prop_obj)
        bpy.ops.object.modifier_apply(modifier=decimate.name)

    # Normalize uniformly to target height with origin at exact bottom-center (0, 0, 0)
    dim_x, dim_y, dim_z = _normalize_bottom_center(prop_obj.data, height_m)
    prop_obj.location = (0.0, 0.0, 0.0)
    prop_obj.rotation_euler = (0.0, 0.0, 0.0)
    prop_obj.scale = (1.0, 1.0, 1.0)

    # Smooth shading + Weighted Normals for crisp organic lighting
    for poly in prop_obj.data.polygons:
        poly.use_smooth = True
    try:
        wn = prop_obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
        wn.keep_sharp = False
        _select_only([prop_obj], active=prop_obj)
        bpy.ops.object.modifier_apply(modifier=wn.name)
    except Exception:
        pass

    # Assign packed albedo material
    mat = _create_prop_material(f"mat_{prop_name}", albedo_path)
    prop_obj.data.materials.clear()
    prop_obj.data.materials.append(mat)

    final_tris = _count_tris(prop_obj.data)
    prop_obj["role"] = "prop"
    prop_obj["engine"] = engine
    prop_obj["target_tris"] = int(target_tris)
    prop_obj["optimized_tris"] = int(final_tris)
    prop_obj["height_m"] = round(float(dim_z), 4)
    prop_obj["thickness_m"] = round(float(dim_y), 4)

    export_objs = [prop_obj]
    collider_name: str | None = None
    if engine == "godot":
        col_obj = _build_convex_hull_collider(prop_obj, f"{prop_name}-col", prop_col)
        export_objs.append(col_obj)
        collider_name = col_obj.name

    out_dir.mkdir(parents=True, exist_ok=True)
    blend_path = out_dir / "prop.blend"
    glb_path = out_dir / "prop.glb"

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    _select_only(export_objs, active=prop_obj)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_extras=True,
        export_apply=True,
    )

    summary = {
        "prop_name": prop_name,
        "initial_tris": initial_tris,
        "final_tris": final_tris,
        "target_tris": target_tris,
        "dimensions_m": [round(dim_x, 4), round(dim_y, 4), round(dim_z, 4)],
        "engine": engine,
        "collider_name": collider_name,
        "blender_peak_rss_mb": _peak_rss_mb(),
        "blend_path": str(blend_path),
        "glb_path": str(glb_path),
    }
    print(f"[concept2mesh] {json.dumps(summary)}")


if __name__ == "__main__":
    a_p, al_p, hm_p, o_d, h_m, t_m, t_tris, eng, p_name = _parse_args()
    build_prop(a_p, al_p, hm_p, o_d, h_m, t_m, t_tris, eng, p_name)
