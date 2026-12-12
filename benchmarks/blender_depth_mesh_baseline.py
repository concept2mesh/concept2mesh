"""Dense Depth-Displaced Grid Mesh Baseline (LDI / 3D-Photo style) for JCGT comparison.

Builds a classic perspective-unprojected dense pixel-grid mesh from the EXACT same
``depth_map.npy`` and ``source_image`` used by ``concept2mesh scene``, tears triangles
across steep depth discontinuities (avoiding foreground-to-background rubber-sheet
stretching), exports ``baseline_ldi.blend`` + ``baseline_ldi.glb``, and renders the
exact same horizontal parallax pan sweep (``0°, ±5°, ±10°, ±15°``) using the identical
camera orbit rig for an apples-to-apples comparison against our low-poly vector pipeline.

Invoked via::

    blender --background --factory-startup --python-exit-code 1 \
        --python benchmarks/blender_depth_mesh_baseline.py -- \
        <source_image> <depth_npy> <out_dir> <fig_dir> <prefix> <pivot_y> <angles_csv> [grid_w] [samples]
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

import addon_utils
import bmesh
import bpy
import numpy as np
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


def _parse_args() -> tuple[Path, Path, Path, Path, str, float, list[float], int, int]:
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) < 7:
        raise SystemExit("Expected >=7 args after `--`")
    src_img = Path(args[0]).resolve()
    depth_npy = Path(args[1]).resolve()
    out_dir = Path(args[2]).resolve()
    fig_dir = Path(args[3]).resolve()
    prefix = args[4].strip()
    pivot_y = float(args[5])
    angles = [float(a.strip()) for a in args[6].split(",") if a.strip()]
    grid_w = int(args[7]) if len(args) >= 8 else 256
    samples = int(args[8]) if len(args) >= 9 else 8
    return src_img, depth_npy, out_dir, fig_dir, prefix, pivot_y, angles, grid_w, samples


def _angle_tag(deg: float) -> str:
    val = int(round(deg))
    if val == 0:
        return "00"
    return f"p{val:02d}" if val > 0 else f"m{abs(val):02d}"


def build_and_render_baseline(
    src_img: Path,
    depth_npy: Path,
    out_dir: Path,
    fig_dir: Path,
    prefix: str,
    pivot_y: float,
    angles: list[float],
    grid_w: int = 256,
    samples: int = 8,
) -> dict[str, object]:
    try:
        addon_utils.enable("io_scene_gltf2", default_set=False, persistent=False)
    except Exception:
        pass

    t_build_start = time.perf_counter()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    depth = np.load(str(depth_npy)).astype(np.float32)
    img_h, img_w = depth.shape
    aspect = float(img_w) / max(1.0, float(img_h))

    # Match concept2mesh's exact camera & scene scale (10.0m width, 8.0m depth span, 35mm lens)
    world_w = 10.0
    world_h = world_w / aspect
    depth_span = 8.0
    lens_mm = 35.0
    sensor_w = 36.0
    cam_dist = world_w * (lens_mm / sensor_w)
    cam_y = -cam_dist
    cam_z = world_h * 0.5
    d_ref = cam_dist

    nx = grid_w
    ny = max(32, int(round(grid_w / aspect)))

    # Normalize depth [min, max] -> [0, depth_span]
    d_min, d_max = float(depth.min()), float(depth.max())
    d_norm = (depth - d_min) / max(1e-6, d_max - d_min)

    # Bilinearly sample depth on (ny+1, nx+1) grid
    ys_idx = np.linspace(0, img_h - 1, ny + 1)
    xs_idx = np.linspace(0, img_w - 1, nx + 1)
    y0 = np.floor(ys_idx).astype(np.int32)
    x0 = np.floor(xs_idx).astype(np.int32)
    y1 = np.minimum(y0 + 1, img_h - 1)
    x1 = np.minimum(x0 + 1, img_w - 1)
    ty = (ys_idx - y0)[:, None]
    tx = (xs_idx - x0)[None, :]

    # Remember image row 0 is TOP (v=1), row img_h-1 is BOTTOM (v=0)
    d_grid = (
        d_norm[y0[:, None], x0[None, :]] * (1 - ty) * (1 - tx)
        + d_norm[y0[:, None], x1[None, :]] * (1 - ty) * tx
        + d_norm[y1[:, None], x0[None, :]] * ty * (1 - tx)
        + d_norm[y1[:, None], x1[None, :]] * ty * tx
    )

    # Discontinuity threshold (fraction of depth span) for LDI mesh tearing
    tear_thresh = 0.045 * depth_span

    bm = bmesh.new()
    verts_grid: list[list[bmesh.types.BMVert]] = []
    y_world_grid = d_grid * depth_span

    for r in range(ny + 1):
        v_coord = 1.0 - (r / ny)  # top=1, bottom=0
        row_verts: list[bmesh.types.BMVert] = []
        for c in range(nx + 1):
            u_coord = c / nx
            yi = float(y_world_grid[r, c])
            f_scale = (yi - cam_y) / d_ref
            xi = (u_coord - 0.5) * world_w * f_scale
            zi = cam_z + (v_coord - 0.5) * world_h * f_scale
            row_verts.append(bm.verts.new((xi, yi, zi)))
        verts_grid.append(row_verts)

    torn_tris = 0
    kept_tris = 0
    for r in range(ny):
        for c in range(nx):
            d00 = float(y_world_grid[r, c])
            d10 = float(y_world_grid[r, c + 1])
            d11 = float(y_world_grid[r + 1, c + 1])
            d01 = float(y_world_grid[r + 1, c])

            v00 = verts_grid[r][c]
            v10 = verts_grid[r][c + 1]
            v11 = verts_grid[r + 1][c + 1]
            v01 = verts_grid[r + 1][c]

            # Triangle 1: (v00, v01, v11)
            if max(d00, d01, d11) - min(d00, d01, d11) <= tear_thresh:
                bm.faces.new((v00, v01, v11))
                kept_tris += 1
            else:
                torn_tris += 1
            # Triangle 2: (v00, v11, v10)
            if max(d00, d11, d10) - min(d00, d11, d10) <= tear_thresh:
                bm.faces.new((v00, v11, v10))
                kept_tris += 1
            else:
                torn_tris += 1

    # Remove orphaned verts created by discontinuity tearing
    orphan = [v for v in bm.verts if not v.link_faces]
    if orphan:
        bmesh.ops.delete(bm, geom=orphan, context="VERTS")

    # Assign exact planar UVs matching grid coordinates
    uv_layer = bm.loops.layers.uv.new("UVMap")
    # Build fast lookup from vert index -> (u, v) before deletion changed indices?
    # Simpler: project back to camera ray (u, v) directly from vertex (x, y, z)!
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            f_scale = max(1e-6, (co.y - cam_y) / d_ref)
            u = min(1.0, max(0.0, (co.x / (world_w * f_scale)) + 0.5))
            v = min(1.0, max(0.0, ((co.z - cam_z) / (world_h * f_scale)) + 0.5))
            loop[uv_layer].uv = (u, v)

    mesh = bpy.data.meshes.new("DenseDepthMeshBaseline")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new("DenseDepthMeshBaseline", mesh)
    bpy.context.scene.collection.objects.link(obj)

    # Material with packed source image (matching concept2mesh shader settings)
    mat = bpy.data.materials.new("BaselineMat")
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    img = bpy.data.images.load(str(src_img), check_existing=True)
    img.colorspace_settings.name = "sRGB"
    img.pack()
    tex = nt.nodes.new(type="ShaderNodeTexImage")
    tex.image = img
    tex.extension = "EXTEND"
    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.15
    out_node = nt.nodes.new(type="ShaderNodeOutputMaterial")
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    obj.data.materials.append(mat)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    blend_path = out_dir / "baseline_ldi.blend"
    glb_path = out_dir / "baseline_ldi.glb"

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
    )
    build_s = round(time.perf_counter() - t_build_start, 3)
    build_rss_mb = _peak_rss_mb()

    # Configure identical Cycles CPU pan render rig
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = True
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = img_w
    scene.render.resolution_y = img_h
    scene.render.resolution_percentage = 100
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except Exception:
        pass

    world = scene.world or bpy.data.worlds.new("EvalWorld")
    scene.world = world
    if getattr(world, "node_tree", None) is None:
        world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    bg = wnt.nodes.new(type="ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.15
    wout = wnt.nodes.new(type="ShaderNodeOutputWorld")
    wnt.links.new(bg.outputs["Background"], wout.inputs["Surface"])

    cam_data = bpy.data.cameras.new("ParallaxCamera")
    cam_data.lens = lens_mm
    cam_data.sensor_width = sensor_w
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.1
    cam_data.clip_end = 150.0
    cam = bpy.data.objects.new("ParallaxCamera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    radius = max(0.5, pivot_y - cam_y)
    target = Vector((0.0, pivot_y, cam_z))
    renders: list[dict[str, object]] = []
    for deg in angles:
        rad = math.radians(deg)
        cam.location = Vector((
            radius * math.sin(rad),
            pivot_y - radius * math.cos(rad),
            cam_z,
        ))
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()

        out_png = fig_dir / f"{prefix}_pan_{_angle_tag(deg)}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        renders.append({"angle_deg": deg, "path": str(out_png)})

    return {
        "grid_dims": [nx, ny],
        "full_res_pixel_tris_theoretical": int(2 * (img_w - 1) * (img_h - 1)),
        "total_tris": kept_tris,
        "torn_discontinuity_tris": torn_tris,
        "total_verts": len(mesh.vertices),
        "glb_size_kb": round(glb_path.stat().st_size / 1024.0, 1),
        "build_time_s": build_s,
        "blender_build_peak_rss_mb": build_rss_mb,
        "blender_render_peak_rss_mb": _peak_rss_mb(),
        "renders": renders,
    }


if __name__ == "__main__":
    s_i, d_n, o_d, f_d, pfx, piv_y, angs, gw, smpls = _parse_args()
    summary = build_and_render_baseline(s_i, d_n, o_d, f_d, pfx, piv_y, angs, grid_w=gw, samples=smpls)
    print(f"[concept2mesh-baseline] {json.dumps(summary)}")
