"""Headless Blender worker for the 3x3 dense depth-mesh baseline sweep.

Runs all 9 (grid_w, tear_frac) combinations for ONE scene inside a single Blender
process using vectorized NumPy vertex/face construction (exact triangle parity with
`blender_depth_mesh_baseline.py`) and identical Cycles CPU camera orbit at 0, -15, +15 deg.

Invoked via::

    blender --background --factory-startup --python-exit-code 1 \
        --python benchmarks/blender_baseline_sweep_worker.py -- \
        <depth_npy> <out_dir> <pivot_y> <grid_ws_csv> <tears_csv> <angles_csv> [samples]
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def _angle_tag(deg: float) -> str:
    val = int(round(deg))
    if val == 0:
        return "00"
    return f"p{val:02d}" if val > 0 else f"m{abs(val):02d}"


def run_scene_sweep(
    depth_npy: Path,
    out_dir: Path,
    pivot_y: float,
    grid_ws: list[int],
    tears: list[float],
    angles: list[float],
    samples: int = 4,
) -> list[dict[str, object]]:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    depth = np.load(str(depth_npy)).astype(np.float32)
    img_h, img_w = depth.shape
    aspect = float(img_w) / max(1.0, float(img_h))

    world_w = 10.0
    world_h = world_w / aspect
    depth_span = 8.0
    lens_mm = 35.0
    sensor_w = 36.0
    cam_dist = world_w * (lens_mm / sensor_w)
    cam_y = -cam_dist
    cam_z = world_h * 0.5
    d_ref = cam_dist

    d_min, d_max = float(depth.min()), float(depth.max())
    d_norm = (depth - d_min) / max(1e-6, d_max - d_min)

    # Configure Cycles CPU identical camera & transparent film (direct visibility only = exact alpha)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = False
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = img_w
    scene.render.resolution_y = img_h
    scene.render.resolution_percentage = 100

    # Flat white emission material for instant zero-bounce primary-ray alpha mask
    mat = bpy.data.materials.new("SweepMaskMat")
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new(type="ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    out_node = nt.nodes.new(type="ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out_node.inputs["Surface"])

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
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []

    for gw in grid_ws:
        nx = gw
        ny = max(32, int(round(gw / aspect)))

        # Bilinear sample depth on (ny+1, nx+1) grid (identical to blender_depth_mesh_baseline.py)
        ys_idx = np.linspace(0, img_h - 1, ny + 1)
        xs_idx = np.linspace(0, img_w - 1, nx + 1)
        y0 = np.floor(ys_idx).astype(np.int32)
        x0 = np.floor(xs_idx).astype(np.int32)
        y1 = np.minimum(y0 + 1, img_h - 1)
        x1 = np.minimum(x0 + 1, img_w - 1)
        ty = (ys_idx - y0)[:, None]
        tx = (xs_idx - x0)[None, :]

        d_grid = (
            d_norm[y0[:, None], x0[None, :]] * (1 - ty) * (1 - tx)
            + d_norm[y0[:, None], x1[None, :]] * (1 - ty) * tx
            + d_norm[y1[:, None], x0[None, :]] * ty * (1 - tx)
            + d_norm[y1[:, None], x1[None, :]] * ty * tx
        )
        y_world = d_grid * depth_span

        # Vectorized 3D coordinates for all (ny+1)*(nx+1) vertices
        u_grid = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)[None, :]
        v_grid = (1.0 - np.linspace(0.0, 1.0, ny + 1, dtype=np.float64))[:, None]
        f_scale = (y_world - cam_y) / d_ref
        x_world = (u_grid - 0.5) * world_w * f_scale
        z_world = cam_z + (v_grid - 0.5) * world_h * f_scale
        verts_flat = np.stack([x_world, y_world, z_world], axis=-1).reshape(-1, 3)

        # Precompute cell corner indices and depth spans for both triangles per quad
        r_idx = np.arange(ny, dtype=np.int32)[:, None]
        c_idx = np.arange(nx, dtype=np.int32)[None, :]
        stride = nx + 1
        i00 = r_idx * stride + c_idx
        i10 = i00 + 1
        i01 = i00 + stride
        i11 = i01 + 1

        d00 = y_world[:-1, :-1]
        d10 = y_world[:-1, 1:]
        d01 = y_world[1:, :-1]
        d11 = y_world[1:, 1:]

        # Tri 1: (v00, v01, v11) | Tri 2: (v00, v11, v10)
        span1 = np.maximum(np.maximum(d00, d01), d11) - np.minimum(np.minimum(d00, d01), d11)
        span2 = np.maximum(np.maximum(d00, d11), d10) - np.minimum(np.minimum(d00, d11), d10)
        tri1_all = np.stack([i00, i01, i11], axis=-1).reshape(-1, 3)
        tri2_all = np.stack([i00, i11, i10], axis=-1).reshape(-1, 3)
        span1_flat = span1.reshape(-1)
        span2_flat = span2.reshape(-1)
        total_possible_tris = int(2 * nx * ny)

        for tear_frac in tears:
            t0 = time.perf_counter()
            tear_thresh = tear_frac * depth_span
            k1 = span1_flat <= tear_thresh
            k2 = span2_flat <= tear_thresh
            faces_arr = np.concatenate([tri1_all[k1], tri2_all[k2]], axis=0)
            kept_tris = int(faces_arr.shape[0])
            torn_tris = total_possible_tris - kept_tris

            mesh = bpy.data.meshes.new(f"LDI_{gw}_{tear_frac:.3f}")
            mesh.from_pydata(verts_flat.tolist(), [], faces_arr.tolist())
            mesh.update()
            obj = bpy.data.objects.new(mesh.name, mesh)
            scene.collection.objects.link(obj)
            obj.data.materials.append(mat)
            build_s = round(time.perf_counter() - t0, 3)

            render_paths: dict[str, str] = {}
            tag_prefix = f"w{gw}_t{int(round(tear_frac * 1000)):03d}"
            for deg in angles:
                rad = math.radians(deg)
                cam.location = Vector((
                    radius * math.sin(rad),
                    pivot_y - radius * math.cos(rad),
                    cam_z,
                ))
                cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
                bpy.context.view_layer.update()

                png_path = out_dir / f"{tag_prefix}_pan_{_angle_tag(deg)}.png"
                scene.render.filepath = str(png_path)
                bpy.ops.render.render(write_still=True)
                render_paths[str(int(round(deg)))] = str(png_path)

            # Free mesh datablock immediately to keep RAM flat
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh, do_unlink=True)

            results.append(
                {
                    "grid_w": gw,
                    "grid_h": ny,
                    "tear_threshold_pct": round(tear_frac * 100.0, 2),
                    "total_tris": kept_tris,
                    "torn_discontinuity_tris": torn_tris,
                    "build_time_s": build_s,
                    "renders": render_paths,
                }
            )

    return results


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    depth_p = Path(args[0]).resolve()
    out_p = Path(args[1]).resolve()
    piv_y = float(args[2])
    gws = [int(x) for x in args[3].split(",") if x.strip()]
    trs = [float(x) for x in args[4].split(",") if x.strip()]
    angs = [float(x) for x in args[5].split(",") if x.strip()]
    smpls = int(args[6]) if len(args) >= 7 else 4
    res = run_scene_sweep(depth_p, out_p, piv_y, gws, trs, angs, samples=smpls)
    print(f"[concept2mesh-sweep] {json.dumps(res)}")
