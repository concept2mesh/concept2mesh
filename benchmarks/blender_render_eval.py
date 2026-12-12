"""Headless Blender Cycles CPU renderer & geometry inspector for JCGT benchmarks.

Supports four modes:
1. ``scene_pan``: Renders horizontal parallax camera pans at specified angles
   (e.g., ``0,-5,5,-10,10,-15,15``) with transparent film (``alpha == 0`` marks
   exact exposed disocclusion/background gaps) and reports mesh/memory stats.
2. ``prop_orbit``: Renders studio-lit azimuth orbit views (e.g., ``0,20,45,90``)
   of a sculpted 2.5D relief prop and audits watertightness, triangle count,
   volume, and bottom-center pivot accuracy via ``bmesh``.
3. ``gt_prop_create``: Builds a known ground-truth 3D Blender mesh (``boulder``
   or ``suzanne``) normalized to bottom-center height ``2.0 m``, saves
   ``gt_<kind>.blend`` + front-orthographic RGBA input image, and ray-casts exact
   silhouette + depth maps at the requested orbit angles.
4. ``prop_raycast_eval``: Ray-casts exact silhouette + metric depth maps of a
   reconstructed ``prop.blend`` from the EXACT same orbit camera rig as
   ``gt_prop_create`` so Python computes exact Silhouette IoU and Depth RMSE vs.
   azimuth angle (0°..90°).

Invoked via::

    blender --background [blend_file] --python benchmarks/blender_render_eval.py -- \
        <mode> <out_dir> <prefix> <angles_csv> [samples]
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector


def _peak_rss_mb() -> float:
    """Return current process peak RSS in megabytes using stdlib/OS APIs."""
    if os.name == "nt":
        from ctypes import wintypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        hproc = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
        return 0.0
    else:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(usage / divisor, 2)


def _parse_args() -> tuple[str, Path, str, list[float], int]:
    if "--" not in sys.argv:
        raise SystemExit(
            "Usage: blender --background [file.blend] --python blender_render_eval.py -- "
            "<scene_pan|prop_orbit|gt_prop_create|prop_raycast_eval> <out_dir> <prefix> <angles_csv> [samples]"
        )
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) < 4:
        raise SystemExit(f"Expected at least 4 args after `--`, got {len(args)}")
    mode = args[0].strip().lower()
    out_dir = Path(args[1]).resolve()
    prefix = args[2].strip()
    angles = [float(a.strip()) for a in args[3].split(",") if a.strip()]
    samples = int(args[4]) if len(args) >= 5 else 12
    return mode, out_dir, prefix, angles, samples


def _configure_cycles_cpu(samples: int, *, transparent_bg: bool = True) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = True
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = False
    scene.render.film_transparent = transparent_bg
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
    except Exception:
        pass


def _setup_world_light(color: tuple[float, float, float], strength: float) -> None:
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("EvalWorld")
    scene.world = world
    if getattr(world, "node_tree", None) is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new(type="ShaderNodeBackground")
    bg.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
    bg.inputs["Strength"].default_value = strength
    out = nt.nodes.new(type="ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _angle_tag(deg: float) -> str:
    val = int(round(deg))
    if val == 0:
        return "00"
    if val > 0:
        return f"p{val:02d}"
    return f"m{abs(val):02d}"


def _render_scene_pan(
    out_dir: Path,
    prefix: str,
    angles: list[float],
    samples: int,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_cycles_cpu(samples=samples, transparent_bg=True)
    _setup_world_light((1.0, 1.0, 1.0), strength=1.15)

    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        raise RuntimeError("No active camera found in scene.blend")

    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    total_tris = sum(
        sum(max(0, len(p.vertices) - 2) for p in o.data.polygons)
        for o in mesh_objs
    )
    total_verts = sum(len(o.data.vertices) for o in mesh_objs)

    sorted_objs = sorted(mesh_objs, key=lambda o: float(o.location.y))
    pivot_idx = 1 if len(sorted_objs) >= 2 else 0
    pivot_obj = sorted_objs[pivot_idx] if sorted_objs else None
    pivot_y = float(pivot_obj.location.y) if pivot_obj is not None else 0.0
    pivot_layer_id = str(pivot_obj.get("layer_id", pivot_obj.name)) if pivot_obj is not None else None

    base_loc = cam.location.copy()
    cam_z = base_loc.z
    radius = max(0.5, pivot_y - base_loc.y)
    target = Vector((0.0, pivot_y, cam_z))

    rendered: list[dict[str, object]] = []
    for deg in angles:
        rad = math.radians(deg)
        cam.location = Vector((
            radius * math.sin(rad),
            pivot_y - radius * math.cos(rad),
            cam_z,
        ))
        direction = target - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()

        img_path = out_dir / f"{prefix}_pan_{_angle_tag(deg)}.png"
        scene.render.filepath = str(img_path)
        bpy.ops.render.render(write_still=True)
        rendered.append({"angle_deg": deg, "path": str(img_path)})

    return {
        "mode": "scene_pan",
        "prefix": prefix,
        "layers": len(mesh_objs),
        "total_tris": total_tris,
        "total_verts": total_verts,
        "pan_camera": {
            "pivot_layer_index": pivot_idx,
            "pivot_layer_id": pivot_layer_id,
            "pivot_y_m": round(pivot_y, 4),
            "orbit_radius_m": round(radius, 4),
            "camera_base_y_m": round(float(base_loc.y), 4),
            "camera_z_m": round(float(cam_z), 4),
            "lens_mm": round(float(cam.data.lens), 2),
            "sensor_width_mm": round(float(cam.data.sensor_width), 2),
        },
        "pivot_y": round(pivot_y, 4),
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "renders": rendered,
        "blender_peak_rss_mb": _peak_rss_mb(),
    }


def _add_sun(name: str, energy: float, rot_deg: tuple[float, float, float]) -> None:
    light_data = bpy.data.lights.new(name=name, type="SUN")
    light_data.energy = energy
    light_data.angle = math.radians(15.0)
    light_obj = bpy.data.objects.new(name=name, object_data=light_data)
    light_obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    bpy.context.scene.collection.objects.link(light_obj)


def _audit_mesh_watertightness(mesh: bpy.types.Mesh) -> dict[str, object]:
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    boundary_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    non_manifold_edges = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    volume = abs(float(bm.calc_volume()))
    surface_area = float(sum(f.calc_area() for f in bm.faces))
    tris = sum(max(0, len(f.verts) - 2) for f in bm.faces)
    verts = len(bm.verts)

    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    bm.free()

    return {
        "verts": verts,
        "tris": tris,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "is_watertight": boundary_edges == 0 and non_manifold_edges == 0,
        "volume_m3": round(volume, 5),
        "surface_area_m2": round(surface_area, 5),
        "dimensions_m": [
            round(max(xs) - min(xs), 4),
            round(max(ys) - min(ys), 4),
            round(max(zs) - min(zs), 4),
        ],
        "pivot_offset_m": [
            round((min(xs) + max(xs)) * 0.5, 5),
            round((min(ys) + max(ys)) * 0.5, 5),
            round(min(zs), 5),
        ],
    }


def _raycast_camera_depth_and_mask(
    cam_obj: bpy.types.Object,
    res: int = 192,
) -> tuple[np.ndarray, np.ndarray]:
    """Cast a ``res x res`` perspective ray grid from ``cam_obj`` -> (mask_bool, depth_f32)."""
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cam_mat = cam_obj.matrix_world
    origin = cam_mat.translation
    # Camera local -Z is forward
    forward = (cam_mat.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()

    # view_frame returns 4 corners in camera space: top-right, bottom-right, bottom-left, top-left
    frame = [cam_mat @ c for c in cam_obj.data.view_frame(scene=scene)]
    tr, br, bl, tl = frame[0], frame[1], frame[2], frame[3]

    mask = np.zeros((res, res), dtype=bool)
    depth = np.full((res, res), np.nan, dtype=np.float32)

    for iy in range(res):
        v = (iy + 0.5) / res
        left_pt = tl.lerp(bl, v)
        right_pt = tr.lerp(br, v)
        for ix in range(res):
            u = (ix + 0.5) / res
            target_pt = left_pt.lerp(right_pt, u)
            ray_dir = (target_pt - origin).normalized()
            hit, loc, _norm, _idx, _obj, _mat = scene.ray_cast(depsgraph, origin, ray_dir)
            if hit:
                mask[iy, ix] = True
                depth[iy, ix] = float((loc - origin).dot(forward))

    return mask, depth


def _render_prop_orbit(
    out_dir: Path,
    prefix: str,
    angles: list[float],
    samples: int,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_cycles_cpu(samples=samples, transparent_bg=True)
    _setup_world_light((0.92, 0.94, 0.98), strength=0.65)

    _add_sun("KeyLight", energy=2.4, rot_deg=(55.0, 0.0, -35.0))
    _add_sun("FillLight", energy=0.9, rot_deg=(40.0, 0.0, 50.0))
    _add_sun("RimLight", energy=1.1, rot_deg=(65.0, 0.0, 155.0))

    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    prop_obj = next((o for o in mesh_objs if not o.name.endswith("-col")), mesh_objs[0])
    collider_obj = next((o for o in mesh_objs if o.name.endswith("-col")), None)

    if collider_obj is not None:
        collider_obj.hide_render = True
        collider_obj.hide_viewport = True

    audit = _audit_mesh_watertightness(prop_obj.data)
    collider_tris = (
        sum(max(0, len(p.vertices) - 2) for p in collider_obj.data.polygons)
        if collider_obj is not None
        else 0
    )

    dims = audit["dimensions_m"]
    max_dim = max(float(dims[0]), float(dims[1]), float(dims[2]), 0.5)
    target = Vector((0.0, 0.0, float(dims[2]) * 0.5))

    scene = bpy.context.scene
    scene.render.resolution_x = 800
    scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100

    cam_data = bpy.data.cameras.new(name="OrbitCamera")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new(name="OrbitCamera", object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    dist = max_dim * (50.0 / 36.0) * 1.25
    elev_rad = math.radians(6.0)

    rendered: list[dict[str, object]] = []
    for deg in angles:
        az = math.radians(deg)
        horiz = dist * math.cos(elev_rad)
        cam_obj.location = Vector((
            horiz * math.sin(az),
            -horiz * math.cos(az),
            target.z + dist * math.sin(elev_rad),
        ))
        direction = target - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()

        img_path = out_dir / f"{prefix}_orbit_{int(round(deg)):02d}.png"
        scene.render.filepath = str(img_path)
        bpy.ops.render.render(write_still=True)
        rendered.append({"angle_deg": deg, "path": str(img_path)})

    return {
        "mode": "prop_orbit",
        "prefix": prefix,
        "prop_name": prop_obj.name,
        "collider_name": collider_obj.name if collider_obj is not None else None,
        "collider_tris": collider_tris,
        "mesh_audit": audit,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "renders": rendered,
        "blender_peak_rss_mb": _peak_rss_mb(),
    }


def _normalize_obj_bottom_center(obj: bpy.types.Object, height_m: float = 2.0) -> list[float]:
    mesh = obj.data
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    cx = (min(xs) + max(xs)) * 0.5
    cy = (min(ys) + max(ys)) * 0.5
    min_z = min(zs)
    scale = height_m / max(1e-6, max(zs) - min_z)
    for v in mesh.vertices:
        v.co.x = (v.co.x - cx) * scale
        v.co.y = (v.co.y - cy) * scale
        v.co.z = (v.co.z - min_z) * scale
    mesh.update()
    return [
        round((max(xs) - min(xs)) * scale, 4),
        round((max(ys) - min(ys)) * scale, 4),
        round(height_m, 4),
    ]


def _gt_prop_create(
    out_dir: Path,
    kind: str,
    angles: list[float],
    samples: int,
) -> dict[str, object]:
    """Create a known 3D ground-truth mesh (``boulder`` or ``suzanne``), render front ortho
    RGBA input for ``concept2mesh prop``, and ray-cast exact GT silhouettes & depth maps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    if kind == "boulder":
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0)
        obj = bpy.context.active_object
        obj.name = "gt_boulder"
        # Deterministic organic faceted boulder displacement (squashed to realistic prop thickness)
        for v in obj.data.vertices:
            nx, ny, nz = v.co.x, v.co.y, v.co.z
            bump = 1.0 + 0.14 * math.sin(nx * 3.1 + 0.5) * math.cos(nz * 2.7) + 0.08 * math.cos(ny * 4.0)
            v.co.x *= bump * 0.95
            v.co.y *= bump * 0.48
            v.co.z *= bump * 1.05
        obj.data.update()
        base_rgba = (0.32, 0.36, 0.42, 1.0)
    elif kind == "suzanne":
        bpy.ops.mesh.primitive_monkey_add(size=2.0)
        obj = bpy.context.active_object
        obj.name = "gt_suzanne"
        sub = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        sub.levels = 2
        sub.render_levels = 2
        bpy.ops.object.modifier_apply(modifier=sub.name)
        base_rgba = (0.48, 0.31, 0.21, 1.0)
    elif kind == "torus_arch":
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.85,
            minor_radius=0.28,
            major_segments=48,
            minor_segments=24,
            rotation=(math.radians(90.0), 0.0, 0.0),
        )
        obj = bpy.context.active_object
        obj.name = "gt_torus_arch"
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        base_rgba = (0.42, 0.38, 0.34, 1.0)
    elif kind == "lantern_mesh":
        # Stylized tapered lantern body (beveled octagonal prism + cap + base)
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.45, depth=1.6)
        obj = bpy.context.active_object
        obj.name = "gt_lantern_mesh"
        for v in obj.data.vertices:
            t = (v.co.z + 0.8) / 1.6  # 0 at bottom, 1 at top
            profile = 0.65 + 0.45 * math.sin(t * math.pi)
            v.co.x *= profile
            v.co.y *= profile * 0.85
        obj.data.update()
        base_rgba = (0.62, 0.44, 0.18, 1.0)
    elif kind == "column":
        # Faceted architectural pillar with capital & base plinth
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.35, depth=2.0)
        obj = bpy.context.active_object
        obj.name = "gt_column"
        sub = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        sub.subdivision_type = "SIMPLE"
        sub.levels = 2
        bpy.ops.object.modifier_apply(modifier=sub.name)
        for v in obj.data.vertices:
            if abs(v.co.z) > 0.78:
                v.co.x *= 1.45
                v.co.y *= 1.45
            else:
                flute = 1.0 + 0.06 * math.cos(math.atan2(v.co.y, v.co.x) * 8.0)
                v.co.x *= flute
                v.co.y *= flute
        obj.data.update()
        base_rgba = (0.58, 0.56, 0.52, 1.0)
    else:
        raise ValueError(f"Unknown GT prop kind: {kind!r}")

    dims = _normalize_obj_bottom_center(obj, height_m=2.0)
    for p in obj.data.polygons:
        p.use_smooth = True

    mat = bpy.data.materials.new(name=f"mat_gt_{kind}")
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = base_rgba
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.72
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    _configure_cycles_cpu(samples=samples, transparent_bg=True)
    _setup_world_light((0.92, 0.94, 0.98), strength=0.65)
    _add_sun("KeyLight", energy=2.5, rot_deg=(50.0, 0.0, -35.0))
    _add_sun("FillLight", energy=1.0, rot_deg=(40.0, 0.0, 50.0))

    scene = bpy.context.scene
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100

    # 1. Front orthographic RGBA input for `concept2mesh prop`
    ortho_cam_data = bpy.data.cameras.new(name="OrthoCam")
    ortho_cam_data.type = "ORTHO"
    ortho_cam_data.ortho_scale = max(dims[0], dims[2]) * 1.25
    ortho_cam = bpy.data.objects.new(name="OrthoCam", object_data=ortho_cam_data)
    ortho_cam.location = (0.0, -6.0, dims[2] * 0.5)
    ortho_cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.collection.objects.link(ortho_cam)
    scene.camera = ortho_cam
    bpy.context.view_layer.update()

    front_png = out_dir / f"gt_{kind}_front.png"
    scene.render.filepath = str(front_png)
    bpy.ops.render.render(write_still=True)

    # 2. Exact ray-cast silhouette & depth maps on standardized 50mm orbit rig (fixed dist=5.0m)
    persp_data = bpy.data.cameras.new(name="EvalOrbitCam")
    persp_data.lens = 50.0
    persp_data.sensor_width = 36.0
    persp_cam = bpy.data.objects.new(name="EvalOrbitCam", object_data=persp_data)
    scene.collection.objects.link(persp_cam)
    scene.camera = persp_cam

    target = Vector((0.0, 0.0, 1.0))
    dist = 5.0
    ray_files: dict[str, str] = {}
    for deg in angles:
        az = math.radians(deg)
        persp_cam.location = Vector((dist * math.sin(az), -dist * math.cos(az), target.z))
        persp_cam.rotation_euler = (target - persp_cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()

        mask, depth = _raycast_camera_depth_and_mask(persp_cam, res=192)
        npz_path = out_dir / f"gt_{kind}_ray_{int(round(deg)):02d}.npz"
        np.savez_compressed(npz_path, mask=mask, depth=depth)
        ray_files[str(int(round(deg)))] = str(npz_path)

    return {
        "mode": "gt_prop_create",
        "kind": kind,
        "dimensions_m": dims,
        "front_png": str(front_png),
        "ray_files": ray_files,
        "blender_peak_rss_mb": _peak_rss_mb(),
    }


def _prop_raycast_eval(
    out_dir: Path,
    prefix: str,
    angles: list[float],
) -> dict[str, object]:
    """Ray-cast reconstructed ``prop.blend`` from the exact standardized 50mm orbit rig (dist=5.0m)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100

    # Hide collider object during ray-casting
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.endswith("-col"):
            o.hide_viewport = True
            o.hide_render = True

    persp_data = bpy.data.cameras.new(name="EvalOrbitCam")
    persp_data.lens = 50.0
    persp_data.sensor_width = 36.0
    persp_cam = bpy.data.objects.new(name="EvalOrbitCam", object_data=persp_data)
    scene.collection.objects.link(persp_cam)
    scene.camera = persp_cam

    target = Vector((0.0, 0.0, 1.0))
    dist = 5.0
    ray_files: dict[str, str] = {}
    for deg in angles:
        az = math.radians(deg)
        persp_cam.location = Vector((dist * math.sin(az), -dist * math.cos(az), target.z))
        persp_cam.rotation_euler = (target - persp_cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()

        mask, depth = _raycast_camera_depth_and_mask(persp_cam, res=192)
        npz_path = out_dir / f"{prefix}_ray_{int(round(deg)):02d}.npz"
        np.savez_compressed(npz_path, mask=mask, depth=depth)
        ray_files[str(int(round(deg)))] = str(npz_path)

    return {
        "mode": "prop_raycast_eval",
        "prefix": prefix,
        "ray_files": ray_files,
        "blender_peak_rss_mb": _peak_rss_mb(),
    }


if __name__ == "__main__":
    mode_arg, o_dir, pfx, angs, smpls = _parse_args()
    if mode_arg == "scene_pan":
        res = _render_scene_pan(o_dir, pfx, angs, smpls)
    elif mode_arg == "prop_orbit":
        res = _render_prop_orbit(o_dir, pfx, angs, smpls)
    elif mode_arg == "gt_prop_create":
        res = _gt_prop_create(o_dir, pfx, angs, smpls)
    elif mode_arg == "prop_raycast_eval":
        res = _prop_raycast_eval(o_dir, pfx, angs)
    else:
        raise SystemExit(f"Unsupported mode: {mode_arg!r}")
    print(f"[concept2mesh-eval] {json.dumps(res)}")
