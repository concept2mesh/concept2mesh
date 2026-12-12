"""Self-contained unit & smoke tests for concept2mesh.

Generates a synthetic 3-layer concept art scene (dark foreground frame, mid cliff,
far mountain), exercises Stages 2 -> 3 -> 4, validates ``scene_manifest.json``,
SVG XML validity, and (when Blender is installed) verifies ``scene.glb`` / ``scene.blend``
output, glTF ``extras`` metadata, and Branch 2 mesh optimization + Cycles baking.
"""

from __future__ import annotations

import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from concept2mesh.blender_utils import BlenderNotFoundError, find_blender
from concept2mesh.cli import app
from concept2mesh.pipeline.depth import normalize_depth
from concept2mesh.pipeline.segment import segment_depth_planes
from concept2mesh.pipeline.vectorize import vectorize_layers
from concept2mesh.schema import ImageSize, LayerSpec, SceneManifest


def _make_synthetic_3layer_scene(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """Create a 640x360 synthetic 3-layer concept art image and matching depth map.

    Layers (front to back):
    1. Dark foreground framing silhouette (depth ~0.12, hex ~#1A1E26)
    2. Midground playable cliff plateau   (depth ~0.48, hex ~#7E5C40)
    3. Far background mountain range      (depth ~0.88, hex ~#5A7FA3)
    """
    width, height = 640, 360
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), 0.88, dtype=np.float32)

    # Layer 3 (far): sky & mountain range fill (#5A7FA3)
    rgb[:, :] = (90, 127, 163)
    mountain_pts = np.array(
        [[0, 250], [110, 90], [230, 180], [360, 70], [490, 175], [640, 95], [640, 360], [0, 360]],
        dtype=np.int32,
    )
    cv2.fillPoly(rgb, [mountain_pts], (82, 118, 154))

    # Layer 2 (mid): playable cliff plateau (#7E5C40)
    cliff_pts = np.array(
        [[70, 360], [95, 220], [240, 205], [410, 215], [545, 235], [570, 360]],
        dtype=np.int32,
    )
    cv2.fillPoly(rgb, [cliff_pts], (126, 92, 64))
    cv2.fillPoly(depth, [cliff_pts], 0.48)

    # Layer 1 (foreground): dark framing border around edges with open center window (#1A1E26)
    fg_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(fg_mask, (0, 0), (width - 1, height - 1), 255, thickness=-1)
    window_pts = np.array(
        [[75, 45], [565, 45], [540, 305], [100, 305]],
        dtype=np.int32,
    )
    cv2.fillPoly(fg_mask, [window_pts], 0)
    rgb[fg_mask > 0] = (26, 30, 38)
    depth[fg_mask > 0] = 0.12

    img_path = tmp_path / "synthetic_concept.png"
    Image.fromarray(rgb, mode="RGB").save(img_path)
    np.save(tmp_path / "depth_map.npy", depth)
    return img_path, depth


def _parse_glb_json(glb_path: Path) -> dict:
    """Read the embedded JSON chunk from a binary glTF 2.0 (``.glb``) file."""
    data = glb_path.read_bytes()
    assert len(data) >= 20, "GLB file is too small to contain a valid header"
    magic, version, total_length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF", f"Invalid GLB magic header: {magic!r}"
    assert version == 2, f"Expected glTF version 2, got {version}"
    assert total_length == len(data), "GLB length header does not match file size"

    chunk_len, chunk_type = struct.unpack_from("<I4s", data, 12)
    assert chunk_type == b"JSON", f"First GLB chunk should be JSON, got {chunk_type!r}"
    json_bytes = data[20 : 20 + chunk_len]
    return json.loads(json_bytes.decode("utf-8"))


def _write_uv_sphere_obj(obj_path: Path, rings: int = 24, sectors: int = 36) -> int:
    """Write a watertight triangulated UV sphere ``.obj`` (~1,600+ tris) for optimize tests."""
    verts: list[tuple[float, float, float]] = [(0.0, 1.0, 0.0)]  # top pole (1-based index 1)
    for r in range(1, rings):
        phi = math.pi * r / rings
        y = math.cos(phi)
        sin_phi = math.sin(phi)
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            x = sin_phi * math.cos(theta)
            z = sin_phi * math.sin(theta)
            verts.append((x, y, z))
    verts.append((0.0, -1.0, 0.0))  # bottom pole

    faces: list[tuple[int, int, int]] = []
    # Top cap
    for s in range(sectors):
        n = (s + 1) % sectors
        faces.append((1, 2 + s, 2 + n))
    # Middle rings
    for r in range(rings - 2):
        row0 = 2 + r * sectors
        row1 = row0 + sectors
        for s in range(sectors):
            n = (s + 1) % sectors
            v00, v01 = row0 + s, row0 + n
            v10, v11 = row1 + s, row1 + n
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    # Bottom cap
    bottom_idx = len(verts)
    last_row = 2 + (rings - 2) * sectors
    for s in range(sectors):
        n = (s + 1) % sectors
        faces.append((bottom_idx, last_row + n, last_row + s))

    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(faces)


def _has_blender() -> bool:
    try:
        find_blender()
        return True
    except BlenderNotFoundError:
        return False


def test_normalize_depth_disparity_and_constant_guard() -> None:
    raw = np.array([[10.0, 5.0], [2.0, 0.0]], dtype=np.float32)
    norm = normalize_depth(raw, invert=True)
    assert norm.dtype == np.float32
    assert math.isclose(float(norm[0, 0]), 0.0, abs_tol=1e-6)  # highest disparity -> closest (0.0)
    assert math.isclose(float(norm[1, 1]), 1.0, abs_tol=1e-6)  # lowest disparity -> farthest (1.0)

    flat = np.full((8, 8), 3.14, dtype=np.float32)
    flat_norm = normalize_depth(flat, invert=True)
    assert np.all(flat_norm == 0.0)


def test_scene_manifest_schema_validation(tmp_path: Path) -> None:
    manifest = SceneManifest(
        source_image="art/test.png",
        image_size=ImageSize(width=640, height=360),
        layers=[
            LayerSpec(
                id="layer_00_playable_terrain",
                svg_path="svgs/layer_00.svg",
                mean_depth=0.45,
                z_offset=3.6,
                extrude_depth=0.65,
                bevel_width=0.03,
                bevel_resolution=1,
                base_color_hex="#7e5c40",
                role="playable_terrain",
                collider=True,
            )
        ],
    )
    out_file = manifest.to_json_file(tmp_path / "scene_manifest.json")
    reloaded = SceneManifest.from_json_file(out_file)
    assert reloaded.layers[0].base_color_hex == "#7E5C40"
    assert reloaded.layers[0].collider is True

    with pytest.raises(ValueError):
        LayerSpec(
            id="bad",
            svg_path="bad.svg",
            mean_depth=0.5,
            z_offset=1.0,
            base_color_hex="not-a-color",
            role="midground",
            collider=False,
        )


def test_stages_2_3_and_4_synthetic_scene(tmp_path: Path) -> None:
    """Run Stages 2 -> 3 -> 4 on a synthetic 3-layer concept art image."""
    img_path, depth_map = _make_synthetic_3layer_scene(tmp_path)
    out_dir = tmp_path / "scene_out"

    # Stage 2: Segment depth planes
    layers = segment_depth_planes(
        img_path,
        depth_map,
        out_dir,
        num_layers=3,
        method="quantile",
    )
    assert len(layers) == 3
    assert [layer.role for layer in layers] == [
        "foreground_silhouette",
        "playable_terrain",
        "background",
    ]
    assert [layer.collider for layer in layers] == [False, True, False]
    assert layers[0].mean_depth < layers[1].mean_depth < layers[2].mean_depth
    for layer in layers:
        assert layer.mask_path.is_file()

    # Stage 3: Vectorize to simplified SVGs + scene_manifest.json (diorama style: textured front + solid sides)
    manifest, manifest_path = vectorize_layers(
        layers,
        image_size=(640, 360),
        out_dir=out_dir,
        source_image=img_path,
        epsilon=0.002,
        tracer="opencv",
        style="diorama",
    )
    assert manifest_path.is_file()

    reloaded = SceneManifest.from_json_file(manifest_path)
    assert reloaded.source_image_path is not None
    assert reloaded.config.project_texture is True
    assert reloaded.config.style == "diorama"
    assert len(reloaded.layers) == 3
    for spec in reloaded.layers:
        svg_file = out_dir / spec.svg_path
        assert svg_file.is_file()
        root = ET.fromstring(svg_file.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")
        assert root.attrib.get("viewBox") == "0 0 640 360"
        paths = [el for el in root.iter() if el.tag.endswith("path")]
        assert len(paths) >= 1
        assert "Z" in paths[0].attrib.get("d", "")
        assert spec.vertex_count is not None and spec.vertex_count >= 3

    # Verify background backdrop defaults to thin flat slab
    bg_spec = next(spec for spec in reloaded.layers if spec.role == "background")
    assert bg_spec.extrude_depth == pytest.approx(0.05)
    assert bg_spec.bevel_width == pytest.approx(0.0)

    # Stage 4: Headless Blender assembly (skipped gracefully if Blender is absent in CI)
    if not _has_blender():
        pytest.skip("Local Blender installation not found; skipping Stage 4 Blender verification.")

    runner = CliRunner()
    result = runner.invoke(app, ["build", str(manifest_path), "--out", str(out_dir)])
    assert result.exit_code == 0, f"CLI build failed:\n{result.output}"

    blend_file = out_dir / "scene.blend"
    glb_file = out_dir / "scene.glb"
    assert blend_file.is_file() and blend_file.stat().st_size > 1000
    assert glb_file.is_file() and glb_file.stat().st_size > 1000

    # Verify glTF JSON contains all 3 layer nodes with custom engine metadata (`extras`),
    # planar UVs (TEXCOORD_0), 2-slot materials (textured front/back + solid sides),
    # packed texture image, exact 1:1 depth thickness, and zero depth overlap.
    gltf = _parse_glb_json(glb_file)
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    accessors = gltf.get("accessors", [])
    materials = gltf.get("materials", [])
    images = gltf.get("images", [])
    assert len(images) >= 1, "Expected packed source concept art texture in scene.glb"

    spec_by_id = {spec.id: spec for spec in reloaded.layers}

    roles_found: dict[str, bool] = {}
    frustum_by_role: dict[str, float] = {}
    depth_intervals: list[tuple[float, float, str]] = []

    for node in nodes:
        extras = node.get("extras")
        if not isinstance(extras, dict) or "role" not in extras:
            continue
        roles_found[extras["role"]] = extras["collider"]
        frustum_by_role[extras["role"]] = float(extras["frustum_scale"])

        layer_id = extras["layer_id"]
        spec = spec_by_id[layer_id]
        mesh_idx = node["mesh"]
        tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])

        prims = meshes[mesh_idx]["primitives"]
        assert len(prims) == 2, (
            f"Layer {layer_id} expected 2 material-slot primitives (front/back + sides), got {len(prims)}"
        )

        has_textured_slot = False
        has_solid_slot = False
        z_mins: list[float] = []
        z_maxs: list[float] = []
        for prim in prims:
            attrs = prim["attributes"]
            assert "TEXCOORD_0" in attrs, f"Layer {layer_id} primitive missing planar UV TEXCOORD_0"
            pos_acc = accessors[attrs["POSITION"]]
            z_mins.append(pos_acc["min"][2] + tz)
            z_maxs.append(pos_acc["max"][2] + tz)

            mat = materials[prim["material"]]
            pbr = mat.get("pbrMetallicRoughness", {})
            if "baseColorTexture" in pbr:
                has_textured_slot = True
            else:
                has_solid_slot = True

        assert has_textured_slot and has_solid_slot, (
            f"Layer {layer_id} must have both a textured front/back slot and a solid side slot"
        )

        world_z_min = min(z_mins)
        world_z_max = max(z_maxs)
        actual_thickness = world_z_max - world_z_min
        expected_thickness = spec.extrude_depth + 2.0 * spec.bevel_width
        assert actual_thickness == pytest.approx(expected_thickness, abs=0.05), (
            f"Layer {layer_id} depth thickness {actual_thickness:.4f}m != "
            f"expected {expected_thickness:.4f}m"
        )
        depth_intervals.append((world_z_min, world_z_max, layer_id))

    assert roles_found == {
        "foreground_silhouette": False,
        "playable_terrain": True,
        "background": False,
    }
    # Deeper layers must frustum-scale wider to fill the 16:9 camera frame
    assert frustum_by_role["foreground_silhouette"] == pytest.approx(1.0, abs=1e-3)
    assert frustum_by_role["playable_terrain"] > 1.2
    assert frustum_by_role["background"] > frustum_by_role["playable_terrain"]

    # Ensure strictly disjoint (non-overlapping) depth intervals across all layers
    depth_intervals.sort(key=lambda item: item[0])
    for i in range(len(depth_intervals) - 1):
        prev_min, prev_max, prev_id = depth_intervals[i]
        next_min, next_max, next_id = depth_intervals[i + 1]
        assert prev_max < next_min, (
            f"Depth overlap between {prev_id} [{prev_min:.3f}, {prev_max:.3f}] "
            f"and {next_id} [{next_min:.3f}, {next_max:.3f}]"
        )


@pytest.mark.skipif(not _has_blender(), reason="Local Blender installation not found.")
def test_optimize_branch_decimate_and_bake(tmp_path: Path) -> None:
    """Verify Branch 2 headless Blender auto-retopo and Cycles Normal/Albedo/AO baking."""
    sphere_obj = tmp_path / "high_sphere.obj"
    source_tris = _write_uv_sphere_obj(sphere_obj, rings=24, sectors=36)
    assert source_tris > 1200

    out_dir = tmp_path / "opt_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "optimize",
            str(sphere_obj),
            "--out",
            str(out_dir),
            "--target-tris",
            "400",
            "--bake-res",
            "256",
        ],
    )
    assert result.exit_code == 0, f"CLI optimize failed:\n{result.output}"

    glb_file = out_dir / "optimized.glb"
    blend_file = out_dir / "optimized.blend"
    report_file = out_dir / "optimize_report.json"

    assert glb_file.is_file() and glb_file.stat().st_size > 1000
    assert blend_file.is_file()
    assert report_file.is_file()

    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["original_tris"] == source_tris
    assert report["optimized_tris"] <= 450
    assert (out_dir / "textures" / "baked_normal.png").is_file()
    assert (out_dir / "textures" / "baked_albedo.png").is_file()
    assert (out_dir / "textures" / "baked_ao.png").is_file()

    gltf = _parse_glb_json(glb_file)
    assert len(gltf.get("meshes", [])) >= 1
    assert len(gltf.get("images", [])) >= 2


def test_vtracer_polygon_backend(tmp_path: Path) -> None:
    """Verify optional vtracer polygon mode produces valid SVGs and manifest."""
    pytest.importorskip("vtracer")
    img_path, depth_map = _make_synthetic_3layer_scene(tmp_path)
    out_dir = tmp_path / "vtracer_out"

    layers = segment_depth_planes(img_path, depth_map, out_dir, num_layers=3)
    manifest, manifest_path = vectorize_layers(
        layers,
        image_size=(640, 360),
        out_dir=out_dir,
        epsilon=0.005,
        tracer="vtracer",
    )
    assert manifest_path.is_file()
    assert len(manifest.layers) == 3
    for spec in manifest.layers:
        svg_file = out_dir / spec.svg_path
        root = ET.fromstring(svg_file.read_text(encoding="utf-8"))
        paths = [el for el in root.iter() if el.tag.endswith("path")]
        assert len(paths) >= 1


def test_close_depth_planes_enforce_non_overlapping_clearance(tmp_path: Path) -> None:
    """Even when two distant layers have near-identical mean_depth, z_offset stays non-overlapping."""
    from concept2mesh.pipeline.segment import SegmentedLayer

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 255
    mask_path = tmp_path / "m.png"
    Image.fromarray(mask, mode="L").save(mask_path)

    layers = [
        SegmentedLayer(0, "layer_00_foreground_silhouette", "foreground_silhouette", False, mask, mask_path, 0.35, 0.35, "#111111", 3600),
        SegmentedLayer(1, "layer_01_playable_terrain", "playable_terrain", True, mask, mask_path, 0.60, 0.60, "#444444", 3600),
        SegmentedLayer(2, "layer_02_midground", "midground", False, mask, mask_path, 0.935, 0.935, "#777777", 3600),
        SegmentedLayer(3, "layer_03_background", "background", False, mask, mask_path, 0.939, 0.939, "#EEEEEE", 3600),
    ]
    manifest, _ = vectorize_layers(layers, image_size=(100, 100), out_dir=tmp_path / "clearance_out")
    assert manifest.layers[0].z_offset == pytest.approx(0.0)
    assert manifest.layers[-1].extrude_depth == pytest.approx(0.02)
    assert manifest.layers[-1].bevel_width == pytest.approx(0.0)

    for prev, cur in zip(manifest.layers, manifest.layers[1:]):
        half_sum = 0.5 * (prev.extrude_depth + cur.extrude_depth) + prev.bevel_width + cur.bevel_width
        assert cur.z_offset - prev.z_offset > half_sum + 0.20


def test_inpainting_seamless_style_and_godot_engine(tmp_path: Path) -> None:
    """Verify per-layer occlusion inpainting, --style seamless, and --engine godot -col naming."""
    img_path, depth_map = _make_synthetic_3layer_scene(tmp_path)
    out_dir = tmp_path / "seamless_godot"

    layers = segment_depth_planes(img_path, depth_map, out_dir, num_layers=3, method="quantile")
    manifest, manifest_path = vectorize_layers(
        layers,
        image_size=(640, 360),
        out_dir=out_dir,
        source_image=img_path,
        epsilon=0.002,
        style="seamless",
        engine="godot",
    )

    assert manifest.config.style == "seamless"
    assert manifest.config.engine == "godot"

    # Layer 0 points to source image; layers 1+ point to generated inpainted textures
    assert manifest.layers[0].texture_path == img_path.resolve().as_posix()
    for idx, spec in enumerate(manifest.layers[1:], start=1):
        assert spec.texture_path == f"textures/layer_{idx:02d}_inpainted.png"
        tex_file = out_dir / spec.texture_path
        assert tex_file.is_file()

    # Check inpainting actually replaced dark foreground frame pixels on deeper layer textures
    orig_rgb = np.asarray(Image.open(img_path).convert("RGB"))
    bg_inpainted = np.asarray(Image.open(out_dir / manifest.layers[2].texture_path).convert("RGB"))
    # Top-left corner (10, 10) is dark foreground frame (#1A1E26, mean ~31) in original image,
    # and should be brighter blue-slate after inpainting out the foreground frame.
    assert float(bg_inpainted[10, 10].mean()) > float(orig_rgb[10, 10].mean()) + 20.0

    # Seamless style produces thin non-beveled cards
    for spec in manifest.layers:
        assert 0.02 <= spec.extrude_depth <= 0.05
        assert spec.bevel_width == pytest.approx(0.0)

    if not _has_blender():
        pytest.skip("Local Blender installation not found; skipping Godot GLB check.")

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["build", str(manifest_path), "--out", str(out_dir), "--engine", "godot"],
    )
    assert result.exit_code == 0, f"CLI build failed:\n{result.output}"

    glb_file = out_dir / "scene.glb"
    gltf = _parse_glb_json(glb_file)
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    accessors = gltf.get("accessors", [])
    materials = gltf.get("materials", [])
    images = gltf.get("images", [])

    # Layer 0 source + Layer 1 & 2 inpainted textures packed into GLB
    assert len(images) == 3, f"Expected 3 packed textures (1 source + 2 inpainted), got {len(images)}"

    node_names = {node["name"] for node in nodes if isinstance(node.get("extras"), dict) and "role" in node["extras"]}
    assert "layer_01_playable_terrain-col" in node_names
    assert "layer_00_foreground_silhouette" in node_names
    assert "layer_02_background" in node_names

    for node in nodes:
        extras = node.get("extras")
        if not isinstance(extras, dict) or "role" not in extras:
            continue
        assert "z_offset" in extras
        assert "collider" in extras
        tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])
        prims = meshes[node["mesh"]]["primitives"]
        z_mins = [accessors[p["attributes"]["POSITION"]]["min"][2] + tz for p in prims]
        z_maxs = [accessors[p["attributes"]["POSITION"]]["max"][2] + tz for p in prims]
        assert (max(z_maxs) - min(z_mins)) <= 0.06
        for prim in prims:
            pbr = materials[prim["material"]].get("pbrMetallicRoughness", {})
            assert "baseColorTexture" in pbr, "Seamless style should texture both front/back and side walls"


def test_ground_layers_fills_terrain_down_to_bottom(tmp_path: Path) -> None:
    """Verify --ground-layers fills playable_terrain/midground columns down to bottom edge."""
    img_path, depth_map = _make_synthetic_3layer_scene(tmp_path)

    # Clear the bottom 30px of the mid cliff in depth_map to simulate foreground occlusion
    # leaving a floating bottom gap on the playable_terrain mask.
    occluded_depth = depth_map.copy()
    occluded_depth[310:360, 150:480] = 0.12

    ungrounded = segment_depth_planes(
        img_path, occluded_depth, tmp_path / "ungrounded", num_layers=3, ground_layers=False
    )
    grounded = segment_depth_planes(
        img_path, occluded_depth, tmp_path / "grounded", num_layers=3, ground_layers=True
    )

    terrain_raw = next(l for l in ungrounded if l.role == "playable_terrain")
    terrain_gnd = next(l for l in grounded if l.role == "playable_terrain")

    # Bottom row under the cliff is empty without grounding, filled with grounding
    assert int(terrain_raw.mask[-1, 320]) == 0
    assert int(terrain_gnd.mask[-1, 320]) == 255
    assert terrain_gnd.pixel_count > terrain_raw.pixel_count

    # Background role should remain untouched by grounding
    bg_raw = next(l for l in ungrounded if l.role == "background")
    bg_gnd = next(l for l in grounded if l.role == "background")
    assert np.array_equal(bg_raw.mask, bg_gnd.mask)


def test_non_foreground_dilation_prevents_hairline_gaps(tmp_path: Path) -> None:
    """Verify non-foreground masks dilate slightly while foreground silhouette stays exact."""
    img_path, depth_map = _make_synthetic_3layer_scene(tmp_path)
    no_dilate = segment_depth_planes(
        img_path, depth_map, tmp_path / "d0", num_layers=3, layer_dilation_px=0
    )
    dilated = segment_depth_planes(
        img_path, depth_map, tmp_path / "d4", num_layers=3, layer_dilation_px=4
    )

    assert np.array_equal(no_dilate[0].mask, dilated[0].mask)  # foreground untouched
    assert dilated[1].pixel_count > no_dilate[1].pixel_count
    assert dilated[2].pixel_count > no_dilate[2].pixel_count


def _make_synthetic_logo_image(tmp_path: Path) -> Path:
    """Create a 640x420 synthetic logo with a colored geometric emblem and crisp dark text."""
    width, height = 640, 420
    bgr = np.full((height, width, 3), 255, dtype=np.uint8)

    # Colored emblem in upper half (orange diamond + teal circle)
    diamond = np.array([[320, 40], [430, 140], [320, 240], [210, 140]], dtype=np.int32)
    cv2.fillPoly(bgr, [diamond], (40, 115, 245))  # vivid orange in BGR
    cv2.circle(bgr, (320, 140), 46, (210, 175, 25), thickness=-1)  # teal in BGR

    # Crisp dark navy text below the emblem
    cv2.putText(
        bgr,
        "ALPHA LOGO",
        (95, 345),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.1,
        (56, 31, 26),  # deep navy #1A1F38 in BGR
        7,
        cv2.LINE_AA,
    )

    img_path = tmp_path / "synthetic_logo.png"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb, mode="RGB").save(img_path)
    return img_path


def _find_svg_group(root: ET.Element, group_id: str) -> ET.Element | None:
    for el in root.iter():
        if el.tag.endswith("g") and el.attrib.get("id") == group_id:
            return el
    return None


def test_svg_subcommand_text_mode_off_and_remove_bg(tmp_path: Path) -> None:
    """Verify `concept2mesh svg --text-mode off` traces cleanly without requiring OCR."""
    pytest.importorskip("vtracer")
    logo_path = _make_synthetic_logo_image(tmp_path)
    out_svg = tmp_path / "logo_off.svg"

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "svg",
            str(logo_path),
            "--out",
            str(out_svg),
            "--text-mode",
            "off",
            "--max-colors",
            "5",
            "--remove-bg",
        ],
    )
    assert result.exit_code == 0, f"CLI svg --text-mode off failed:\n{result.output}"
    assert out_svg.is_file()

    svg_text = out_svg.read_text(encoding="utf-8")
    assert "ns0:" not in svg_text, "Output SVG must register default SVG namespace cleanly"

    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert root.attrib.get("viewBox") == "0 0 640 420"

    artwork_g = _find_svg_group(root, "artwork")
    typography_g = _find_svg_group(root, "typography")
    assert artwork_g is not None
    assert typography_g is not None

    artwork_paths = [el for el in artwork_g.iter() if el.tag.endswith("path")]
    assert len(artwork_paths) >= 2
    assert len(list(typography_g)) == 0


def test_svg_subcommand_text_mode_native(tmp_path: Path) -> None:
    """Verify `concept2mesh svg --text-mode native` emits editable <text> in <g id='typography'>."""
    pytest.importorskip("vtracer")
    pytest.importorskip("rapidocr_onnxruntime")
    logo_path = _make_synthetic_logo_image(tmp_path)
    out_svg = tmp_path / "logo_native.svg"

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "svg",
            str(logo_path),
            "--out",
            str(out_svg),
            "--text-mode",
            "native",
            "--font",
            "Inter, Arial, sans-serif",
        ],
    )
    assert result.exit_code == 0, f"CLI svg --text-mode native failed:\n{result.output}"
    assert out_svg.is_file()

    svg_text = out_svg.read_text(encoding="utf-8")
    assert "ns0:" not in svg_text

    root = ET.fromstring(svg_text)
    assert root.attrib.get("viewBox") == "0 0 640 420"

    artwork_g = _find_svg_group(root, "artwork")
    typography_g = _find_svg_group(root, "typography")
    assert artwork_g is not None
    assert typography_g is not None

    artwork_paths = [el for el in artwork_g.iter() if el.tag.endswith("path")]
    assert len(artwork_paths) >= 1

    text_els = [el for el in typography_g.iter() if el.tag.endswith("text")]
    assert len(text_els) >= 1, "Expected at least one OCR-detected <text> element"
    combined_text = " ".join((el.text or "") for el in text_els).upper()
    assert "ALPHA" in combined_text or "LOGO" in combined_text
    assert text_els[0].attrib.get("font-family") == "Inter, Arial, sans-serif"
    assert text_els[0].attrib.get("font-weight") == "700"
    assert text_els[0].attrib.get("fill", "").startswith("#")


def test_svg_subcommand_text_mode_trace(tmp_path: Path) -> None:
    """Verify `concept2mesh svg --text-mode trace` traces crisp 1-bit text paths in <g id='typography'>."""
    pytest.importorskip("vtracer")
    pytest.importorskip("rapidocr_onnxruntime")
    logo_path = _make_synthetic_logo_image(tmp_path)
    out_svg = tmp_path / "logo_trace.svg"

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "svg",
            str(logo_path),
            "--out",
            str(out_svg),
            "--text-mode",
            "trace",
        ],
    )
    assert result.exit_code == 0, f"CLI svg --text-mode trace failed:\n{result.output}"
    assert out_svg.is_file()

    svg_text = out_svg.read_text(encoding="utf-8")
    assert "ns0:" not in svg_text

    root = ET.fromstring(svg_text)
    assert root.attrib.get("viewBox") == "0 0 640 420"

    artwork_g = _find_svg_group(root, "artwork")
    typography_g = _find_svg_group(root, "typography")
    assert artwork_g is not None
    assert typography_g is not None

    artwork_paths = [el for el in artwork_g.iter() if el.tag.endswith("path")]
    assert len(artwork_paths) >= 1

    traced_groups = [
        el for el in typography_g if el.tag.endswith("g") and "translate(" in el.attrib.get("transform", "")
    ]
    assert len(traced_groups) >= 1, "Expected translated <g> wrapper(s) for traced text"

    traced_paths = [el for el in typography_g.iter() if el.tag.endswith("path")]
    assert len(traced_paths) >= 4, "Expected traced glyph paths inside <g id='typography'>"
    # All traced text paths should be recolored to the sampled foreground hex (not pure #000000 default unless sampled)
    fills = {el.attrib.get("fill", "") for el in traced_paths}
    assert all(fill.startswith("#") and len(fill) == 7 for fill in fills)


def test_prop_subcommand_synthetic_rgba_and_godot_collider(tmp_path: Path) -> None:
    """Verify `concept2mesh prop` on a synthetic RGBA shape (bottom-center origin, budget, -col)."""
    size = 256
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    dist2 = (xx - 128) ** 2 + (yy - 128) ** 2
    inside = dist2 <= 84**2

    # Painted teal-to-gold gradient inside circle, completely transparent outside
    rgba[:, :, 0] = np.where(inside, np.clip(40 + xx * 0.6, 0, 255), 0).astype(np.uint8)
    rgba[:, :, 1] = np.where(inside, 165, 0).astype(np.uint8)
    rgba[:, :, 2] = np.where(inside, 190, 0).astype(np.uint8)
    rgba[:, :, 3] = np.where(inside, 255, 0).astype(np.uint8)

    prop_img = tmp_path / "magic_orb.png"
    Image.fromarray(rgba, mode="RGBA").save(prop_img)

    out_dir = tmp_path / "prop_out"
    if not _has_blender():
        # Still verify CPU asset preparation when Blender is absent in CI
        from concept2mesh.pipeline.prop_mesh import prepare_prop_assets

        assets = prepare_prop_assets(prop_img, out_dir, skip_rembg=True, use_depth=False)
        assert assets.albedo_path.is_file()
        assert assets.alpha_path.is_file()
        assert assets.heightmap_path.is_file()
        hm = cv2.imread(str(assets.heightmap_path), cv2.IMREAD_UNCHANGED)
        assert hm is not None and hm.dtype == np.uint16 and int(hm.max()) > 60000
        pytest.skip("Local Blender installation not found; skipping Blender prop sculpting check.")

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "prop",
            str(prop_img),
            "--out",
            str(out_dir),
            "--height",
            "2.0",
            "--thickness",
            "0.40",
            "--target-tris",
            "1200",
            "--engine",
            "godot",
            "--skip-rembg",
            "--skip-depth",
        ],
    )
    assert result.exit_code == 0, f"CLI prop failed:\n{result.output}"

    # Verify intermediate assets including 16-bit heightmap and edge-bled albedo
    albedo_file = out_dir / "albedo.png"
    alpha_file = out_dir / "alpha.png"
    heightmap_file = out_dir / "heightmap.png"
    assert albedo_file.is_file() and alpha_file.is_file() and heightmap_file.is_file()

    hm_u16 = cv2.imread(str(heightmap_file), cv2.IMREAD_UNCHANGED)
    assert hm_u16 is not None and hm_u16.dtype == np.uint16
    assert int(hm_u16.max()) > 60000

    albedo_arr = np.asarray(Image.open(albedo_file).convert("RGB"))
    # Corner pixel outside transparent border should be edge-bled/filled (not black 0,0,0)
    assert int(albedo_arr[0, 0].sum()) > 100

    glb_file = out_dir / "prop.glb"
    blend_file = out_dir / "prop.blend"
    assert glb_file.is_file() and glb_file.stat().st_size > 1000
    assert blend_file.is_file()

    gltf = _parse_glb_json(glb_file)
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    accessors = gltf.get("accessors", [])
    images = gltf.get("images", [])

    assert len(images) >= 1, "Expected packed albedo texture in prop.glb"

    node_by_name = {n["name"]: n for n in nodes if "name" in n}
    assert "magic_orb" in node_by_name
    assert "magic_orb-col" in node_by_name, "Expected Godot convex-hull collider node 'magic_orb-col'"

    prop_node = node_by_name["magic_orb"]
    prop_mesh = meshes[prop_node["mesh"]]
    prims = prop_mesh["primitives"]
    assert len(prims) >= 1

    total_tris = 0
    x_mins, x_maxs = [], []
    y_mins, y_maxs = [], []  # glTF +Y = Blender +Z (height)
    z_mins, z_maxs = [], []  # glTF -Z = Blender +Y (thickness)
    for prim in prims:
        attrs = prim["attributes"]
        assert "TEXCOORD_0" in attrs
        pos = accessors[attrs["POSITION"]]
        x_mins.append(pos["min"][0])
        x_maxs.append(pos["max"][0])
        y_mins.append(pos["min"][1])
        y_maxs.append(pos["max"][1])
        z_mins.append(pos["min"][2])
        z_maxs.append(pos["max"][2])
        if "indices" in prim:
            total_tris += accessors[prim["indices"]]["count"] // 3
        else:
            total_tris += pos["count"] // 3

    # Triangle budget check
    assert 100 <= total_tris <= 1350, f"Prop triangle count {total_tris} out of target budget (1200)"

    # Origin at bottom-center (X centered at 0, Z/depth centered at 0, Y_min=0, Y_max=2.0m)
    assert (min(x_mins) + max(x_maxs)) * 0.5 == pytest.approx(0.0, abs=0.05)
    assert (min(z_mins) + max(z_maxs)) * 0.5 == pytest.approx(0.0, abs=0.05)
    assert min(y_mins) == pytest.approx(0.0, abs=0.02)
    assert max(y_maxs) == pytest.approx(2.0, abs=0.05)
    # Inflated 3D thickness should be substantial (matching ~0.40m requested thickness)
    assert (max(z_maxs) - min(z_mins)) >= 0.25

    # Godot convex-hull collider must be strictly capped at <= 128 triangles
    col_node = node_by_name["magic_orb-col"]
    col_mesh = meshes[col_node["mesh"]]
    col_tris = sum(
        (accessors[p["indices"]]["count"] // 3) if "indices" in p else (accessors[p["attributes"]["POSITION"]]["count"] // 3)
        for p in col_mesh["primitives"]
    )
    assert 4 <= col_tris <= 128, f"Godot prop collider exceeded 128-tri cap: {col_tris}"



