"""Deterministic JSON IR Iteration Case Study (Meadow: seamless -> edited diorama + Godot -col).

Demonstrates editing `scene_manifest.json` directly (zero CV re-inference) and rebuilding
via Stage 4 (`build_scene_in_blender` / `concept2mesh build`), timed with 1 warm-up + 5 repeats,
with binary glTF 2.0 `extras` / `-col` audit and 32 spp Cycles before/after pan renders.

Outputs:
  - `paper/data/ir_case_study.json`
  - `paper/figures/raw/case_study_ir_before_p10.png`
  - `paper/figures/raw/case_study_ir_after_00.png`
  - `paper/figures/raw/case_study_ir_after_p10.png`
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

import concept2mesh
from concept2mesh.blender_utils import find_blender, run_blender_script
from concept2mesh.schema import SceneManifest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_MANIFEST = REPO_ROOT / "benchmarks" / "_work" / "scenes" / "meadow" / "full" / "scene_manifest.json"
SRC_WORK_DIR = SRC_MANIFEST.parent
CASE_WORK_DIR = REPO_ROOT / "benchmarks" / "_work" / "ir_case_study"
OUT_JSON = REPO_ROOT / "paper" / "data" / "ir_case_study.json"
RAW_FIG_DIR = REPO_ROOT / "paper" / "figures" / "raw"
BLENDER_SCENE_SCRIPT = REPO_ROOT / "src" / "concept2mesh" / "pipeline" / "blender_scene.py"
BLENDER_EVAL_SCRIPT = REPO_ROOT / "benchmarks" / "blender_render_eval.py"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_glb_binary(glb_path: Path) -> dict[str, Any]:
    """Parse binary glTF 2.0 header + JSON chunk to verify nodes, `-col` suffixes, and `extras`."""
    raw = glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError(f"Not a valid GLB file: {glb_path}")
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A:
        raise ValueError("First GLB chunk is not JSON")
    gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))

    nodes_report = []
    for node in gltf.get("nodes", []):
        name = node.get("name", "")
        nodes_report.append(
            {
                "name": name,
                "has_mesh": "mesh" in node,
                "is_godot_col": name.endswith("-col"),
                "extras": node.get("extras", {}),
            }
        )

    return {
        "glb_version": version,
        "file_size_kb": round(total_len / 1024.0, 2),
        "sha256": _sha256_file(glb_path),
        "mesh_count": len(gltf.get("meshes", [])),
        "material_count": len(gltf.get("materials", [])),
        "embedded_image_count": len(gltf.get("images", [])),
        "nodes": nodes_report,
        "godot_col_nodes": [n["name"] for n in nodes_report if n["is_godot_col"]],
    }


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "median": round(float(med), 4),
        "iqr": round(float(q75 - q25), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "n": int(arr.size),
    }


def _render_pan(blender_exe: Path, blend_path: Path, out_dir: Path, prefix: str, angles: list[int], samples: int) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        str(blend_path),
        "--python-exit-code",
        "1",
        "--python",
        str(BLENDER_EVAL_SCRIPT),
        "--",
        "scene_pan",
        str(out_dir),
        prefix,
        ",".join(str(a) for a in angles),
        str(samples),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("[concept2mesh-eval] "):
            return json.loads(line[len("[concept2mesh-eval] "):])
    raise RuntimeError(f"Could not parse [concept2mesh-eval] JSON from Blender output:\n{res.stdout}\n{res.stderr}")


def main() -> None:
    assert str(REPO_ROOT / "src") in str(Path(concept2mesh.__file__).resolve()), (
        f"Expected editable src/ import, got {concept2mesh.__file__}"
    )
    blender_exe = find_blender()

    if CASE_WORK_DIR.exists():
        shutil.rmtree(CASE_WORK_DIR)
    CASE_WORK_DIR.mkdir(parents=True, exist_ok=True)

    # Copy SVGs and inpainted textures from meadow/full (zero CV re-inference)
    shutil.copytree(SRC_WORK_DIR / "svgs", CASE_WORK_DIR / "svgs")
    shutil.copytree(SRC_WORK_DIR / "textures", CASE_WORK_DIR / "textures")
    shutil.copytree(SRC_WORK_DIR / "masks", CASE_WORK_DIR / "masks")

    before_data = json.loads(SRC_MANIFEST.read_text(encoding="utf-8"))
    before_manifest_path = CASE_WORK_DIR / "scene_manifest_before.json"
    before_manifest_path.write_text(json.dumps(before_data, indent=2), encoding="utf-8")

    # Apply a concrete manifest edit (style, engine target, depth offset, collider)
    after_data = json.loads(json.dumps(before_data))
    after_data["config"]["style"] = "diorama"
    after_data["config"]["engine"] = "godot"

    extrude_map = {
        "layer_00_foreground_silhouette": (0.22, 0.015),
        "layer_01_playable_terrain": (0.35, 0.020),
        "layer_02_midground": (0.25, 0.015),
        "layer_03_midground": (0.20, 0.012),
        "layer_04_background": (0.05, 0.000),
    }
    for layer in after_data["layers"]:
        ext, bev = extrude_map[layer["id"]]
        layer["extrude_depth"] = ext
        layer["bevel_width"] = bev
        if layer["id"] == "layer_01_playable_terrain":
            layer["z_offset"] = 2.20
        if layer["id"] == "layer_02_midground":
            layer["collider"] = True

    # Validate edited manifest through Pydantic schema
    SceneManifest.model_validate(after_data)
    after_manifest_path = CASE_WORK_DIR / "scene_manifest_after.json"
    after_manifest_path.write_text(json.dumps(after_data, indent=2), encoding="utf-8")

    # Build BEFORE once for fair side-by-side 32 spp render & GLB audit
    before_out = CASE_WORK_DIR / "build_before"
    before_out.mkdir(parents=True, exist_ok=True)
    run_blender_script(
        BLENDER_SCENE_SCRIPT,
        [str(before_manifest_path), str(before_out)],
        blender_path=blender_exe,
    )
    before_glb_audit = inspect_glb_binary(before_out / "scene.glb")

    # Time AFTER rebuild via Stage 4 only (1 warm-up + 5 timed repeats)
    after_out = CASE_WORK_DIR / "build_after"
    after_out.mkdir(parents=True, exist_ok=True)
    timings: list[float] = []
    glb_hashes: list[str] = []
    build_rss_list: list[float] = []
    after_summary: dict[str, Any] = {}

    for i in range(6):
        t0 = time.perf_counter()
        proc = run_blender_script(
            BLENDER_SCENE_SCRIPT,
            [str(after_manifest_path), str(after_out)],
            blender_path=blender_exe,
        )
        elapsed = time.perf_counter() - t0
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("[concept2mesh] "):
                after_summary = json.loads(line[len("[concept2mesh] "):])
                break
        if i >= 1:
            timings.append(elapsed)
            glb_hashes.append(_sha256_file(after_out / "scene.glb"))
            if "blender_peak_rss_mb" in after_summary:
                build_rss_list.append(float(after_summary["blender_peak_rss_mb"]))

    after_glb_audit = inspect_glb_binary(after_out / "scene.glb")

    # Render crisp 32 spp Cycles views for before (+10°) and after (0°, +10°)
    renders_tmp = CASE_WORK_DIR / "renders"
    _render_pan(blender_exe, before_out / "scene.blend", renders_tmp, "ir_before", [10], 32)
    _render_pan(blender_exe, after_out / "scene.blend", renders_tmp, "ir_after", [0, 10], 32)

    RAW_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_before_p10 = RAW_FIG_DIR / "case_study_ir_before_p10.png"
    fig_after_00 = RAW_FIG_DIR / "case_study_ir_after_00.png"
    fig_after_p10 = RAW_FIG_DIR / "case_study_ir_after_p10.png"
    shutil.copy2(renders_tmp / "ir_before_pan_p10.png", fig_before_p10)
    shutil.copy2(renders_tmp / "ir_after_pan_00.png", fig_after_00)
    shutil.copy2(renders_tmp / "ir_after_pan_p10.png", fig_after_p10)

    # Compare against meadow full warm & cold CLI baseline from benchmark_results.json
    br = json.loads((REPO_ROOT / "paper" / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
    meadow_timings = br["scenes"]["meadow"]["conditions"]["full"]["timings_s"]
    full_warm_s = float(meadow_timings["total_warm_median"])
    cold_depth_s = float(meadow_timings["depth_first_cold"])
    warm_depth_s = float(meadow_timings["depth_warm"]["median"])
    full_cold_est_s = round(full_warm_s - warm_depth_s + cold_depth_s, 3)

    rebuild_stats = _stats(timings)
    result = {
        "case_study": "deterministic_json_ir_iteration",
        "scene": "meadow",
        "cv_reinference_performed": False,
        "edits_applied": {
            "config.style": ["seamless", "diorama"],
            "config.engine": ["generic", "godot"],
            "layer_01_playable_terrain.z_offset": [2.9547, 2.20],
            "layer_02_midground.collider": [False, True],
            "extrude_and_bevel_m": {k: {"extrude_depth": v[0], "bevel_width": v[1]} for k, v in extrude_map.items()},
        },
        "rebuild_timings_s": rebuild_stats,
        "rebuild_peak_rss_mb": _stats(build_rss_list) if build_rss_list else {},
        "speedup_comparison": {
            "ir_only_rebuild_median_s": rebuild_stats["median"],
            "full_pipeline_warm_median_s": full_warm_s,
            "full_pipeline_cold_cli_est_s": full_cold_est_s,
            "speedup_vs_warm_full": round(full_warm_s / rebuild_stats["median"], 2),
            "speedup_vs_cold_cli": round(full_cold_est_s / rebuild_stats["median"], 2),
        },
        "rebuild_determinism": {
            "repeats": len(glb_hashes),
            "glb_all_identical": len(set(glb_hashes)) == 1,
            "glb_sha256": glb_hashes[0],
        },
        "before_mesh_summary": {
            "total_tris": br["scenes"]["meadow"]["conditions"]["full"]["total_tris"],
            "glb_audit": before_glb_audit,
        },
        "after_mesh_summary": {
            "total_tris": after_summary.get("total_tris"),
            "total_verts": after_summary.get("total_verts"),
            "glb_audit": after_glb_audit,
        },
        "renders": {
            "before_p10": fig_before_p10.relative_to(REPO_ROOT).as_posix(),
            "after_00": fig_after_00.relative_to(REPO_ROOT).as_posix(),
            "after_p10": fig_after_p10.relative_to(REPO_ROOT).as_posix(),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[IR Case Study] rebuild={rebuild_stats['median']:.2f}s [IQR {rebuild_stats['iqr']:.2f}s] "
        f"({result['speedup_comparison']['speedup_vs_warm_full']}x vs warm, "
        f"{result['speedup_comparison']['speedup_vs_cold_cli']}x vs cold CLI) | "
        f"5x identical={result['rebuild_determinism']['glb_all_identical']} | "
        f"tris: {result['before_mesh_summary']['total_tris']} -> {result['after_mesh_summary']['total_tris']} | "
        f"godot -col nodes: {after_glb_audit['godot_col_nodes']}"
    )


if __name__ == "__main__":
    main()
