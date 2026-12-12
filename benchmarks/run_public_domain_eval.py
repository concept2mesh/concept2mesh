"""Evaluate the concept2mesh scene pipeline on 3 public-domain oil paintings.

Strictly separated from the N=10 generated-scene aggregates in `benchmark_results.json`.
Runs production `concept2mesh scene` stages (Depth Anything V2 CPU, k-means 5 layers,
4px dilation, 7px Telea occlusion inpainting, eps=0.002 vectorization, headless Blender
seamless build) + Cycles pan renders (0°, ±10°, ±15°) + 256-grid dense depth baseline
on each painting.

Outputs:
  - `paper/data/public_domain_eval.json`
  - `paper/figures/raw/pd_{id}_source.png`
  - `paper/figures/raw/pd_{id}_full_pan_00.png`
  - `paper/figures/raw/pd_{id}_full_pan_p10.png`
  - `paper/figures/raw/pd_{id}_baseline_ldi_pan_p10.png`
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import concept2mesh
from concept2mesh.blender_utils import find_blender, run_blender_script
from concept2mesh.pipeline.depth import estimate_depth
from concept2mesh.pipeline.segment import segment_depth_planes
from concept2mesh.pipeline.vectorize import vectorize_layers

REPO_ROOT = Path(__file__).resolve().parents[1]
PD_MANIFEST = REPO_ROOT / "benchmarks" / "dataset" / "public_domain" / "manifest.json"
WORK_DIR = REPO_ROOT / "benchmarks" / "_work" / "public_domain_eval"
OUT_JSON = REPO_ROOT / "paper" / "data" / "public_domain_eval.json"
RAW_FIG_DIR = REPO_ROOT / "paper" / "figures" / "raw"

BLENDER_SCENE_SCRIPT = REPO_ROOT / "src" / "concept2mesh" / "pipeline" / "blender_scene.py"
BLENDER_EVAL_SCRIPT = REPO_ROOT / "benchmarks" / "blender_render_eval.py"
BLENDER_LDI_SCRIPT = REPO_ROOT / "benchmarks" / "blender_depth_mesh_baseline.py"

PAN_ANGLES = [0, -10, 10, -15, 15]


def _measure_gaps(png_path: Path) -> dict[str, float]:
    img = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim < 3 or img.shape[2] < 4:
        raise ValueError(f"Expected RGBA PNG: {png_path}")
    alpha = img[:, :, 3]
    h, w = alpha.shape
    total_px = float(h * w)
    uncovered = (alpha < 128).astype(np.uint8)
    total_unc = int(np.count_nonzero(uncovered))
    if total_unc == 0:
        return {"total_gap_pct": 0.0, "border_gap_pct": 0.0, "interior_gap_pct": 0.0}

    _, labels = cv2.connectedComponents(uncovered, connectivity=8)
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)

    border_mask = np.isin(labels, list(border_labels)) if border_labels else np.zeros_like(uncovered, dtype=bool)
    border_px = int(np.count_nonzero(border_mask))
    interior_px = total_unc - border_px
    return {
        "total_gap_pct": round(100.0 * total_unc / total_px, 3),
        "border_gap_pct": round(100.0 * border_px / total_px, 3),
        "interior_gap_pct": round(100.0 * interior_px / total_px, 3),
    }


def _sym_gaps(gaps_by_angle: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for mag in ("0", "10", "15"):
        if mag == "0":
            g = gaps_by_angle["0"]
            out["0"] = dict(g)
        else:
            gm = gaps_by_angle[f"-{mag}"]
            gp = gaps_by_angle[mag]
            out[mag] = {
                "total_gap_pct": round(0.5 * (gm["total_gap_pct"] + gp["total_gap_pct"]), 3),
                "border_gap_pct": round(0.5 * (gm["border_gap_pct"] + gp["border_gap_pct"]), 3),
                "interior_gap_pct": round(0.5 * (gm["interior_gap_pct"] + gp["interior_gap_pct"]), 3),
            }
    return out


def _angle_tag(deg: int) -> str:
    if deg == 0:
        return "00"
    return f"p{deg:02d}" if deg > 0 else f"m{abs(deg):02d}"


def main() -> None:
    assert str(REPO_ROOT / "src") in str(Path(concept2mesh.__file__).resolve()), (
        f"Expected editable src/ import, got {concept2mesh.__file__}"
    )
    blender_exe = find_blender()
    manifest = json.loads(PD_MANIFEST.read_text(encoding="utf-8"))
    paintings = manifest["paintings"]

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    RAW_FIG_DIR.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "study": "public_domain_human_paintings_validation",
        "excluded_from_n10_aggregates": True,
        "paintings": {},
    }

    for idx, p in enumerate(paintings):
        pid = p["id"]
        src_path = (REPO_ROOT / p["path"]).resolve()
        s_work = WORK_DIR / pid
        s_work.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Public-Domain Painting [{pid}] ({p['artist']}, {p['year']}, {p['size'][0]}x{p['size'][1]}) ===")

        # Stage 1: Depth Anything V2 CPU
        t0 = time.perf_counter()
        depth_res = estimate_depth(src_path, s_work, device="cpu")
        t_depth = round(time.perf_counter() - t0, 3)

        # Stage 2: Segment (5 layers, 4px non-foreground dilation)
        t0 = time.perf_counter()
        layers = segment_depth_planes(
            src_path,
            depth_res.depth_map,
            s_work,
            num_layers=5,
            method="kmeans",
            layer_dilation_px=4,
        )
        t_seg = round(time.perf_counter() - t0, 3)

        # Stage 3: Vectorize + per-layer 7px Telea occlusion inpainting (eps=0.002, seamless, frustum_scaling=True)
        t0 = time.perf_counter()
        _manifest, manifest_path = vectorize_layers(
            layers,
            (int(p["size"][0]), int(p["size"][1])),
            s_work,
            source_image=src_path,
            epsilon=0.002,
            style="seamless",
            engine="generic",
            project_texture=True,
            frustum_scaling=True,
            inpaint_occlusions=True,
        )
        t_vec_and_inpaint = round(time.perf_counter() - t0, 3)

        # Stage 4: Headless Blender build
        t0 = time.perf_counter()
        proc = run_blender_script(
            BLENDER_SCENE_SCRIPT,
            [str(manifest_path), str(s_work)],
            blender_path=blender_exe,
        )
        t_blend = round(time.perf_counter() - t0, 3)
        b_sum: dict[str, Any] = {}
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("[concept2mesh] "):
                b_sum = json.loads(line[len("[concept2mesh] "):])
                break

        # Render pan views (16 spp for crisp figures + exact gap metrics)
        pan_dir = s_work / "renders"
        pan_cmd = [
            str(blender_exe),
            "--background",
            "--factory-startup",
            str(s_work / "scene.blend"),
            "--python-exit-code",
            "1",
            "--python",
            str(BLENDER_EVAL_SCRIPT),
            "--",
            "scene_pan",
            str(pan_dir),
            f"pd_{pid}_full",
            ",".join(str(a) for a in PAN_ANGLES),
            "16",
        ]
        ev_res = subprocess.run(pan_cmd, capture_output=True, text=True, check=True)
        ev_json: dict[str, Any] = {}
        for line in reversed(ev_res.stdout.splitlines()):
            if line.startswith("[concept2mesh-eval] "):
                ev_json = json.loads(line[len("[concept2mesh-eval] "):])
                break

        gaps_ours: dict[str, dict[str, float]] = {}
        for a in PAN_ANGLES:
            png = pan_dir / f"pd_{pid}_full_pan_{_angle_tag(a)}.png"
            gaps_ours[str(a)] = _measure_gaps(png)
        sym_ours = _sym_gaps(gaps_ours)

        # Dense depth-mesh baseline (256-grid, 4.5% tear, same pivot_y)
        pivot_y = float(ev_json["pan_camera"]["pivot_y_m"])
        ldi_dir = s_work / "baseline_ldi"
        ldi_cmd = [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(BLENDER_LDI_SCRIPT),
            "--",
            str(src_path),
            str(depth_res.depth_npy_path),
            str(ldi_dir),
            str(ldi_dir),
            f"pd_{pid}_ldi",
            f"{pivot_y:.6f}",
            ",".join(str(a) for a in PAN_ANGLES),
            "256",
            "8",
        ]
        ldi_res = subprocess.run(ldi_cmd, capture_output=True, text=True, check=True)
        ldi_json: dict[str, Any] = {}
        for line in reversed(ldi_res.stdout.splitlines()):
            if line.startswith("[concept2mesh-baseline] "):
                ldi_json = json.loads(line[len("[concept2mesh-baseline] "):])
                break

        gaps_ldi: dict[str, dict[str, float]] = {}
        for a in PAN_ANGLES:
            png = ldi_dir / f"pd_{pid}_ldi_pan_{_angle_tag(a)}.png"
            gaps_ldi[str(a)] = _measure_gaps(png)
        sym_ldi = _sym_gaps(gaps_ldi)

        # Copy publication raw figures
        fig_src = RAW_FIG_DIR / f"pd_{pid}_source.png"
        fig_00 = RAW_FIG_DIR / f"pd_{pid}_full_pan_00.png"
        fig_p10 = RAW_FIG_DIR / f"pd_{pid}_full_pan_p10.png"
        fig_ldi_p10 = RAW_FIG_DIR / f"pd_{pid}_baseline_ldi_pan_p10.png"
        shutil.copy2(src_path, fig_src)
        shutil.copy2(pan_dir / f"pd_{pid}_full_pan_00.png", fig_00)
        shutil.copy2(pan_dir / f"pd_{pid}_full_pan_p10.png", fig_p10)
        shutil.copy2(ldi_dir / f"pd_{pid}_ldi_pan_p10.png", fig_ldi_p10)

        ours_tris = int(b_sum.get("total_tris", 0))
        ldi_tris = int(ldi_json.get("total_tris", 0))
        glb_kb = round((s_work / "scene.glb").stat().st_size / 1024.0, 1)

        results["paintings"][pid] = {
            "metadata": p,
            "ours": {
                "layers": len(layers),
                "total_tris": ours_tris,
                "total_verts": int(b_sum.get("total_verts", 0)),
                "glb_size_kb": glb_kb,
                "timings_s": {
                    "depth": t_depth,
                    "depth_includes_cold_model_load": idx == 0,
                    "segment": t_seg,
                    "vectorize_and_inpaint": t_vec_and_inpaint,
                    "blender_build": t_blend,
                    "total_post_depth": round(t_seg + t_vec_and_inpaint + t_blend, 3),
                },
                "blender_build_rss_mb": b_sum.get("blender_peak_rss_mb"),
                "pan_camera": ev_json.get("pan_camera"),
                "gaps_by_angle": gaps_ours,
                "gaps_symmetric": sym_ours,
            },
            "dense_depth_baseline": {
                "grid_dims": ldi_json.get("grid_dims"),
                "total_tris": ldi_tris,
                "tri_reduction_vs_256grid": round(ldi_tris / max(1, ours_tris), 2),
                "gaps_by_angle": gaps_ldi,
                "gaps_symmetric": sym_ldi,
            },
            "renders": {
                "source": fig_src.relative_to(REPO_ROOT).as_posix(),
                "full_00": fig_00.relative_to(REPO_ROOT).as_posix(),
                "full_p10": fig_p10.relative_to(REPO_ROOT).as_posix(),
                "ldi_p10": fig_ldi_p10.relative_to(REPO_ROOT).as_posix(),
            },
        }
        print(
            f"  [{pid}] AR={p['aspect_ratio']} | tris={ours_tris} vs LDI={ldi_tris} ({ldi_tris/max(1,ours_tris):.1f}x) | "
            f"int_crack(0/10/15)={sym_ours['0']['interior_gap_pct']:.2f}/{sym_ours['10']['interior_gap_pct']:.2f}/{sym_ours['15']['interior_gap_pct']:.2f}% "
            f"(LDI @15°: {sym_ldi['15']['interior_gap_pct']:.2f}%)"
        )

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
