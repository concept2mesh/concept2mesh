"""Run the 3x3 dense depth-mesh baseline sweep across all 10 benchmark scenes.

Sweeps:
  - grid widths: 128, 256, 512 (aspect-preserving height)
  - discontinuity tear thresholds: 2.5%, 4.5%, 9.0% of depth span
  - camera orbit angles: 0°, -15°, +15° (same pivot_y per scene as benchmark_results.json)

Outputs:
  - `paper/data/baseline_sweep.json` (standalone full record)
  - Also injects the additive `"baseline_sweep"` key into `paper/data/benchmark_results.json`
    without modifying any existing key or value.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from concept2mesh.blender_utils import find_blender

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "paper" / "data" / "benchmark_results.json"
OUT_JSON = REPO_ROOT / "paper" / "data" / "baseline_sweep.json"
WORKER_SCRIPT = REPO_ROOT / "benchmarks" / "blender_baseline_sweep_worker.py"
WORK_DIR = REPO_ROOT / "benchmarks" / "_work" / "baseline_sweep"

GRID_WIDTHS = [128, 256, 512]
TEAR_FRACS = [0.025, 0.045, 0.090]
ANGLES = [0, -15, 15]
SAMPLES = 4


def _measure_gaps(png_path: Path) -> dict[str, float]:
    """Exact same total / border / interior gap decomposition as run_benchmarks.py."""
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

    num_labels, labels = cv2.connectedComponents(uncovered, connectivity=8)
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


def _agg(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "median": round(float(med), 3),
        "iqr": round(float(q75 - q25), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
        "n": int(arr.size),
    }


def main() -> None:
    t_start = time.perf_counter()
    blender_exe = find_blender()
    br = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    scene_ids = list(br["scenes"].keys())

    # Organize by combo key: e.g. "w128_t2.5", "w256_t4.5", "w512_t9.0"
    per_combo: dict[str, dict[str, Any]] = {}
    for gw in GRID_WIDTHS:
        for tf in TEAR_FRACS:
            key = f"w{gw}_t{tf*100:.1f}"
            per_combo[key] = {
                "grid_w": gw,
                "tear_threshold_pct": round(tf * 100.0, 2),
                "per_scene": {},
            }

    for sid in scene_ids:
        depth_npy = REPO_ROOT / "benchmarks" / "_work" / "scenes" / sid / "shared_depth" / "depth_map.npy"
        if not depth_npy.exists():
            raise FileNotFoundError(f"Cached depth_map.npy missing for {sid}: {depth_npy}")
        pivot_y = float(br["scenes"][sid]["conditions"]["full"]["pan_camera"]["pivot_y_m"])
        ours_tris = int(br["scenes"][sid]["conditions"]["full"]["total_tris"])
        ours_int15 = float(br["scenes"][sid]["conditions"]["full"]["gaps_symmetric"]["interior_pct"]["15"])

        scene_work = WORK_DIR / sid
        cmd = [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(WORKER_SCRIPT),
            "--",
            str(depth_npy),
            str(scene_work),
            f"{pivot_y:.6f}",
            ",".join(str(g) for g in GRID_WIDTHS),
            ",".join(f"{t:.4f}" for t in TEAR_FRACS),
            ",".join(str(a) for a in ANGLES),
            str(SAMPLES),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        payload = None
        for line in reversed(res.stdout.splitlines()):
            if line.startswith("[concept2mesh-sweep] "):
                payload = json.loads(line[len("[concept2mesh-sweep] "):])
                break
        if payload is None:
            raise RuntimeError(f"No [concept2mesh-sweep] payload for {sid}:\n{res.stdout}\n{res.stderr}")

        for item in payload:
            gw = int(item["grid_w"])
            tpct = float(item["tear_threshold_pct"])
            key = f"w{gw}_t{tpct:.1f}"

            g0 = _measure_gaps(Path(item["renders"]["0"]))
            gm15 = _measure_gaps(Path(item["renders"]["-15"]))
            gp15 = _measure_gaps(Path(item["renders"]["15"]))

            # Clean up temporary PNGs immediately to save disk space
            for p_str in item["renders"].values():
                Path(p_str).unlink(missing_ok=True)

            tot15 = round(0.5 * (gm15["total_gap_pct"] + gp15["total_gap_pct"]), 3)
            brd15 = round(0.5 * (gm15["border_gap_pct"] + gp15["border_gap_pct"]), 3)
            int15 = round(0.5 * (gm15["interior_gap_pct"] + gp15["interior_gap_pct"]), 3)

            # Sanity check: w256_t4.5 must match benchmark_results.json triangle count identically
            if gw == 256 and abs(tpct - 4.5) < 0.05:
                ref_tris = int(br["scenes"][sid]["dense_depth_baseline"]["total_tris"])
                assert int(item["total_tris"]) == ref_tris, (
                    f"Parity mismatch on {sid} w256_t4.5: got {item['total_tris']} vs ref {ref_tris}"
                )

            per_combo[key]["per_scene"][sid] = {
                "grid_dims": [gw, int(item["grid_h"])],
                "total_tris": int(item["total_tris"]),
                "torn_discontinuity_tris": int(item["torn_discontinuity_tris"]),
                "tri_ratio_vs_ours": round(float(item["total_tris"]) / max(1, ours_tris), 2),
                "build_time_s": float(item["build_time_s"]),
                "gap_0": g0,
                "gap_15_avg": {
                    "total_gap_pct": tot15,
                    "border_gap_pct": brd15,
                    "interior_gap_pct": int15,
                },
                "ours_fewer_int_cracks_at_15": ours_int15 < int15,
            }
        print(f"  [Sweep done] {sid} (9 combos verified)")

    # Compute aggregates across all 10 scenes per combo
    print("\n=== 3x3 Dense Depth-Mesh Baseline Sweep (Medians across N=10 scenes) ===")
    for key, cdata in per_combo.items():
        ps = cdata["per_scene"]
        tris_list = [ps[s]["total_tris"] for s in scene_ids]
        ratio_list = [ps[s]["tri_ratio_vs_ours"] for s in scene_ids]
        tot0_list = [ps[s]["gap_0"]["total_gap_pct"] for s in scene_ids]
        brd0_list = [ps[s]["gap_0"]["border_gap_pct"] for s in scene_ids]
        int0_list = [ps[s]["gap_0"]["interior_gap_pct"] for s in scene_ids]
        tot15_list = [ps[s]["gap_15_avg"]["total_gap_pct"] for s in scene_ids]
        brd15_list = [ps[s]["gap_15_avg"]["border_gap_pct"] for s in scene_ids]
        int15_list = [ps[s]["gap_15_avg"]["interior_gap_pct"] for s in scene_ids]
        ours_wins = sum(1 for s in scene_ids if ps[s]["ours_fewer_int_cracks_at_15"])

        cdata["aggregate"] = {
            "total_tris": _agg(tris_list),
            "tri_ratio_vs_ours": _agg(ratio_list),
            "total_gap_0": _agg(tot0_list),
            "border_gap_0": _agg(brd0_list),
            "interior_gap_0": _agg(int0_list),
            "total_gap_15": _agg(tot15_list),
            "border_gap_15": _agg(brd15_list),
            "interior_gap_15": _agg(int15_list),
            "ours_wins_interior_15_count": ours_wins,
        }
        agg = cdata["aggregate"]
        print(
            f"  {key:10s} | tris={agg['total_tris']['median']:8.0f} ({agg['tri_ratio_vs_ours']['median']:5.1f}x) | "
            f"0° tot/int={agg['total_gap_0']['median']:5.2f}/{agg['interior_gap_0']['median']:5.2f}% | "
            f"±15° tot/brd/int={agg['total_gap_15']['median']:5.2f}/{agg['border_gap_15']['median']:5.2f}/{agg['interior_gap_15']['median']:5.2f}% | "
            f"ours<dense: {ours_wins}/10"
        )

    sweep_obj = {
        "grid_widths": GRID_WIDTHS,
        "tear_thresholds_pct": [round(t * 100.0, 2) for t in TEAR_FRACS],
        "angles_deg": ANGLES,
        "samples": SAMPLES,
        "n_scenes": len(scene_ids),
        "runtime_total_s": round(time.perf_counter() - t_start, 2),
        "combinations": per_combo,
    }

    OUT_JSON.write_text(json.dumps(sweep_obj, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")

    # Atomically inject additive `baseline_sweep` key into benchmark_results.json (zero changes to existing keys)
    br["baseline_sweep"] = sweep_obj
    tmp_path = RESULTS_JSON.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(br, indent=2), encoding="utf-8")
    tmp_path.replace(RESULTS_JSON)
    print(f"Added additive `baseline_sweep` key to {RESULTS_JSON} (all existing keys unchanged)")


if __name__ == "__main__":
    main()
