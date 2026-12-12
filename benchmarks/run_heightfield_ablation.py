"""Ablation study for the 2.5D relief prop hybrid heightfield (h = 0.60*p + 0.40*R*sqrt(p)).

Evaluates 4 heightfield formulations across all 5 ground-truth 3D reference meshes
(boulder, suzanne, torus_arch, lantern_mesh, column) at azimuth angles 0°..90°:
  1. distance_only : h = p                          (pure sqrt distance transform, no depth)
  2. hybrid_60_40  : h = 0.60*p + 0.40*R*sqrt(p)    (production default)
  3. depth_tapered : h = R * sqrt(p)                (pure monocular depth, boundary-tapered)
  4. depth_raw     : h = R                          (pure untapered monocular depth)

Reuses the cached orthographic GT front renders, cropped albedo/alpha, and GT ray-cast
`.npz` files in `benchmarks/_work/gt_props/` for exact apples-to-apples parity with
`paper/data/benchmark_results.json`.

Outputs: `paper/data/heightfield_ablation.json` (does not modify `src/` or existing JSON keys).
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
from concept2mesh.pipeline.prop_mesh import _try_estimate_masked_depth

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "paper" / "data" / "benchmark_results.json"
GT_WORK_ROOT = REPO_ROOT / "benchmarks" / "_work" / "gt_props"
ABL_WORK_ROOT = REPO_ROOT / "benchmarks" / "_work" / "heightfield_ablation"
OUT_JSON = REPO_ROOT / "paper" / "data" / "heightfield_ablation.json"

BLENDER_PROP_SCRIPT = REPO_ROOT / "src" / "concept2mesh" / "pipeline" / "blender_prop.py"
BLENDER_EVAL_SCRIPT = REPO_ROOT / "benchmarks" / "blender_render_eval.py"

GT_MESHES = ["boulder", "suzanne", "torus_arch", "lantern_mesh", "column"]
ANGLES = [0, 10, 20, 25, 30, 45, 60, 90]
VARIANTS = [
    ("distance_only", "h = p (distance transform only)"),
    ("hybrid_60_40", "h = 0.60*p + 0.40*R*sqrt(p) (production default)"),
    ("depth_tapered", "h = R*sqrt(p) (depth only, boundary-tapered)"),
    ("depth_raw", "h = R (depth only, untapered)"),
]


def _make_heightmap(
    profile: np.ndarray,
    depth_relief: np.ndarray,
    bin_mask: np.ndarray,
    variant: str,
) -> np.ndarray:
    if variant == "distance_only":
        height = profile.copy()
    elif variant == "hybrid_60_40":
        height = 0.60 * profile + 0.40 * (depth_relief * np.sqrt(profile))
    elif variant == "depth_tapered":
        height = depth_relief * np.sqrt(profile)
    elif variant == "depth_raw":
        height = depth_relief.copy()
    else:
        raise ValueError(f"Unknown variant: {variant}")

    h, w = height.shape
    sigma = max(1.0, min(h, w) * 0.008)
    height = cv2.GaussianBlur(height.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    height *= bin_mask.astype(np.float32)
    peak = float(height.max())
    if peak > 1e-6:
        height = np.clip(height / peak, 0.0, 1.0).astype(np.float32)
    return height


def _compare_raycasts(gt_npz: Path, rec_npz: Path) -> dict[str, float]:
    gt = np.load(str(gt_npz))
    rc = np.load(str(rec_npz))
    gt_m = gt["mask"].astype(bool)
    rc_m = rc["mask"].astype(bool)
    inter = int(np.count_nonzero(gt_m & rc_m))
    union = int(np.count_nonzero(gt_m | rc_m))
    iou = float(inter) / float(union) if union > 0 else 1.0

    both = gt_m & rc_m
    if np.any(both):
        diff = gt["depth"][both].astype(np.float64) - rc["depth"][both].astype(np.float64)
        rmse = float(np.sqrt(np.mean(diff * diff)))
    else:
        rmse = 0.0
    return {"silhouette_iou": round(iou, 4), "depth_rmse_m": round(rmse, 4)}


def main() -> None:
    t_start = time.perf_counter()
    assert str(REPO_ROOT / "src") in str(Path(concept2mesh.__file__).resolve()), (
        f"Expected editable src/ import, got {concept2mesh.__file__}"
    )
    blender_exe = find_blender()
    br = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    if ABL_WORK_ROOT.exists():
        shutil.rmtree(ABL_WORK_ROOT)
    ABL_WORK_ROOT.mkdir(parents=True, exist_ok=True)

    per_mesh: dict[str, Any] = {}

    for mesh_id in GT_MESHES:
        gt_dir = GT_WORK_ROOT / mesh_id
        recon_ref = gt_dir / "recon"
        albedo_bgr = cv2.imread(str(recon_ref / "albedo.png"), cv2.IMREAD_COLOR)
        alpha = cv2.imread(str(recon_ref / "alpha.png"), cv2.IMREAD_GRAYSCALE)
        if albedo_bgr is None or alpha is None:
            raise FileNotFoundError(f"Missing cached albedo/alpha in {recon_ref}")
        albedo_rgb = cv2.cvtColor(albedo_bgr, cv2.COLOR_BGR2RGB)

        gt_dims = br["gt_prop_envelope"][mesh_id]["gt_dimensions_m"]
        true_depth_m = float(gt_dims[1])
        true_height_m = float(gt_dims[2])

        bin_mask = (alpha >= 128).astype(np.uint8)
        dist = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5).astype(np.float32)
        profile = np.sqrt(np.clip(dist / max(1e-6, float(dist.max())), 0.0, 1.0)).astype(np.float32)
        depth_relief = _try_estimate_masked_depth(albedo_rgb, bin_mask, device="cpu")
        if depth_relief is None:
            raise RuntimeError(f"Depth Anything V2 failed on {mesh_id}")

        mesh_variants: dict[str, Any] = {}
        print(f"\n=== Heightfield Ablation [{mesh_id}] (true_depth={true_depth_m:.3f}m) ===")

        for v_key, _v_desc in VARIANTS:
            v_dir = ABL_WORK_ROOT / mesh_id / v_key
            v_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(recon_ref / "albedo.png", v_dir / "albedo.png")
            shutil.copy2(recon_ref / "alpha.png", v_dir / "alpha.png")

            hm = _make_heightmap(profile, depth_relief, bin_mask, v_key)
            hm_u16 = np.clip(np.round(hm * 65535.0), 0, 65535).astype(np.uint16)
            cv2.imwrite(str(v_dir / "heightmap.png"), hm_u16)

            # Build prop mesh using exact production blender_prop.py 9-arg CLI
            run_blender_script(
                BLENDER_PROP_SCRIPT,
                [
                    str(v_dir / "albedo.png"),
                    str(v_dir / "alpha.png"),
                    str(v_dir / "heightmap.png"),
                    str(v_dir),
                    f"{true_height_m:.6f}",
                    f"{true_depth_m:.6f}",
                    "2500",
                    "generic",
                    f"{mesh_id}_{v_key}",
                ],
                blender_path=blender_exe,
            )

            # Raycast reconstructed prop from exact standardized 50mm orbit rig
            rc_cmd = [
                str(blender_exe),
                "--background",
                "--factory-startup",
                str(v_dir / "prop.blend"),
                "--python-exit-code",
                "1",
                "--python",
                str(BLENDER_EVAL_SCRIPT),
                "--",
                "prop_raycast_eval",
                str(v_dir),
                f"abl_{mesh_id}_{v_key}",
                ",".join(str(a) for a in ANGLES),
                "1",
            ]
            subprocess.run(rc_cmd, capture_output=True, text=True, check=True)

            per_angle: dict[str, dict[str, float]] = {}
            for a in ANGLES:
                gt_npz = gt_dir / f"gt_{mesh_id}_ray_{a:02d}.npz"
                rc_npz = v_dir / f"abl_{mesh_id}_{v_key}_ray_{a:02d}.npz"
                per_angle[str(a)] = _compare_raycasts(gt_npz, rc_npz)

            # Verify hybrid_60_40 parity with benchmark_results.json
            if v_key == "hybrid_60_40":
                ref_pa = br["gt_prop_envelope"][mesh_id]["per_angle"]
                max_iou_diff = max(abs(per_angle[str(a)]["silhouette_iou"] - ref_pa[str(a)]["silhouette_iou"]) for a in ANGLES)
                max_rmse_diff = max(abs(per_angle[str(a)]["depth_rmse_m"] - ref_pa[str(a)]["depth_rmse_m"]) for a in ANGLES)
                assert max_iou_diff <= 0.002 and max_rmse_diff <= 0.002, (
                    f"Parity drift on {mesh_id} hybrid_60_40: iou_diff={max_iou_diff}, rmse_diff={max_rmse_diff}"
                )

            mean_iou_all = round(float(np.mean([per_angle[str(a)]["silhouette_iou"] for a in ANGLES])), 4)
            mean_rmse_all = round(float(np.mean([per_angle[str(a)]["depth_rmse_m"] for a in ANGLES])), 4)
            mean_rmse_pct = round(100.0 * mean_rmse_all / max(1e-6, true_depth_m), 2)
            mean_iou_25 = round(float(np.mean([per_angle[str(a)]["silhouette_iou"] for a in (0, 10, 20, 25)])), 4)
            mean_rmse_25 = round(float(np.mean([per_angle[str(a)]["depth_rmse_m"] for a in (0, 10, 20, 25)])), 4)

            mesh_variants[v_key] = {
                "per_angle": per_angle,
                "mean_0_to_25": {"silhouette_iou": mean_iou_25, "depth_rmse_m": mean_rmse_25},
                "mean_0_to_90": {
                    "silhouette_iou": mean_iou_all,
                    "depth_rmse_m": mean_rmse_all,
                    "depth_rmse_pct_of_true_depth": mean_rmse_pct,
                },
            }
            print(
                f"  {v_key:14s} | 0..25° IoU={mean_iou_25:.4f} RMSE={mean_rmse_25:.4f}m | "
                f"0..90° IoU={mean_iou_all:.4f} RMSE={mean_rmse_all:.4f}m ({mean_rmse_pct:5.2f}%)"
            )

        per_mesh[mesh_id] = {
            "gt_dimensions_m": gt_dims,
            "true_depth_m": true_depth_m,
            "variants": mesh_variants,
        }

    # Aggregate across all 5 GT meshes per variant
    aggregates: dict[str, Any] = {}
    print("\n=== Aggregate Across N=5 Ground-Truth Reference Meshes ===")
    for v_key, v_desc in VARIANTS:
        iou_25_list = [per_mesh[m]["variants"][v_key]["mean_0_to_25"]["silhouette_iou"] for m in GT_MESHES]
        rmse_25_list = [per_mesh[m]["variants"][v_key]["mean_0_to_25"]["depth_rmse_m"] for m in GT_MESHES]
        iou_all_list = [per_mesh[m]["variants"][v_key]["mean_0_to_90"]["silhouette_iou"] for m in GT_MESHES]
        rmse_all_list = [per_mesh[m]["variants"][v_key]["mean_0_to_90"]["depth_rmse_m"] for m in GT_MESHES]
        rmse_pct_list = [per_mesh[m]["variants"][v_key]["mean_0_to_90"]["depth_rmse_pct_of_true_depth"] for m in GT_MESHES]
        aggregates[v_key] = {
            "description": v_desc,
            "mean_over_5_meshes_0_to_25": {
                "silhouette_iou": round(float(np.mean(iou_25_list)), 4),
                "depth_rmse_m": round(float(np.mean(rmse_25_list)), 4),
            },
            "mean_over_5_meshes_0_to_90": {
                "silhouette_iou": round(float(np.mean(iou_all_list)), 4),
                "depth_rmse_m": round(float(np.mean(rmse_all_list)), 4),
                "depth_rmse_pct_of_true_depth": round(float(np.mean(rmse_pct_list)), 2),
            },
            "median_over_5_meshes_0_to_90": {
                "silhouette_iou": round(float(np.median(iou_all_list)), 4),
                "depth_rmse_m": round(float(np.median(rmse_all_list)), 4),
                "depth_rmse_pct_of_true_depth": round(float(np.median(rmse_pct_list)), 2),
            },
        }
        a = aggregates[v_key]
        print(
            f"  {v_key:14s} | mean(0..25°): IoU={a['mean_over_5_meshes_0_to_25']['silhouette_iou']:.4f} "
            f"RMSE={a['mean_over_5_meshes_0_to_25']['depth_rmse_m']:.4f}m | "
            f"mean(0..90°): IoU={a['mean_over_5_meshes_0_to_90']['silhouette_iou']:.4f} "
            f"RMSE={a['mean_over_5_meshes_0_to_90']['depth_rmse_m']:.4f}m "
            f"({a['mean_over_5_meshes_0_to_90']['depth_rmse_pct_of_true_depth']:.2f}%)"
        )

    out_obj = {
        "study": "prop_hybrid_heightfield_ablation",
        "n_gt_meshes": len(GT_MESHES),
        "gt_meshes": GT_MESHES,
        "angles_deg": ANGLES,
        "runtime_total_s": round(time.perf_counter() - t_start, 2),
        "aggregates": aggregates,
        "per_mesh": per_mesh,
    }
    OUT_JSON.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
