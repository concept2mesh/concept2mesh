"""Multi-placement 7px & 4px ground-truth occlusion inpainting CI study.

Runs N=30 seeded random occluder placements per scene across all 10 scenes in
`paper/data/dataset_manifest.json` (300 trials per dilation setting) at both:
  - dilation_px = 7 (15x15 MORPH_ELLIPSE, exact match to pipeline `inpaint.py`)
  - dilation_px = 4 (9x9 MORPH_ELLIPSE, matching v3.0 single-placement harness)

Outputs: `paper/data/inpaint_ci_study.json` (additive; does not modify `benchmark_results.json`).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "paper" / "data" / "dataset_manifest.json"
OUT_JSON = REPO_ROOT / "paper" / "data" / "inpaint_ci_study.json"

N_PLACEMENTS = 30
BASE_SEED = 20240
INPAINT_RADIUS = 7.0
DILATIONS_PX = [7, 4]


def _ssim_bbox(img_a_bgr: np.ndarray, img_b_bgr: np.ndarray, mask: np.ndarray) -> float:
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return 1.0
    y0, y1 = max(0, int(ys.min()) - 4), min(img_a_bgr.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(img_a_bgr.shape[1], int(xs.max()) + 5)
    a = cv2.cvtColor(img_a_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(img_b_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float64)
    k = (11, 11)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(a, k, 1.5)
    mu2 = cv2.GaussianBlur(b, k, 1.5)
    s1 = cv2.GaussianBlur(a * a, k, 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(b * b, k, 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(a * b, k, 1.5) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / (
        (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
    )
    sub_mask = mask[y0:y1, x0:x1] > 0
    return float(np.mean(ssim_map[sub_mask]))


def _score_fill(gt_bgr: np.ndarray, fill_bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    m = mask > 0
    gt_lab = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    fi_lab = cv2.cvtColor(fill_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    # OpenCV 8-bit Lab -> standard CIE L*a*b* scaling
    scale = np.array([100.0 / 255.0, 1.0, 1.0], dtype=np.float64)
    diff = (gt_lab[m] - fi_lab[m]) * scale
    delta_e = float(np.mean(np.linalg.norm(diff, axis=1)))

    mse = float(np.mean((gt_bgr[m].astype(np.float64) - fill_bgr[m].astype(np.float64)) ** 2))
    psnr = 99.0 if mse <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))
    ssim = _ssim_bbox(gt_bgr, fill_bgr, mask)
    return {"delta_e76": delta_e, "psnr_db": psnr, "ssim": ssim}


def _make_random_occluder(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Create a realistic composite foreground silhouette occluder (branch + rock)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    cx = int(rng.integers(int(0.15 * w), int(0.85 * w)))
    cy = int(rng.integers(int(0.15 * h), int(0.85 * h)))

    # 1. Elongated angled branch / pillar
    ax_major = int(rng.integers(int(0.06 * w), int(0.14 * w)))
    ax_minor = int(rng.integers(int(0.015 * h), int(0.035 * h)))
    angle = float(rng.uniform(0.0, 180.0))
    cv2.ellipse(mask, (cx, cy), (ax_major, ax_minor), angle, 0, 360, 255, -1)

    # 2. Secondary irregular rock / foliage blob near one end
    off_x = int(rng.integers(-int(0.08 * w), int(0.08 * w)))
    off_y = int(rng.integers(-int(0.08 * h), int(0.08 * h)))
    r2_x = int(rng.integers(int(0.025 * w), int(0.06 * w)))
    r2_y = int(rng.integers(int(0.03 * h), int(0.07 * h)))
    cx2 = int(np.clip(cx + off_x, int(0.10 * w), int(0.90 * w)))
    cy2 = int(np.clip(cy + off_y, int(0.10 * h), int(0.90 * h)))
    cv2.ellipse(mask, (cx2, cy2), (r2_x, r2_y), float(rng.uniform(0.0, 180.0)), 0, 360, 255, -1)
    return mask


def _stats(vals: list[float], t_crit: float) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    ci_half = t_crit * se
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "ci95_low": round(mean - ci_half, 4),
        "ci95_high": round(mean + ci_half, 4),
        "ci95_halfwidth": round(ci_half, 4),
        "median": round(float(med), 4),
        "iqr": round(float(q75 - q25), 4),
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    scenes = manifest["scenes"]

    out: dict[str, Any] = {
        "study": "ground_truth_inpainting_ci",
        "n_scenes": len(scenes),
        "n_placements_per_scene": N_PLACEMENTS,
        "total_trials_per_dilation": len(scenes) * N_PLACEMENTS,
        "base_seed": BASE_SEED,
        "inpaint_radius_px": INPAINT_RADIUS,
        "dilations_px": DILATIONS_PX,
        "t_crit_scene_n30": 2.0452,
        "z_crit_pooled_n300": 1.96,
        "by_dilation": {},
    }

    for dil_px in DILATIONS_PX:
        k = 2 * dil_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        per_scene: dict[str, Any] = {}

        pooled: dict[str, dict[str, list[float]]] = {
            m: {"delta_e76": [], "psnr_db": [], "ssim": [], "runtime_s": []}
            for m in ("no_inpaint", "navier_stokes", "telea")
        }
        pooled_paired_de: list[float] = []
        pooled_paired_psnr: list[float] = []
        pooled_paired_ssim: list[float] = []
        pooled_occ_pct: list[float] = []

        for s_idx, s_entry in enumerate(scenes):
            sid = s_entry["id"]
            img_path = REPO_ROOT / s_entry["path"]
            gt_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if gt_bgr is None:
                raise FileNotFoundError(f"Could not read {img_path}")
            h, w = gt_bgr.shape[:2]

            s_metrics: dict[str, dict[str, list[float]]] = {
                m: {"delta_e76": [], "psnr_db": [], "ssim": [], "runtime_s": []}
                for m in ("no_inpaint", "navier_stokes", "telea")
            }
            s_paired_de: list[float] = []
            s_paired_psnr: list[float] = []
            s_paired_ssim: list[float] = []
            s_occ_pct: list[float] = []

            for t in range(N_PLACEMENTS):
                rng = np.random.default_rng(BASE_SEED + s_idx * 1000 + t)
                occ_mask = _make_random_occluder(h, w, rng)
                occ_pct = 100.0 * float(np.count_nonzero(occ_mask)) / float(h * w)
                s_occ_pct.append(occ_pct)
                pooled_occ_pct.append(occ_pct)

                # Dark synthetic foreground occluder color (matching foreground silhouettes)
                corrupted = gt_bgr.copy()
                corrupted[occ_mask > 0] = (18, 22, 26)
                dil_mask = cv2.dilate(occ_mask, kernel, iterations=1)

                # 1. No inpaint
                sc_no = _score_fill(gt_bgr, corrupted, occ_mask)
                for k_m, v_m in sc_no.items():
                    s_metrics["no_inpaint"][k_m].append(v_m)
                    pooled["no_inpaint"][k_m].append(v_m)
                s_metrics["no_inpaint"]["runtime_s"].append(0.0)
                pooled["no_inpaint"]["runtime_s"].append(0.0)

                # 2. Navier-Stokes
                t0 = time.perf_counter()
                ns_bgr = cv2.inpaint(corrupted, dil_mask, INPAINT_RADIUS, cv2.INPAINT_NS)
                t_ns = time.perf_counter() - t0
                sc_ns = _score_fill(gt_bgr, ns_bgr, occ_mask)
                for k_m, v_m in sc_ns.items():
                    s_metrics["navier_stokes"][k_m].append(v_m)
                    pooled["navier_stokes"][k_m].append(v_m)
                s_metrics["navier_stokes"]["runtime_s"].append(t_ns)
                pooled["navier_stokes"]["runtime_s"].append(t_ns)

                # 3. Telea (Ours)
                t0 = time.perf_counter()
                te_bgr = cv2.inpaint(corrupted, dil_mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
                t_te = time.perf_counter() - t0
                sc_te = _score_fill(gt_bgr, te_bgr, occ_mask)
                for k_m, v_m in sc_te.items():
                    s_metrics["telea"][k_m].append(v_m)
                    pooled["telea"][k_m].append(v_m)
                s_metrics["telea"]["runtime_s"].append(t_te)
                pooled["telea"]["runtime_s"].append(t_te)

                # Paired differences (Telea - NS: negative ΔE76 = Telea better; positive PSNR/SSIM = Telea better)
                d_de = sc_te["delta_e76"] - sc_ns["delta_e76"]
                d_psnr = sc_te["psnr_db"] - sc_ns["psnr_db"]
                d_ssim = sc_te["ssim"] - sc_ns["ssim"]
                s_paired_de.append(d_de)
                s_paired_psnr.append(d_psnr)
                s_paired_ssim.append(d_ssim)
                pooled_paired_de.append(d_de)
                pooled_paired_psnr.append(d_psnr)
                pooled_paired_ssim.append(d_ssim)

            per_scene[sid] = {
                "occluded_pct_mean": round(float(np.mean(s_occ_pct)), 3),
                "methods": {
                    m: {k_m: _stats(s_metrics[m][k_m], 2.0452) for k_m in s_metrics[m]}
                    for m in ("no_inpaint", "navier_stokes", "telea")
                },
                "paired_telea_minus_ns": {
                    "delta_e76": _stats(s_paired_de, 2.0452),
                    "psnr_db": _stats(s_paired_psnr, 2.0452),
                    "ssim": _stats(s_paired_ssim, 2.0452),
                    "telea_wins_delta_e76_pct": round(100.0 * sum(1 for x in s_paired_de if x < 0) / N_PLACEMENTS, 1),
                },
            }

        # Scene-level paired summary (N=10 scenes, t_crit(df=9)=2.2622) to account for clustering within scenes
        scene_means_de = [per_scene[s["id"]]["paired_telea_minus_ns"]["delta_e76"]["mean"] for s in scenes]
        scene_means_psnr = [per_scene[s["id"]]["paired_telea_minus_ns"]["psnr_db"]["mean"] for s in scenes]
        scene_means_ssim = [per_scene[s["id"]]["paired_telea_minus_ns"]["ssim"]["mean"] for s in scenes]

        out["by_dilation"][f"{dil_px}px"] = {
            "dilation_px": dil_px,
            "kernel_size": [k, k],
            "matches_pipeline_inpaint_py": dil_px == 7,
            "occluded_pct_mean": round(float(np.mean(pooled_occ_pct)), 3),
            "pooled_300_trials": {
                "methods": {
                    m: {k_m: _stats(pooled[m][k_m], 1.96) for k_m in pooled[m]}
                    for m in ("no_inpaint", "navier_stokes", "telea")
                },
                "paired_telea_minus_ns": {
                    "delta_e76": _stats(pooled_paired_de, 1.96),
                    "psnr_db": _stats(pooled_paired_psnr, 1.96),
                    "ssim": _stats(pooled_paired_ssim, 1.96),
                    "telea_wins_delta_e76_pct": round(
                        100.0 * sum(1 for x in pooled_paired_de if x < 0) / len(pooled_paired_de), 1
                    ),
                },
            },
            "scene_clustered_n10": {
                "t_crit_df9": 2.2622,
                "paired_telea_minus_ns": {
                    "delta_e76": _stats(scene_means_de, 2.2622),
                    "psnr_db": _stats(scene_means_psnr, 2.2622),
                    "ssim": _stats(scene_means_ssim, 2.2622),
                },
            },
            "per_scene": per_scene,
        }
        p300 = out["by_dilation"][f"{dil_px}px"]["pooled_300_trials"]
        print(
            f"[dilation={dil_px}px, k={k}x{k}] "
            f"Telea ΔE={p300['methods']['telea']['delta_e76']['mean']:.2f} "
            f"CI=[{p300['methods']['telea']['delta_e76']['ci95_low']:.2f}, {p300['methods']['telea']['delta_e76']['ci95_high']:.2f}] | "
            f"NS ΔE={p300['methods']['navier_stokes']['delta_e76']['mean']:.2f} | "
            f"Paired(T-NS) ΔE={p300['paired_telea_minus_ns']['delta_e76']['mean']:+.3f} "
            f"CI=[{p300['paired_telea_minus_ns']['delta_e76']['ci95_low']:+.3f}, {p300['paired_telea_minus_ns']['delta_e76']['ci95_high']:+.3f}] "
            f"(Telea wins {p300['paired_telea_minus_ns']['telea_wins_delta_e76_pct']:.1f}%)"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
