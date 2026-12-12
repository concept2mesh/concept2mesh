"""Reproducible CPU-Only JCGT Evaluation Suite v3.0 for ``concept2mesh``.

Generalizable benchmark suite across:
- **N = 10 diverse 16:9 concept-art scenes** (4-condition parallax ablation:
  ``raw``, ``frustum_nodilate``, ``frustum_only``, ``full`` + **Dense Depth-Displaced
  LDI Mesh Baseline** comparison + non-circular Ground-Truth Occlusion Inpainting
  vs. Navier-Stokes + aggregate Median [IQR] statistics).
- **Parameter Sweeps** across 4 representative scenes (``meadow``, ``storm``,
  ``cave_arch``, ``cyber_alley``):
  - ``--epsilon`` ∈ {0.001, 0.002, 0.005, 0.01} (triangle count vs. 2D silhouette IoU)
  - ``--layers`` ∈ {3, 5, 7}
  - ``--ground-layers`` OFF vs. ON
- **True End-to-End Determinism (5× repeats)** starting from raw PNG through Stage 1
  Depth Anything V2 CPU inference → Stage 2 → Stage 3 → Stage 4 (verifying SHA-256
  identity of ``depth_map.npy``, ``scene_manifest.json``, masks, and ``scene.glb``)
  plus 10-seed k-means sensitivity analysis.
- **N = 6 isolated 2D props** (``tree`` boundary case, ``crystal``, ``lantern``,
  ``shield``, ``potion``, ``chest``) with 5× warm sculpting repeats (median [IQR]),
  strict watertightness audit (0/0), and strict Godot ``<= 128`` tri collider cap.
- **N = 5 ground-truth 3D reference meshes** (``boulder``, ``suzanne``, ``torus_arch``,
  ``lantern_mesh``, ``column``) measuring Silhouette IoU & metric Depth RMSE from
  ``0°`` to ``90°``.

Usage::

    python benchmarks/run_benchmarks.py
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

import concept2mesh
import concept2mesh.pipeline.segment as segment_mod
from concept2mesh import __version__
from concept2mesh.blender_utils import find_blender, run_blender_script
from concept2mesh.cli import BLENDER_PROP_SCRIPT, BLENDER_SCENE_SCRIPT
from concept2mesh.pipeline.depth import DEFAULT_DEPTH_MODEL, estimate_depth
from concept2mesh.pipeline.inpaint import generate_inpainted_layer_textures
from concept2mesh.pipeline.prop_mesh import prepare_prop_assets
from concept2mesh.pipeline.segment import SegmentedLayer, segment_depth_planes
from concept2mesh.pipeline.vectorize import vectorize_layers

REPO_ROOT = Path(__file__).resolve().parent.parent
RENDER_EVAL_SCRIPT = Path(__file__).resolve().with_name("blender_render_eval.py")
DEPTH_BASELINE_SCRIPT = Path(__file__).resolve().with_name("blender_depth_mesh_baseline.py")

PAN_ANGLES = [0.0, -5.0, 5.0, -10.0, 10.0, -15.0, 15.0]
ORBIT_ANGLES = [0.0, 20.0, 45.0, 90.0]
GT_ENVELOPE_ANGLES = [0.0, 10.0, 20.0, 25.0, 30.0, 45.0, 60.0, 90.0]
SWEEP_SCENES = ("meadow", "storm", "cave_arch", "cyber_alley")
EPSILON_SWEEP = [0.001, 0.002, 0.005, 0.01]
LAYERS_SWEEP = [3, 5, 7]
GT_PROP_KINDS = ("boulder", "suzanne", "torus_arch", "lantern_mesh", "column")
TIMING_REPEATS = 5


def _assert_editable_src_import() -> Path:
    pkg_file = Path(concept2mesh.__file__).resolve()
    expected_src = (REPO_ROOT / "src").resolve()
    try:
        pkg_file.relative_to(expected_src)
    except ValueError as exc:
        raise RuntimeError(
            f"concept2mesh was imported from {pkg_file}, NOT under {expected_src}! "
            "Install editable before running benchmarks."
        ) from exc
    return pkg_file


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_src_tree(src_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(src_dir.rglob("*.py")):
        rel = path.relative_to(src_dir).as_posix().encode("utf-8")
        h.update(rel + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _blender_version_string(blender_exe: Path) -> str:
    proc = subprocess.run([str(blender_exe), "--version"], capture_output=True, text=True, check=False)
    for line in proc.stdout.splitlines():
        if line.strip().startswith("Blender "):
            return line.strip()
    return "unknown"


def _hf_snapshot_revision(model_id: str) -> str | None:
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    refs_main = cache_dir / "refs" / "main"
    if refs_main.is_file():
        return refs_main.read_text(encoding="utf-8").strip()
    snaps = cache_dir / "snapshots"
    if snaps.is_dir():
        dirs = sorted(p.name for p in snaps.iterdir() if p.is_dir())
        if dirs:
            return dirs[-1]
    return None


def _median_iqr(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median": round(float(med), 4),
        "iqr": round(float(q75 - q25), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "n": int(arr.size),
    }


def _extract_json_tag(stdout: str, tag: str) -> dict[str, Any]:
    prefix = f"[{tag}] "
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith(prefix):
            return json.loads(s[len(prefix) :].strip())
    raise RuntimeError(f"Missing [{tag}] JSON payload in stdout:\n{stdout[-800:]}")


def _run_blender_eval_on_blend(
    blend_path: Path | None,
    eval_args: list[str],
    blender_path: Path,
    timeout: int = 600,
) -> dict[str, Any]:
    cmd = [str(blender_path), "--background"]
    if blend_path is not None:
        cmd.append(str(blend_path.resolve()))
    else:
        cmd.append("--factory-startup")
    cmd.extend([
        "--python-exit-code",
        "1",
        "--python",
        str(RENDER_EVAL_SCRIPT.resolve()),
        "--",
        *eval_args,
    ])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender eval failed (exit {proc.returncode}):\n"
            f"STDERR:\n{proc.stderr[-1000:]}\nSTDOUT:\n{proc.stdout[-1000:]}"
        )
    return _extract_json_tag(proc.stdout, "concept2mesh-eval")


def _run_depth_baseline(
    src_img: Path,
    depth_npy: Path,
    out_dir: Path,
    fig_dir: Path,
    prefix: str,
    pivot_y: float,
    angles: list[float],
    blender_path: Path,
    *,
    grid_w: int = 256,
    samples: int = 8,
) -> dict[str, Any]:
    angles_csv = ",".join(str(int(a)) for a in angles)
    cmd = [
        str(blender_path),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(DEPTH_BASELINE_SCRIPT.resolve()),
        "--",
        str(src_img.resolve()),
        str(depth_npy.resolve()),
        str(out_dir.resolve()),
        str(fig_dir.resolve()),
        prefix,
        str(pivot_y),
        angles_csv,
        str(grid_w),
        str(samples),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Depth baseline failed (exit {proc.returncode}):\n"
            f"STDERR:\n{proc.stderr[-1000:]}\nSTDOUT:\n{proc.stdout[-1000:]}"
        )
    return _extract_json_tag(proc.stdout, "concept2mesh-baseline")


def _measure_isolated_stage_peak_rss_mb(python_code: str) -> float:
    wrapper = (
        "import ctypes, os, sys\n"
        f"{python_code}\n"
        "if os.name == 'nt':\n"
        "    from ctypes import wintypes\n"
        "    class _PMC(ctypes.Structure):\n"
        "        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),\n"
        "                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),\n"
        "                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),\n"
        "                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),\n"
        "                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]\n"
        "    k32 = ctypes.WinDLL('kernel32', use_last_error=True); k32.GetCurrentProcess.restype = wintypes.HANDLE\n"
        "    psapi = ctypes.WinDLL('psapi', use_last_error=True)\n"
        "    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]\n"
        "    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL\n"
        "    pmc = _PMC(); pmc.cb = ctypes.sizeof(pmc)\n"
        "    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)\n"
        "    print('ISOLATED_RSS_MB:', round(pmc.PeakWorkingSetSize / (1024*1024), 2))\n"
        "else:\n"
        "    import resource\n"
        "    u = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "    d = (1024*1024) if sys.platform == 'darwin' else 1024\n"
        "    print('ISOLATED_RSS_MB:', round(u / d, 2))\n"
    )
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    proc = subprocess.run([sys.executable, "-c", wrapper], capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated RSS probe failed:\n{proc.stderr[-800:]}")
    for line in reversed(proc.stdout.splitlines()):
        if line.strip().startswith("ISOLATED_RSS_MB:"):
            return float(line.split(":", 1)[1].strip())
    return 0.0


def _measure_decomposed_gaps(rgba_png: Path) -> dict[str, float]:
    img = np.asarray(Image.open(rgba_png).convert("RGBA"), dtype=np.uint8)
    alpha = img[:, :, 3]
    h, w = alpha.shape
    total_px = max(1, h * w)
    uncovered = (alpha < 128).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(uncovered, connectivity=8)
    border_labels: set[int] = set()
    if num_labels > 1:
        border_labels.update(int(x) for x in np.unique(labels[0, :]) if x > 0)
        border_labels.update(int(x) for x in np.unique(labels[-1, :]) if x > 0)
        border_labels.update(int(x) for x in np.unique(labels[:, 0]) if x > 0)
        border_labels.update(int(x) for x in np.unique(labels[:, -1]) if x > 0)

    border_px = 0
    interior_px = 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if lbl in border_labels:
            border_px += area
        else:
            interior_px += area

    return {
        "total_gap_pct": round(100.0 * (border_px + interior_px) / total_px, 3),
        "border_gap_pct": round(100.0 * border_px / total_px, 3),
        "interior_gap_pct": round(100.0 * interior_px / total_px, 3),
    }


def _summarize_pan_gaps(renders: list[dict[str, Any]]) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, str]]:
    gaps_by_angle: dict[str, dict[str, float]] = {}
    render_paths: dict[str, str] = {}
    for item in renders:
        ang = int(round(float(item["angle_deg"])))
        p = Path(item["path"])
        gaps_by_angle[str(ang)] = _measure_decomposed_gaps(p)
        render_paths[str(ang)] = p.relative_to(REPO_ROOT).as_posix()

    g0 = gaps_by_angle["0"]
    sym_total: dict[str, float] = {}
    sym_border: dict[str, float] = {}
    sym_interior: dict[str, float] = {}
    sym_delta_total: dict[str, float] = {}
    sym_delta_interior: dict[str, float] = {}

    for mag in ("0", "5", "10", "15"):
        if mag == "0":
            tot, bdr, intr = g0["total_gap_pct"], g0["border_gap_pct"], g0["interior_gap_pct"]
        elif f"-{mag}" in gaps_by_angle and mag in gaps_by_angle:
            gm, gp = gaps_by_angle[f"-{mag}"], gaps_by_angle[mag]
            tot = round(0.5 * (gm["total_gap_pct"] + gp["total_gap_pct"]), 3)
            bdr = round(0.5 * (gm["border_gap_pct"] + gp["border_gap_pct"]), 3)
            intr = round(0.5 * (gm["interior_gap_pct"] + gp["interior_gap_pct"]), 3)
        else:
            continue
        sym_total[mag] = tot
        sym_border[mag] = bdr
        sym_interior[mag] = intr
        sym_delta_total[mag] = round(tot - g0["total_gap_pct"], 3)
        sym_delta_interior[mag] = round(intr - g0["interior_gap_pct"], 3)

    sym = {
        "total_pct": sym_total,
        "border_pct": sym_border,
        "interior_pct": sym_interior,
        "delta_total_pct": sym_delta_total,
        "delta_interior_pct": sym_delta_interior,
    }
    return gaps_by_angle, sym, render_paths


def _rasterize_svg_mask(svg_path: Path, width: int, height: int) -> np.ndarray:
    """Rasterize our OpenCV compound-path polygon SVG (fill-rule='evenodd') to a binary mask."""
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    canvas = np.zeros((height, width), dtype=np.uint8)
    for elem in root.iter():
        if not elem.tag.endswith("path"):
            continue
        d = elem.attrib.get("d", "")
        subpaths = [sp.strip() for sp in d.split("Z") if sp.strip()]
        path_mask = np.zeros((height, width), dtype=np.uint8)
        for sp in subpaths:
            tokens = sp.replace("M", " ").replace("L", " ").split()
            pts: list[list[int]] = []
            for tok in tokens:
                if "," in tok:
                    xs, ys = tok.split(",", 1)
                    pts.append([int(round(float(xs))), int(round(float(ys)))])
            if len(pts) >= 3:
                poly_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(poly_mask, [np.array(pts, dtype=np.int32)], 255)
                # XOR implements SVG fill-rule="evenodd" exactly!
                path_mask = cv2.bitwise_xor(path_mask, poly_mask)
        canvas = cv2.bitwise_or(canvas, path_mask)
    return canvas


def _compute_ssim_region(img1_rgb: np.ndarray, img2_rgb: np.ndarray, mask: np.ndarray) -> float:
    g1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    s1_sq = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1 * mu1
    s2_sq = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1_sq + s2_sq + c2)
    return float(np.mean((num / np.maximum(den, 1e-12))[mask]))


def _run_ground_truth_inpainting_benchmark(scene_name: str, image_path: Path) -> dict[str, Any]:
    gt_rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    gt_bgr = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR)
    gt_lab = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = gt_rgb.shape[:2]

    occ_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(occ_mask, (int(w * 0.28), int(h * 0.12)), (int(w * 0.28) + 26, int(h * 0.68)), 255, -1)
    cv2.line(occ_mask, (int(w * 0.45), int(h * 0.20)), (int(w * 0.62), int(h * 0.52)), 255, 22)
    cv2.ellipse(occ_mask, (int(w * 0.55), int(h * 0.72)), (36, 20), -12.0, 0, 360, 255, -1)

    corrupted_bgr = gt_bgr.copy()
    corrupted_bgr[occ_mask > 0] = (24, 20, 18)

    eval_mask_bool = occ_mask > 0
    inpaint_mask = cv2.dilate(occ_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)

    t_ns = time.perf_counter()
    ns_bgr = cv2.inpaint(corrupted_bgr, inpaint_mask, inpaintRadius=7.0, flags=cv2.INPAINT_NS)
    ns_s = round(time.perf_counter() - t_ns, 4)

    t_telea = time.perf_counter()
    telea_bgr = cv2.inpaint(corrupted_bgr, inpaint_mask, inpaintRadius=7.0, flags=cv2.INPAINT_TELEA)
    telea_s = round(time.perf_counter() - t_telea, 4)

    def _score(pred_bgr: np.ndarray, runtime_s: float) -> dict[str, float]:
        pred_rgb = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2RGB)
        pred_lab = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        de76 = float(np.mean(np.linalg.norm(pred_lab[eval_mask_bool] - gt_lab[eval_mask_bool], axis=1)))
        mse = float(np.mean((pred_rgb[eval_mask_bool].astype(np.float64) - gt_rgb[eval_mask_bool].astype(np.float64)) ** 2))
        psnr = 10.0 * np.log10((255.0 ** 2) / max(mse, 1e-12))
        ssim = _compute_ssim_region(gt_rgb, pred_rgb, eval_mask_bool)
        return {"delta_e76": round(de76, 2), "psnr_db": round(float(psnr), 2), "ssim": round(ssim, 4), "runtime_s": runtime_s}

    return {
        "scene": scene_name,
        "occluded_pixels": int(np.count_nonzero(eval_mask_bool)),
        "occluded_pct": round(100.0 * float(np.count_nonzero(eval_mask_bool)) / (h * w), 2),
        "methods": {
            "no_inpaint": _score(corrupted_bgr, 0.0),
            "navier_stokes": _score(ns_bgr, ns_s),
            "telea": _score(telea_bgr, telea_s),
        },
    }


def _measure_tuck_zone_proxy(
    source_image: Path,
    layers: list[SegmentedLayer],
    out_dir: Path,
    inpainted_tex_map: dict[str, str],
) -> dict[str, Any]:
    orig_rgb = np.asarray(Image.open(source_image).convert("RGB"), dtype=np.uint8)
    orig_lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = orig_rgb.shape[:2]
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    occluder_union = np.zeros((h, w), dtype=np.uint8)

    total_before_w, total_after_w, total_px = 0.0, 0.0, 0
    for idx, layer in enumerate(layers):
        raw_mask = layer.raw_mask if layer.raw_mask is not None else layer.mask
        if idx > 0 and np.any(occluder_union > 0):
            tuck = (layer.mask > 0) & (occluder_union > 0)
            n_px = int(np.count_nonzero(tuck))
            adj_ring = (cv2.dilate(tuck.astype(np.uint8) * 255, ring_kernel, iterations=1) > 0) & (raw_mask > 0) & (~tuck)
            if not np.any(adj_ring):
                adj_ring = raw_mask > 0
            if n_px > 0 and np.any(adj_ring):
                ref_lab = np.median(orig_lab[adj_ring], axis=0)
                de_b = float(np.mean(np.linalg.norm(orig_lab[tuck] - ref_lab, axis=1)))
                inp_rgb = np.asarray(Image.open(out_dir / inpainted_tex_map[layer.id]).convert("RGB"), dtype=np.uint8)
                inp_lab = cv2.cvtColor(inp_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                de_a = float(np.mean(np.linalg.norm(inp_lab[tuck] - ref_lab, axis=1)))
                total_before_w += de_b * n_px
                total_after_w += de_a * n_px
                total_px += n_px
        occluder_union = np.where(raw_mask > 0, 255, occluder_union).astype(np.uint8)

    mb = total_before_w / max(1, total_px)
    ma = total_after_w / max(1, total_px)
    return {
        "note": "Proxy metric comparing tuck-under pixels to adjacent 8px interior ring median; see ground_truth_inpainting for non-circular benchmark.",
        "total_tuck_pixels": total_px,
        "mean_delta_e_before": round(mb, 2),
        "mean_delta_e_after": round(ma, 2),
        "reduction_pct": round(100.0 * (1.0 - ma / max(1e-6, mb)), 2) if total_px > 0 else 0.0,
    }


def run_scene_benchmark(
    scene_name: str,
    image_path: Path,
    work_root: Path,
    raw_fig_dir: Path,
    *,
    samples: int = 8,
    teaser_samples: int = 64,
    detailed_repeats: bool = False,
    render_teaser: bool = False,
    blender_path: Path,
) -> tuple[dict[str, Any], np.ndarray, tuple[int, int]]:
    """Run 4-condition ablation + Dense Depth-Mesh LDI Baseline + GT Inpainting on one scene."""
    print(f"\n=== Scene [{scene_name}] ({image_path.name}) ===")
    scene_work = work_root / "scenes" / scene_name
    scene_work.mkdir(parents=True, exist_ok=True)

    t_cold = time.perf_counter()
    depth_res = estimate_depth(image_path, scene_work / "shared_depth", device="cpu")
    depth_first_s = round(time.perf_counter() - t_cold, 3)

    depth_warm_times: list[float] = []
    n_depth_reps = TIMING_REPEATS if detailed_repeats else 1
    for _ in range(n_depth_reps):
        tw = time.perf_counter()
        estimate_depth(image_path, scene_work / "shared_depth", device="cpu")
        depth_warm_times.append(time.perf_counter() - tw)
    depth_warm_stats = _median_iqr(depth_warm_times)
    shutil.copy2(depth_res.preview_png_path, raw_fig_dir / f"{scene_name}_depth_preview.png")

    conditions = [
        ("raw", False, False, 0, "seamless"),
        ("frustum_nodilate", True, False, 0, "seamless"),
        ("frustum_only", True, False, 4, "seamless"),
        ("full", True, True, 4, "seamless"),
    ]

    cond_results: dict[str, Any] = {}
    tuck_proxy: dict[str, Any] = {}

    for cond_name, use_frustum, use_inpaint, dilate_px, style in conditions:
        cond_dir = scene_work / cond_name
        if cond_dir.exists():
            shutil.rmtree(cond_dir)
        cond_dir.mkdir(parents=True, exist_ok=True)

        do_multi = detailed_repeats and cond_name == "full"
        total_iters = (TIMING_REPEATS + 1) if do_multi else 1
        seg_times, inp_times, vec_times, bld_times = [], [], [], []
        bld_summary: dict[str, Any] = {}
        manifest = None
        manifest_path = cond_dir / "scene_manifest.json"
        layers: list[SegmentedLayer] = []
        inpainted_map: dict[str, str] = {}

        for it in range(total_iters):
            t_seg = time.perf_counter()
            layers = segment_depth_planes(
                image_path, depth_res.depth_map, cond_dir, num_layers=5, method="kmeans", layer_dilation_px=dilate_px
            )
            dt_seg = time.perf_counter() - t_seg

            dt_inp = 0.0
            inpainted_map = {}
            if use_inpaint:
                t_inp = time.perf_counter()
                inpainted_map = generate_inpainted_layer_textures(image_path, layers, cond_dir)
                dt_inp = time.perf_counter() - t_inp

            t_vec = time.perf_counter()
            manifest, manifest_path = vectorize_layers(
                layers,
                image_size=depth_res.image_size,
                out_dir=cond_dir,
                source_image=image_path,
                epsilon=0.002,
                style=style,  # type: ignore[arg-type]
                frustum_scaling=use_frustum,
                inpaint_occlusions=False,
            )
            if use_inpaint:
                for spec in manifest.layers:
                    if spec.id in inpainted_map:
                        spec.texture_path = inpainted_map[spec.id]
                manifest.to_json_file(manifest_path)
            dt_vec = time.perf_counter() - t_vec

            t_bld = time.perf_counter()
            bld_proc = run_blender_script(
                BLENDER_SCENE_SCRIPT, [str(manifest_path), str(cond_dir), "generic"], blender_path=blender_path
            )
            dt_bld = time.perf_counter() - t_bld
            bld_summary = _extract_json_tag(bld_proc.stdout, "concept2mesh")

            if (not do_multi) or it > 0:
                seg_times.append(dt_seg)
                inp_times.append(dt_inp)
                vec_times.append(dt_vec)
                bld_times.append(dt_bld)

        if use_inpaint:
            tuck_proxy = _measure_tuck_zone_proxy(image_path, layers, cond_dir, inpainted_map)
            deepest_tex = cond_dir / inpainted_map[layers[-1].id]
            if deepest_tex.is_file():
                shutil.copy2(deepest_tex, raw_fig_dir / f"{scene_name}_layer04_inpainted.png")

        angles_csv = ",".join(str(int(a)) for a in PAN_ANGLES)
        # Save full/raw/baseline renders to paper/figures/raw; save frustum_nodilate/frustum_only
        # for primary scenes to raw_fig_dir and temp dir for auxiliary scenes to keep raw dir clean
        fig_target = raw_fig_dir if (cond_name in ("raw", "full") or scene_name in SWEEP_SCENES) else (cond_dir / "renders")
        eval_res = _run_blender_eval_on_blend(
            cond_dir / "scene.blend",
            ["scene_pan", str(fig_target), f"{scene_name}_{cond_name}", angles_csv, str(samples)],
            blender_path=blender_path,
        )

        teaser_paths: dict[str, str] = {}
        if render_teaser and cond_name == "full":
            t_eval = _run_blender_eval_on_blend(
                cond_dir / "scene.blend",
                ["scene_pan", str(raw_fig_dir), f"teaser_{scene_name}_full", "0,10", str(teaser_samples)],
                blender_path=blender_path,
            )
            for r in t_eval["renders"]:
                ang = int(round(float(r["angle_deg"])))
                src_p = Path(r["path"])
                tag = "00" if ang == 0 else f"p{ang:02d}"
                dst_p = raw_fig_dir / f"teaser_{scene_name}_full_{tag}.png"
                shutil.move(str(src_p), str(dst_p))
                teaser_paths[str(ang)] = dst_p.relative_to(REPO_ROOT).as_posix()

        gaps_by_angle, sym_gaps, render_paths = _summarize_pan_gaps(eval_res["renders"])
        seg_st, inp_st, vec_st, bld_st = (
            _median_iqr(seg_times),
            _median_iqr(inp_times),
            _median_iqr(vec_times),
            _median_iqr(bld_times),
        )
        total_warm_med = round(
            depth_warm_stats["median"] + seg_st["median"] + inp_st["median"] + vec_st["median"] + bld_st["median"], 3
        )

        cond_results[cond_name] = {
            "frustum_scaling": use_frustum,
            "inpaint_occlusions": use_inpaint,
            "layer_dilation_px": dilate_px,
            "style": style,
            "layers": len(manifest.layers) if manifest else 0,
            "total_tris": int(bld_summary["total_tris"]),
            "total_verts": int(eval_res["total_verts"]),
            "glb_size_kb": round((cond_dir / "scene.glb").stat().st_size / 1024.0, 1),
            "timings_s": {
                "depth_first_cold": depth_first_s,
                "depth_warm": depth_warm_stats,
                "segment": seg_st,
                "inpaint": inp_st,
                "vectorize": vec_st,
                "blender_build": bld_st,
                "total_warm_median": total_warm_med,
            },
            "peak_rss_mb": {
                "blender_build": float(bld_summary.get("blender_peak_rss_mb", 0.0)),
                "blender_render": float(eval_res.get("blender_peak_rss_mb", 0.0)),
            },
            "pan_camera": eval_res.get("pan_camera", {}),
            "gaps_by_angle": gaps_by_angle,
            "gaps_symmetric": sym_gaps,
            "renders": render_paths,
            **({"teaser_renders": teaser_paths} if teaser_paths else {}),
        }

    # Strict determinism invariant check on every scene
    assert cond_results["frustum_only"]["total_tris"] == cond_results["full"]["total_tris"]
    assert cond_results["frustum_only"]["gaps_symmetric"]["total_pct"] == cond_results["full"]["gaps_symmetric"]["total_pct"]

    # Dense Depth-Displaced Mesh Baseline (LDI pixel-grid with discontinuity tearing)
    pivot_y = float(cond_results["full"]["pan_camera"].get("pivot_y_m", 2.5))
    base_dir = scene_work / "baseline_ldi"
    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_res = _run_depth_baseline(
        image_path,
        depth_res.depth_npy_path,
        base_dir,
        raw_fig_dir if scene_name in SWEEP_SCENES else (base_dir / "renders"),
        f"{scene_name}_baseline_ldi",
        pivot_y,
        PAN_ANGLES,
        blender_path=blender_path,
        grid_w=256,
        samples=samples,
    )
    b_gaps_angle, b_gaps_sym, b_renders = _summarize_pan_gaps(base_res["renders"])
    tri_reduction_vs_256 = round(base_res["total_tris"] / max(1, cond_results["full"]["total_tris"]), 1)
    tri_reduction_vs_fullpx = round(base_res["full_res_pixel_tris_theoretical"] / max(1, cond_results["full"]["total_tris"]), 1)

    baseline_out = {
        "grid_dims": base_res["grid_dims"],
        "full_res_pixel_tris_theoretical": base_res["full_res_pixel_tris_theoretical"],
        "total_tris": base_res["total_tris"],
        "torn_discontinuity_tris": base_res["torn_discontinuity_tris"],
        "total_verts": base_res["total_verts"],
        "glb_size_kb": base_res["glb_size_kb"],
        "build_time_s": base_res["build_time_s"],
        "peak_rss_mb": {
            "blender_build": base_res["blender_build_peak_rss_mb"],
            "blender_render": base_res["blender_render_peak_rss_mb"],
        },
        "tri_reduction_vs_256grid": tri_reduction_vs_256,
        "tri_reduction_vs_full_pixel_grid": tri_reduction_vs_fullpx,
        "gaps_by_angle": b_gaps_angle,
        "gaps_symmetric": b_gaps_sym,
        "renders": b_renders,
    }

    # Non-circular GT inpainting evaluation
    gt_inpaint = _run_ground_truth_inpainting_benchmark(scene_name, image_path)

    # Isolated Python stage RSS on detailed scenes (meadow, storm)
    if detailed_repeats:
        cond_results["full"]["peak_rss_mb"]["python_depth"] = _measure_isolated_stage_peak_rss_mb(
            f"from concept2mesh.pipeline.depth import estimate_depth; "
            f"estimate_depth({str(image_path)!r}, {str(scene_work / 'rss_depth')!r}, device='cpu')"
        )
        cond_results["full"]["peak_rss_mb"]["python_cv_stages"] = _measure_isolated_stage_peak_rss_mb(
            f"import numpy as np; from concept2mesh.pipeline.segment import segment_depth_planes; "
            f"from concept2mesh.pipeline.vectorize import vectorize_layers; "
            f"d = np.load({str(scene_work / 'shared_depth' / 'depth_map.npy')!r}); "
            f"ls = segment_depth_planes({str(image_path)!r}, d, {str(scene_work / 'rss_cv')!r}, num_layers=5, method='kmeans'); "
            f"vectorize_layers(ls, (d.shape[1], d.shape[0]), {str(scene_work / 'rss_cv')!r}, source_image={str(image_path)!r})"
        )

    fc = cond_results["full"]
    print(
        f"  [Full] tris={fc['total_tris']:4d} vs LDI={baseline_out['total_tris']:,} ({tri_reduction_vs_256}x smaller) | "
        f"int_crack(0/10/15)={fc['gaps_symmetric']['interior_pct']['0']:.2f}/"
        f"{fc['gaps_symmetric']['interior_pct']['10']:.2f}/{fc['gaps_symmetric']['interior_pct']['15']:.2f}% "
        f"(LDI: {b_gaps_sym['interior_pct']['10']:.2f}% @ ±10°) | "
        f"GT Telea ΔE={gt_inpaint['methods']['telea']['delta_e76']:.1f} (NS={gt_inpaint['methods']['navier_stokes']['delta_e76']:.1f})"
    )

    scene_out = {
        "source_image": image_path.relative_to(REPO_ROOT).as_posix(),
        "image_size": list(depth_res.image_size),
        "conditions": cond_results,
        "dense_depth_baseline": baseline_out,
        "tuck_zone_proxy": tuck_proxy,
        "ground_truth_inpainting": gt_inpaint,
    }
    return scene_out, depth_res.depth_map, depth_res.image_size


def run_parameter_sweeps(
    sweep_inputs: dict[str, tuple[Path, np.ndarray, tuple[int, int]]],
    work_root: Path,
    blender_path: Path,
    *,
    samples: int = 8,
) -> dict[str, Any]:
    """Run quantitative sweeps for --epsilon (Pareto curve), --layers (3/5/7), and --ground-layers."""
    print("\n=== Parameter Sweeps (--epsilon, --layers, --ground-layers) ===")
    sweep_root = work_root / "sweeps"
    if sweep_root.exists():
        shutil.rmtree(sweep_root)
    sweep_root.mkdir(parents=True, exist_ok=True)

    # 1. --epsilon Pareto curve: triangle count vs 2D silhouette IoU
    eps_results: dict[str, Any] = {}
    for eps in EPSILON_SWEEP:
        ekey = f"{eps:.3f}"
        per_scene = {}
        tris_list, iou_list, verts_list = [], [], []
        for s_name, (img_p, d_map, img_sz) in sweep_inputs.items():
            edir = sweep_root / "epsilon" / ekey / s_name
            layers = segment_depth_planes(img_p, d_map, edir, num_layers=5, method="kmeans", layer_dilation_px=4)
            manifest, mpath = vectorize_layers(
                layers, image_size=img_sz, out_dir=edir, source_image=img_p, epsilon=eps,
                style="seamless", frustum_scaling=True, inpaint_occlusions=False,
            )
            bld = _extract_json_tag(
                run_blender_script(BLENDER_SCENE_SCRIPT, [str(mpath), str(edir), "generic"], blender_path=blender_path).stdout,
                "concept2mesh",
            )
            # Compute mean 2D Silhouette IoU across all 5 layers (rasterized SVG vs binary mask)
            w, h = img_sz
            layer_ious = []
            for lyr, spec in zip(layers, manifest.layers):
                svg_mask = _rasterize_svg_mask(edir / spec.svg_path, w, h) > 0
                ref_mask = lyr.mask > 0
                inter = np.count_nonzero(svg_mask & ref_mask)
                union = np.count_nonzero(svg_mask | ref_mask)
                layer_ious.append(float(inter) / max(1, int(union)))
            mean_iou = round(float(np.mean(layer_ious)), 4)
            svg_verts = sum(int(spec.vertex_count or 0) for spec in manifest.layers)
            per_scene[s_name] = {"total_tris": int(bld["total_tris"]), "svg_verts": svg_verts, "silhouette_iou": mean_iou}
            tris_list.append(float(bld["total_tris"]))
            iou_list.append(mean_iou)
            verts_list.append(float(svg_verts))

        eps_results[ekey] = {
            "epsilon": eps,
            "per_scene": per_scene,
            "aggregate": {
                "total_tris": _median_iqr(tris_list),
                "svg_verts": _median_iqr(verts_list),
                "silhouette_iou": _median_iqr(iou_list),
            },
        }
        print(
            f"  [epsilon={ekey}] med tris={eps_results[ekey]['aggregate']['total_tris']['median']:.0f} | "
            f"med IoU={eps_results[ekey]['aggregate']['silhouette_iou']['median']:.4f}"
        )

    # 2. --layers sweep (3, 5, 7)
    layers_results: dict[str, Any] = {}
    for nl in LAYERS_SWEEP:
        lkey = str(nl)
        per_scene = {}
        tris_l, int10_l, int15_l, time_l = [], [], [], []
        for s_name, (img_p, d_map, img_sz) in sweep_inputs.items():
            ldir = sweep_root / "layers" / lkey / s_name
            t0 = time.perf_counter()
            lyrs = segment_depth_planes(img_p, d_map, ldir, num_layers=nl, method="kmeans", layer_dilation_px=4)
            manifest, mpath = vectorize_layers(
                lyrs, image_size=img_sz, out_dir=ldir, source_image=img_p, epsilon=0.002,
                style="seamless", frustum_scaling=True, inpaint_occlusions=True,
            )
            bld = _extract_json_tag(
                run_blender_script(BLENDER_SCENE_SCRIPT, [str(mpath), str(ldir), "generic"], blender_path=blender_path).stdout,
                "concept2mesh",
            )
            dt = round(time.perf_counter() - t0, 3)
            ev = _run_blender_eval_on_blend(
                ldir / "scene.blend",
                ["scene_pan", str(ldir / "renders"), f"{s_name}_L{nl}", "0,-10,10,-15,15", str(samples)],
                blender_path=blender_path,
            )
            _, sym, _ = _summarize_pan_gaps(ev["renders"])
            per_scene[s_name] = {
                "total_tris": int(bld["total_tris"]),
                "interior_crack_pct": sym["interior_pct"],
                "post_depth_time_s": dt,
            }
            tris_l.append(float(bld["total_tris"]))
            int10_l.append(sym["interior_pct"]["10"])
            int15_l.append(sym["interior_pct"]["15"])
            time_l.append(dt)

        layers_results[lkey] = {
            "num_layers": nl,
            "per_scene": per_scene,
            "aggregate": {
                "total_tris": _median_iqr(tris_l),
                "interior_crack_10_pct": _median_iqr(int10_l),
                "interior_crack_15_pct": _median_iqr(int15_l),
                "post_depth_time_s": _median_iqr(time_l),
            },
        }
        print(
            f"  [layers={nl}] med tris={layers_results[lkey]['aggregate']['total_tris']['median']:.0f} | "
            f"med int_crack@10°={layers_results[lkey]['aggregate']['interior_crack_10_pct']['median']:.2f}% | "
            f"post-depth={layers_results[lkey]['aggregate']['post_depth_time_s']['median']:.2f}s"
        )

    # 3. --ground-layers OFF vs ON
    ground_results: dict[str, Any] = {}
    for gnd in (False, True):
        gkey = "on" if gnd else "off"
        per_scene = {}
        int0_l, int10_l, int15_l, tot10_l = [], [], [], []
        for s_name, (img_p, d_map, img_sz) in sweep_inputs.items():
            gdir = sweep_root / "ground" / gkey / s_name
            lyrs = segment_depth_planes(
                img_p, d_map, gdir, num_layers=5, method="kmeans", layer_dilation_px=4, ground_layers=gnd
            )
            _, mpath = vectorize_layers(
                lyrs, image_size=img_sz, out_dir=gdir, source_image=img_p, epsilon=0.002,
                style="seamless", frustum_scaling=True, inpaint_occlusions=True,
            )
            run_blender_script(BLENDER_SCENE_SCRIPT, [str(mpath), str(gdir), "generic"], blender_path=blender_path)
            ev = _run_blender_eval_on_blend(
                gdir / "scene.blend",
                ["scene_pan", str(gdir / "renders"), f"{s_name}_gnd_{gkey}", "0,-10,10,-15,15", str(samples)],
                blender_path=blender_path,
            )
            _, sym, _ = _summarize_pan_gaps(ev["renders"])
            per_scene[s_name] = {"total_pct": sym["total_pct"], "interior_pct": sym["interior_pct"]}
            int0_l.append(sym["interior_pct"]["0"])
            int10_l.append(sym["interior_pct"]["10"])
            int15_l.append(sym["interior_pct"]["15"])
            tot10_l.append(sym["total_pct"]["10"])

        ground_results[gkey] = {
            "ground_layers": gnd,
            "per_scene": per_scene,
            "aggregate": {
                "interior_crack_0_pct": _median_iqr(int0_l),
                "interior_crack_10_pct": _median_iqr(int10_l),
                "interior_crack_15_pct": _median_iqr(int15_l),
                "total_gap_10_pct": _median_iqr(tot10_l),
            },
        }
        print(
            f"  [ground_layers={gkey}] med int_crack(0/10/15)="
            f"{ground_results[gkey]['aggregate']['interior_crack_0_pct']['median']:.2f}/"
            f"{ground_results[gkey]['aggregate']['interior_crack_10_pct']['median']:.2f}/"
            f"{ground_results[gkey]['aggregate']['interior_crack_15_pct']['median']:.2f}%"
        )

    return {
        "scenes_tested": list(sweep_inputs.keys()),
        "epsilon_sweep": eps_results,
        "layers_sweep": layers_results,
        "ground_layers_sweep": ground_results,
    }


def _run_end_to_end_determinism_study(
    image_path: Path,
    work_root: Path,
    blender_path: Path,
) -> dict[str, Any]:
    """True end-to-end 5x determinism INCLUDING Stage 1 Depth Anything V2 CPU inference + 10-seed sensitivity."""
    print("\n=== True End-to-End Determinism (5x incl. Stage 1 Depth CPU) & 10-Seed Study ===")
    det_root = work_root / "determinism_e2e"
    if det_root.exists():
        shutil.rmtree(det_root)
    det_root.mkdir(parents=True, exist_ok=True)

    depth_hashes, manifest_hashes, masks_hashes, glb_hashes = [], [], [], []
    last_depth_map = None

    for r in range(5):
        rdir = det_root / f"run_{r}"
        rdir.mkdir(parents=True, exist_ok=True)
        dres = estimate_depth(image_path, rdir, device="cpu")
        last_depth_map = dres.depth_map
        layers = segment_depth_planes(image_path, dres.depth_map, rdir, num_layers=5, method="kmeans", layer_dilation_px=4)
        _, mpath = vectorize_layers(
            layers, image_size=dres.image_size, out_dir=rdir, source_image=image_path,
            epsilon=0.002, style="seamless", frustum_scaling=True, inpaint_occlusions=True,
        )
        run_blender_script(BLENDER_SCENE_SCRIPT, [str(mpath), str(rdir), "generic"], blender_path=blender_path)

        depth_hashes.append(_sha256_file(dres.depth_npy_path))
        manifest_hashes.append(_sha256_file(mpath))
        mh = hashlib.sha256()
        for lyr in layers:
            mh.update(_sha256_file(lyr.mask_path).encode("ascii"))
        masks_hashes.append(mh.hexdigest())
        glb_hashes.append(_sha256_file(rdir / "scene.glb"))

    seeds = [20240, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    orig_seed = segment_mod._KMEANS_SEED
    areas_by_seed: dict[str, list[int]] = {}
    try:
        for s in seeds:
            segment_mod._KMEANS_SEED = s
            sdir = det_root / f"seed_{s}"
            lyrs = segment_depth_planes(image_path, last_depth_map, sdir, num_layers=5, method="kmeans", layer_dilation_px=0)
            areas_by_seed[str(s)] = [lyr.pixel_count for lyr in lyrs]
    finally:
        segment_mod._KMEANS_SEED = orig_seed

    area_mat = np.asarray(list(areas_by_seed.values()), dtype=np.float64)
    rel_range_pct = [
        round(100.0 * float((area_mat[:, i].max() - area_mat[:, i].min()) / max(1.0, area_mat[:, i].mean())), 3)
        for i in range(area_mat.shape[1])
    ]

    det_summary = {
        "scope": "end_to_end_including_stage1_depth_cpu",
        "repeats": 5,
        "pinned_seed": orig_seed,
        "depth_all_identical": len(set(depth_hashes)) == 1,
        "manifest_all_identical": len(set(manifest_hashes)) == 1,
        "masks_all_identical": len(set(masks_hashes)) == 1,
        "glb_all_identical": len(set(glb_hashes)) == 1,
        "depth_sha256": depth_hashes[0],
        "manifest_sha256": manifest_hashes[0],
        "masks_sha256": masks_hashes[0],
        "glb_sha256": glb_hashes[0],
        "seed_sensitivity": {
            "seeds": seeds,
            "layer_areas_by_seed": areas_by_seed,
            "per_layer_rel_range_pct": rel_range_pct,
            "max_rel_range_pct": max(rel_range_pct),
        },
    }
    print(
        f"  [E2E Determinism 5x] depth={det_summary['depth_all_identical']} "
        f"manifest={det_summary['manifest_all_identical']} masks={det_summary['masks_all_identical']} "
        f"glb={det_summary['glb_all_identical']} | max 10-seed range={det_summary['seed_sensitivity']['max_rel_range_pct']:.3f}%"
    )
    return det_summary


def run_prop_benchmark(
    prop_name: str,
    image_path: Path,
    work_root: Path,
    raw_fig_dir: Path,
    *,
    height_m: float = 2.0,
    thickness_m: float = 0.40,
    target_tris: int = 2500,
    skip_rembg: bool = False,
    samples: int = 16,
    blender_path: Path,
) -> dict[str, Any]:
    """Run CPU-only prop benchmark with 5x warm repeats (separating cold rembg), strict watertight & <=128 collider checks."""
    print(f"\n=== Prop Benchmark [{prop_name}] ({image_path.name}) ===")
    prop_dir = work_root / "props" / prop_name
    if prop_dir.exists():
        shutil.rmtree(prop_dir)
    prop_dir.mkdir(parents=True, exist_ok=True)

    # Resolve cutout once (separating one-time rembg CPU time from warm heightmap + sculpt repeats)
    rembg_s = 0.0
    cutout_path = image_path
    if not skip_rembg:
        cached_cutout = work_root / f"{prop_name}_cutout.png"
        cached_meta = work_root / f"{prop_name}_rembg_meta.json"
        if cached_cutout.is_file():
            cutout_path = cached_cutout
            if cached_meta.is_file():
                rembg_s = float(json.loads(cached_meta.read_text(encoding="utf-8")).get("rembg_s", 0.0))
        else:
            t_rm = time.perf_counter()
            from concept2mesh.pipeline.prop_mesh import _remove_background_rembg

            with Image.open(image_path) as raw_pil:
                _remove_background_rembg(raw_pil).save(cached_cutout)
            rembg_s = round(time.perf_counter() - t_rm, 3)
            cutout_path = cached_cutout

    # 1 warm-up + 5 timed repeats for heightmap + Blender sculpt
    hm_times, bld_times = [], []
    assets = None
    bld_summary: dict[str, Any] = {}
    for it in range(TIMING_REPEATS + 1):
        t0 = time.perf_counter()
        assets = prepare_prop_assets(cutout_path, prop_dir, skip_rembg=True, use_depth=True, device="cpu")
        dt_hm = time.perf_counter() - t0

        t1 = time.perf_counter()
        bld_proc = run_blender_script(
            BLENDER_PROP_SCRIPT,
            [
                str(assets.albedo_path),
                str(assets.alpha_path),
                str(assets.heightmap_path),
                str(prop_dir),
                str(height_m),
                str(thickness_m),
                str(target_tris),
                "godot",
                prop_name,
            ],
            blender_path=blender_path,
        )
        dt_bld = time.perf_counter() - t1
        bld_summary = _extract_json_tag(bld_proc.stdout, "concept2mesh")

        if it > 0:
            hm_times.append(dt_hm)
            bld_times.append(dt_bld)

    assert assets is not None
    shutil.copy2(assets.heightmap_path, raw_fig_dir / f"prop_{prop_name}_heightmap.png")
    shutil.copy2(assets.albedo_path, raw_fig_dir / f"prop_{prop_name}_albedo.png")

    angles_csv = ",".join(str(int(a)) for a in ORBIT_ANGLES)
    eval_res = _run_blender_eval_on_blend(
        prop_dir / "prop.blend",
        ["prop_orbit", str(raw_fig_dir), f"prop_{prop_name}", angles_csv, str(samples)],
        blender_path=blender_path,
    )

    hm_st = _median_iqr(hm_times)
    bld_st = _median_iqr(bld_times)
    warm_no_rembg_med = round(hm_st["median"] + bld_st["median"], 3)
    total_with_rembg = round(rembg_s + warm_no_rembg_med, 3)

    audit = eval_res["mesh_audit"]
    col_tris = int(eval_res.get("collider_tris", 0))
    assert col_tris <= 128, f"Collider triangle cap violated on {prop_name}: {col_tris} > 128"

    print(
        f"  [{prop_name:8s}] tris={audit['tris']} | col_tris={col_tris:3d} (<=128) | "
        f"watertight={audit['is_watertight']} ({audit['boundary_edges']}/{audit['non_manifold_edges']}) | "
        f"rembg={rembg_s:.2f}s + warm={warm_no_rembg_med:.2f}s | build_rss={bld_summary.get('blender_peak_rss_mb', 0):.0f}MB"
    )

    return {
        "source_image": image_path.relative_to(REPO_ROOT).as_posix(),
        "cropped_size": [assets.width, assets.height],
        "used_depth_blend": assets.used_depth,
        "skip_rembg": skip_rembg,
        "target_height_m": height_m,
        "target_thickness_m": thickness_m,
        "target_tris": target_tris,
        "timings_s": {
            "rembg_cutout": round(rembg_s, 3),
            "heightmap_warm": hm_st,
            "blender_sculpt_warm": bld_st,
            "total_warm_no_rembg_median": warm_no_rembg_med,
            "total_with_rembg": total_with_rembg,
        },
        "peak_rss_mb": {
            "blender_build": float(bld_summary.get("blender_peak_rss_mb", 0.0)),
            "blender_render": float(eval_res.get("blender_peak_rss_mb", 0.0)),
        },
        "glb_size_kb": round((prop_dir / "prop.glb").stat().st_size / 1024.0, 1),
        "collider_name": eval_res.get("collider_name"),
        "collider_tris": col_tris,
        "mesh_audit": audit,
        "heightmap_preview": f"paper/figures/raw/prop_{prop_name}_heightmap.png",
        "albedo_preview": f"paper/figures/raw/prop_{prop_name}_albedo.png",
        "renders": {
            str(int(round(float(r["angle_deg"])))): Path(r["path"]).relative_to(REPO_ROOT).as_posix()
            for r in eval_res["renders"]
        },
    }


def run_gt_prop_envelope_study(work_root: Path, raw_fig_dir: Path, blender_path: Path) -> dict[str, Any]:
    """Ground-truth 3D relief envelope study across 5 diverse Blender meshes (0°..90°)."""
    print("\n=== Ground-Truth 2.5D Relief Prop Envelope Study (5 Meshes, 0°..90°) ===")
    gt_root = work_root / "gt_props"
    if gt_root.exists():
        shutil.rmtree(gt_root)
    gt_root.mkdir(parents=True, exist_ok=True)

    angles_csv = ",".join(str(int(a)) for a in GT_ENVELOPE_ANGLES)
    study_out: dict[str, Any] = {}

    for kind in GT_PROP_KINDS:
        kdir = gt_root / kind
        kdir.mkdir(parents=True, exist_ok=True)
        gt_info = _run_blender_eval_on_blend(
            None, ["gt_prop_create", str(kdir), kind, angles_csv, "16"], blender_path=blender_path
        )
        gt_dims = gt_info["dimensions_m"]
        gt_thickness = float(gt_dims[1])
        front_png = Path(gt_info["front_png"])
        shutil.copy2(front_png, raw_fig_dir / f"gt_{kind}_front.png")

        recon_dir = kdir / "recon"
        assets = prepare_prop_assets(front_png, recon_dir, skip_rembg=True, use_depth=True, device="cpu")
        run_blender_script(
            BLENDER_PROP_SCRIPT,
            [
                str(assets.albedo_path),
                str(assets.alpha_path),
                str(assets.heightmap_path),
                str(recon_dir),
                "2.0",
                str(round(gt_thickness, 3)),
                "2500",
                "generic",
                f"recon_{kind}",
            ],
            blender_path=blender_path,
        )
        rec_info = _run_blender_eval_on_blend(
            recon_dir / "prop.blend",
            ["prop_raycast_eval", str(recon_dir), f"recon_{kind}", angles_csv, "1"],
            blender_path=blender_path,
        )

        per_angle: dict[str, dict[str, float]] = {}
        for deg in GT_ENVELOPE_ANGLES:
            key = str(int(round(deg)))
            gt_npz = np.load(gt_info["ray_files"][key])
            rc_npz = np.load(rec_info["ray_files"][key])
            gt_m, gt_d = gt_npz["mask"], gt_npz["depth"]
            rc_m, rc_d = rc_npz["mask"], rc_npz["depth"]
            inter = gt_m & rc_m
            union = gt_m | rc_m
            iou = float(np.count_nonzero(inter)) / max(1, int(np.count_nonzero(union)))
            rmse = float(np.sqrt(np.mean((rc_d[inter] - gt_d[inter]) ** 2))) if np.any(inter) else float("nan")
            per_angle[key] = {"silhouette_iou": round(iou, 4), "depth_rmse_m": round(rmse, 4)}

        study_out[kind] = {"gt_dimensions_m": gt_dims, "per_angle": per_angle}
        print(
            f"  [GT {kind:12s}] IoU(0/10/20/25/30/45/60/90) = "
            + "/".join(f"{per_angle[str(int(a))]['silhouette_iou']:.2f}" for a in GT_ENVELOPE_ANGLES)
        )

    return study_out


def _compute_aggregates(results: dict[str, Any]) -> dict[str, Any]:
    scenes = results["scenes"]
    cond_agg: dict[str, Any] = {}
    for c_key in ("raw", "frustum_nodilate", "frustum_only", "full"):
        cond_agg[c_key] = {
            "total_tris": _median_iqr([s["conditions"][c_key]["total_tris"] for s in scenes.values()]),
            "glb_size_kb": _median_iqr([s["conditions"][c_key]["glb_size_kb"] for s in scenes.values()]),
            "total_warm_s": _median_iqr([s["conditions"][c_key]["timings_s"]["total_warm_median"] for s in scenes.values()]),
            "blender_build_rss_mb": _median_iqr([s["conditions"][c_key]["peak_rss_mb"]["blender_build"] for s in scenes.values()]),
            "total_gap_0": _median_iqr([s["conditions"][c_key]["gaps_symmetric"]["total_pct"]["0"] for s in scenes.values()]),
            "total_gap_10": _median_iqr([s["conditions"][c_key]["gaps_symmetric"]["total_pct"]["10"] for s in scenes.values()]),
            "total_gap_15": _median_iqr([s["conditions"][c_key]["gaps_symmetric"]["total_pct"]["15"] for s in scenes.values()]),
            "interior_crack_0": _median_iqr([s["conditions"][c_key]["gaps_symmetric"]["interior_pct"]["0"] for s in scenes.values()]),
            "interior_crack_5": _median_iqr([s["conditions"][c_key]["gaps_symmetric"]["interior_pct"]["5"] for s in scenes.values()]),
            "interior_crack_10": _median_iqr([s["conditions"][c_key]["gaps_symmetric"]["interior_pct"]["10"] for s in scenes.values()]),
            "interior_crack_15": _median_iqr([s["conditions"][c_key]["gaps_symmetric"]["interior_pct"]["15"] for s in scenes.values()]),
        }

    baseline_agg = {
        "total_tris": _median_iqr([s["dense_depth_baseline"]["total_tris"] for s in scenes.values()]),
        "tri_reduction_vs_256grid": _median_iqr([s["dense_depth_baseline"]["tri_reduction_vs_256grid"] for s in scenes.values()]),
        "tri_reduction_vs_full_pixel_grid": _median_iqr([s["dense_depth_baseline"]["tri_reduction_vs_full_pixel_grid"] for s in scenes.values()]),
        "glb_size_kb": _median_iqr([s["dense_depth_baseline"]["glb_size_kb"] for s in scenes.values()]),
        "build_time_s": _median_iqr([s["dense_depth_baseline"]["build_time_s"] for s in scenes.values()]),
        "interior_crack_0": _median_iqr([s["dense_depth_baseline"]["gaps_symmetric"]["interior_pct"]["0"] for s in scenes.values()]),
        "interior_crack_10": _median_iqr([s["dense_depth_baseline"]["gaps_symmetric"]["interior_pct"]["10"] for s in scenes.values()]),
        "interior_crack_15": _median_iqr([s["dense_depth_baseline"]["gaps_symmetric"]["interior_pct"]["15"] for s in scenes.values()]),
    }

    gt_inp_agg = {}
    for m_key in ("no_inpaint", "navier_stokes", "telea"):
        gt_inp_agg[m_key] = {
            "delta_e76": _median_iqr([s["ground_truth_inpainting"]["methods"][m_key]["delta_e76"] for s in scenes.values()]),
            "psnr_db": _median_iqr([s["ground_truth_inpainting"]["methods"][m_key]["psnr_db"] for s in scenes.values()]),
            "ssim": _median_iqr([s["ground_truth_inpainting"]["methods"][m_key]["ssim"] for s in scenes.values()]),
            "runtime_s": _median_iqr([s["ground_truth_inpainting"]["methods"][m_key]["runtime_s"] for s in scenes.values()]),
        }

    return {
        "n_scenes": len(scenes),
        "n_props": len(results["props"]),
        "n_gt_meshes": len(results["gt_prop_envelope"]),
        "scene_conditions": cond_agg,
        "dense_depth_baseline": baseline_agg,
        "ground_truth_inpainting": gt_inp_agg,
    }


def _generate_latex_tables(results: dict[str, Any], out_tex: Path) -> None:
    agg = results["aggregates"]
    scenes = results["scenes"]
    lines: list[str] = [
        "% Auto-generated by benchmarks/run_benchmarks.py v3.0 -- DO NOT EDIT MANUALLY.",
        "% Requires \\usepackage{booktabs} in the parent JCGT LaTeX manuscript.",
        "",
        "% =============================================================================",
        "% Table 1: N=10 Scene Parallax Ablation + Dense Depth-Mesh LDI Baseline",
        "% =============================================================================",
        r"\begin{table}[t]",
        r"  \centering",
        f"  \\caption{{Summary of 4-condition 2.5D parallax ablation and dense depth-displaced mesh baseline ($256\\times144$ LDI grid with discontinuity tearing) across $N={agg['n_scenes']}$ diverse concept-art scenes (reported as Median [IQR]). Total Gap (\\%) includes border-connected canvas edges; Interior Crack (\\%) isolates inter-layer disocclusion holes not touching the viewport border.}}",
        r"  \label{tab:scene_ablation_agg}",
        r"  \small",
        r"  \begin{tabular}{@{}lrrrrrrr@{}}",
        r"    \toprule",
        r"    & & & \multicolumn{2}{c}{Total Gap (\%)} & \multicolumn{3}{c}{Interior Crack (\%)} \\",
        r"    \cmidrule(lr){4-5} \cmidrule(lr){6-8}",
        r"    Method / Condition & Tris & GLB (KB) & $0^\circ$ & $\pm 15^\circ$ & $0^\circ$ & $\pm 10^\circ$ & $\pm 15^\circ$ \\",
        r"    \midrule",
    ]

    for c_key, label in [
        ("raw", "Raw Extrusion"),
        ("frustum_nodilate", "Frustum (0px dil.)"),
        ("frustum_only", "Frustum + 4px dil."),
        ("full", "Full (+ Telea, Ours)"),
    ]:
        ca = agg["scene_conditions"][c_key]
        lines.append(
            f"    {label} & {ca['total_tris']['median']:,.0f} [{ca['total_tris']['iqr']:.0f}] & "
            f"{ca['glb_size_kb']['median']:,.0f} & "
            f"{ca['total_gap_0']['median']:.2f} & {ca['total_gap_15']['median']:.2f} & "
            f"{ca['interior_crack_0']['median']:.2f} & {ca['interior_crack_10']['median']:.2f} & "
            f"{ca['interior_crack_15']['median']:.2f} \\\\"
        )

    ba = agg["dense_depth_baseline"]
    lines.extend([
        r"    \midrule",
        f"    Dense Depth Mesh (256-grid) & {ba['total_tris']['median']:,.0f} [{ba['total_tris']['iqr']:.0f}] & "
        f"{ba['glb_size_kb']['median']:,.0f} & -- & -- & "
        f"{ba['interior_crack_0']['median']:.2f} & {ba['interior_crack_10']['median']:.2f} & "
        f"{ba['interior_crack_15']['median']:.2f} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
        "% =============================================================================",
        "% Table 2: Per-Scene Full Pipeline vs. Dense Depth-Mesh Baseline (All N=10)",
        "% =============================================================================",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Per-scene comparison of our full 2.5D vector pipeline vs.\ the $256\times144$ dense depth-displaced mesh baseline across all 10 concept-art scenes (warm CPU total runtime, triangle count, reduction factor, and interior crack \% at $\pm 10^\circ$).}",
        r"  \label{tab:per_scene_10}",
        r"  \small",
        r"  \begin{tabular}{@{}lrrrrrrr@{}}",
        r"    \toprule",
        r"    Scene & Ours Tris & LDI Tris & Reduction & Ours Int.@$10^\circ$ & LDI Int.@$10^\circ$ & Time (s) & Build RSS \\",
        r"    \midrule",
    ])

    for s_name, s_data in scenes.items():
        fc = s_data["conditions"]["full"]
        bd = s_data["dense_depth_baseline"]
        pretty = s_name.replace("_", " ").title()
        lines.append(
            f"    {pretty} & {fc['total_tris']:,} & {bd['total_tris']:,} & "
            f"{bd['tri_reduction_vs_256grid']:.1f}$\\times$ & "
            f"{fc['gaps_symmetric']['interior_pct']['10']:.2f}\\% & "
            f"{bd['gaps_symmetric']['interior_pct']['10']:.2f}\\% & "
            f"{fc['timings_s']['total_warm_median']:.2f} & "
            f"{fc['peak_rss_mb']['blender_build']:.0f} MB \\\\"
        )

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
        "% =============================================================================",
        "% Table 3: N=10 Ground-Truth Occlusion Inpainting Benchmark",
        "% =============================================================================",
        r"\begin{table}[t]",
        r"  \centering",
        f"  \\caption{{Non-circular ground-truth occlusion inpainting benchmark aggregated across $N={agg['n_scenes']}$ scenes (Median [IQR]). Synthetic dark foreground occluders are composited over clean interior regions and scored strictly on the true hidden pixels.}}",
        r"  \label{tab:gt_inpaint}",
        r"  \small",
        r"  \begin{tabular}{@{}lrrrr@{}}",
        r"    \toprule",
        r"    Method & $\Delta E_{76} \downarrow$ & PSNR (dB) $\uparrow$ & SSIM $\uparrow$ & Time (s) \\",
        r"    \midrule",
    ])

    for m_key, m_lbl in [
        ("no_inpaint", "No Inpainting"),
        ("navier_stokes", "Navier--Stokes (NS)"),
        ("telea", "Telea (Ours)"),
    ]:
        gm = agg["ground_truth_inpainting"][m_key]
        lines.append(
            f"    {m_lbl} & {gm['delta_e76']['median']:.2f} [{gm['delta_e76']['iqr']:.2f}] & "
            f"{gm['psnr_db']['median']:.2f} [{gm['psnr_db']['iqr']:.2f}] & "
            f"{gm['ssim']['median']:.4f} [{gm['ssim']['iqr']:.4f}] & "
            f"{gm['runtime_s']['median']:.3f} \\\\"
        )

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
        "% =============================================================================",
        "% Table 4: Parameter Sweeps (--epsilon, --layers, --ground-layers)",
        "% =============================================================================",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Sensitivity sweeps (median across 4 diverse scenes: meadow, storm, cave arch, cyber alley) for polygon simplification $\epsilon$ (triangle budget vs.\ 2D silhouette IoU), layer count $N$, and optional terrain grounding (\texttt{--ground-layers}).}",
        r"  \label{tab:param_sweeps}",
        r"  \small",
        r"  \begin{tabular}{@{}llrrrr@{}}",
        r"    \toprule",
        r"    Sweep & Setting & Tris & SVG Verts & Silh.\ IoU & Int.\ Crack @$10^\circ$ \\",
        r"    \midrule",
    ])

    sw = results["parameter_sweeps"]
    for ekey, edata in sw["epsilon_sweep"].items():
        ea = edata["aggregate"]
        lines.append(
            f"    $\\epsilon$ & {ekey} & {ea['total_tris']['median']:,.0f} & "
            f"{ea['svg_verts']['median']:,.0f} & {ea['silhouette_iou']['median']:.4f} & -- \\\\"
        )
    lines.append(r"    \midrule")
    for lkey, ldata in sw["layers_sweep"].items():
        la = ldata["aggregate"]
        lines.append(
            f"    Layers $N$ & {lkey} & {la['total_tris']['median']:,.0f} & -- & -- & "
            f"{la['interior_crack_10_pct']['median']:.2f}\\% \\\\"
        )
    lines.append(r"    \midrule")
    for gkey, gdata in sw["ground_layers_sweep"].items():
        ga = gdata["aggregate"]
        lines.append(
            f"    Grounding & {gkey.upper()} & -- & -- & -- & "
            f"{ga['interior_crack_10_pct']['median']:.2f}\\% (0$^\\circ$: {ga['interior_crack_0_pct']['median']:.2f}\\%) \\\\"
        )

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
        "% =============================================================================",
        "% Table 5: N=6 2.5D Relief Prop Benchmark (5x Warm Repeats, Watertight, <=128 Col)",
        "% =============================================================================",
        r"\begin{table}[t]",
        r"  \centering",
        f"  \\caption{{CPU-only 2.5D relief prop benchmark across $N={agg['n_props']}$ props (target 2,500 tris, Godot convex-hull \\texttt{{-col}} capped at $\\le 128$ tris). Warm times report median [IQR] over $n=5$ repeats after 1 warm-up; one-time \\texttt{{rembg}} cutout time is listed separately.}}",
        r"  \label{tab:prop_benchmark}",
        r"  \small",
        r"  \begin{tabular}{@{}lrrrrrrrc@{}}",
        r"    \toprule",
        r"    Prop & Tris & Col. & rembg (s) & Height (s) & Sculpt (s) & Build RSS & GLB (KB) & Watertight \\",
        r"    \midrule",
    ])

    for p_name, p_data in results["props"].items():
        a = p_data["mesh_audit"]
        t = p_data["timings_s"]
        rss = p_data["peak_rss_mb"]
        pretty = p_name.replace("_", " ").title()
        wt = "Yes (0/0)" if a["is_watertight"] else f"No ({a['boundary_edges']}/{a['non_manifold_edges']})"
        rm_str = f"{t['rembg_cutout']:.2f}" if t["rembg_cutout"] > 0 else "--"
        lines.append(
            f"    {pretty} & {a['tris']:,} & {p_data['collider_tris']} & {rm_str} & "
            f"{t['heightmap_warm']['median']:.2f} & "
            f"{t['blender_sculpt_warm']['median']:.2f} [{t['blender_sculpt_warm']['iqr']:.2f}] & "
            f"{rss['blender_build']:.0f} MB & {p_data['glb_size_kb']:.0f} & {wt} \\\\"
        )

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
        "% =============================================================================",
        "% Table 6: N=5 Ground-Truth 3D Relief Prop Envelope Study (0°..90°)",
        "% =============================================================================",
        r"\begin{table}[t]",
        r"  \centering",
        f"  \\caption{{Measured 2.5D relief prop fidelity vs.\\ azimuth viewing angle across $N={agg['n_gt_meshes']}$ ground-truth 3D Blender meshes (height $2.0\\,\\mathrm{{m}}$). Reports Silhouette IoU ($\\uparrow$) and metric camera-space Depth RMSE in meters ($\\downarrow$).}}",
        r"  \label{tab:prop_envelope}",
        r"  \small",
        r"  \begin{tabular}{@{}llrrrrrrrr@{}}",
        r"    \toprule",
        r"    Mesh & Metric & $0^\circ$ & $10^\circ$ & $20^\circ$ & $25^\circ$ & $30^\circ$ & $45^\circ$ & $60^\circ$ & $90^\circ$ \\",
        r"    \midrule",
    ])

    gt_env = results["gt_prop_envelope"]
    for k_idx, (kind, kdata) in enumerate(gt_env.items()):
        pa = kdata["per_angle"]
        pretty = kind.replace("_", " ").title()
        ious = " & ".join(f"{pa[str(int(a))]['silhouette_iou']:.2f}" for a in GT_ENVELOPE_ANGLES)
        rmses = " & ".join(f"{pa[str(int(a))]['depth_rmse_m']:.3f}" for a in GT_ENVELOPE_ANGLES)
        lines.append(f"    {pretty} & Silh.\\ IoU & {ious} \\\\")
        lines.append(f"     & Depth RMSE (m) & {rmses} \\\\")
        if k_idx < len(gt_env) - 1:
            lines.append(r"    \midrule")

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    pkg_file = _assert_editable_src_import()

    parser = argparse.ArgumentParser(description="Run reproducible CPU-only JCGT v3.0 benchmarks for concept2mesh.")
    parser.add_argument("--samples", type=int, default=8, help="Cycles CPU samples for ablation pan renders.")
    parser.add_argument("--teaser-samples", type=int, default=64, help="Cycles CPU samples for mandatory JCGT teaser.")
    parser.add_argument("--prop-samples", type=int, default=16, help="Cycles CPU samples for prop orbit renders.")
    parser.add_argument("--blender-path", type=Path, default=None, help="Optional explicit Blender binary path.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from benchmarks/_work/checkpoint_v3.json if present.",
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    blender_exe = find_blender(args.blender_path)

    paper_data_dir = REPO_ROOT / "paper" / "data"
    raw_fig_dir = REPO_ROOT / "paper" / "figures" / "raw"
    work_root = REPO_ROOT / "benchmarks" / "_work"
    paper_data_dir.mkdir(parents=True, exist_ok=True)
    raw_fig_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    ckpt_path = work_root / "checkpoint_v3.json"
    ckpt: dict[str, Any] = {}
    if args.resume and ckpt_path.is_file():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))

    def _save_ckpt() -> None:
        ckpt_path.write_text(json.dumps(ckpt, indent=2) + "\n", encoding="utf-8")

    dataset_manifest = json.loads((paper_data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))

    # 1. N = 10 Scenes: 4-condition ablation + Dense LDI baseline + GT inpainting
    scenes_out: dict[str, Any] = ckpt.setdefault("scenes", {})
    sweep_inputs: dict[str, tuple[Path, np.ndarray, tuple[int, int]]] = {}
    first_scene_path: Path | None = None

    for idx, entry in enumerate(dataset_manifest["scenes"]):
        s_name = entry["id"]
        s_path = REPO_ROOT / entry["path"]
        if first_scene_path is None:
            first_scene_path = s_path
        if s_name in scenes_out:
            d_npy = work_root / "scenes" / s_name / "shared_depth" / "depth_map.npy"
            if s_name in SWEEP_SCENES and d_npy.is_file():
                dm = np.load(d_npy)
                sweep_inputs[s_name] = (s_path, dm, (dm.shape[1], dm.shape[0]))
            continue
        s_res, d_map, img_sz = run_scene_benchmark(
            s_name,
            s_path,
            work_root,
            raw_fig_dir,
            samples=args.samples,
            teaser_samples=args.teaser_samples,
            detailed_repeats=(s_name in ("meadow", "storm")),
            render_teaser=(idx == 0),
            blender_path=blender_exe,
        )
        scenes_out[s_name] = s_res
        _save_ckpt()
        if s_name in SWEEP_SCENES:
            sweep_inputs[s_name] = (s_path, d_map, img_sz)

    # 2. Parameter Sweeps (--epsilon, --layers, --ground-layers)
    if "parameter_sweeps" in ckpt:
        sweeps_out = ckpt["parameter_sweeps"]
    else:
        sweeps_out = run_parameter_sweeps(sweep_inputs, work_root, blender_exe, samples=args.samples)
        ckpt["parameter_sweeps"] = sweeps_out
        _save_ckpt()

    # 3. True End-to-End Determinism (5x incl. Stage 1 Depth CPU) + 10-seed sensitivity
    assert first_scene_path is not None
    if "determinism" in ckpt:
        determinism_out = ckpt["determinism"]
    else:
        determinism_out = _run_end_to_end_determinism_study(first_scene_path, work_root, blender_exe)
        ckpt["determinism"] = determinism_out
        _save_ckpt()

    # 4. N = 6 Props (5x warm repeats, watertight 0/0, <=128 collider cap)
    props_out: dict[str, Any] = ckpt.setdefault("props", {})
    for entry in dataset_manifest["props"]:
        p_name = entry["id"]
        if p_name in props_out:
            continue
        p_path = REPO_ROOT / entry["path"]
        props_out[p_name] = run_prop_benchmark(
            p_name,
            p_path,
            work_root,
            raw_fig_dir,
            height_m=2.5 if p_name == "tree" else 2.0,
            thickness_m=0.45 if p_name in ("crystal", "chest", "potion") else 0.40,
            target_tris=2500,
            skip_rembg=(p_name == "crystal"),
            samples=args.prop_samples,
            blender_path=blender_exe,
        )
        _save_ckpt()

    # 5. N = 5 Ground-Truth 3D Reference Mesh Envelope Study
    if "gt_prop_envelope" in ckpt:
        gt_envelope_out = ckpt["gt_prop_envelope"]
    else:
        gt_envelope_out = run_gt_prop_envelope_study(work_root, raw_fig_dir, blender_exe)
        ckpt["gt_prop_envelope"] = gt_envelope_out
        _save_ckpt()

    results: dict[str, Any] = {
        "schema_version": "3.0",
        "concept2mesh_version": __version__,
        "environment": {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu": platform.processor(),
            "logical_cores": os.cpu_count(),
            "device": "cpu",
            "concept2mesh_file": str(pkg_file),
            "src_tree_sha256": _sha256_src_tree(REPO_ROOT / "src" / "concept2mesh"),
            "kmeans_seed": segment_mod._KMEANS_SEED,
            "blender_version": _blender_version_string(blender_exe),
            "blender_executable": str(blender_exe),
            "hf_depth_model": DEFAULT_DEPTH_MODEL,
            "hf_depth_revision": _hf_snapshot_revision(DEFAULT_DEPTH_MODEL),
            "packages": {
                "torch": _pkg_version("torch"),
                "transformers": _pkg_version("transformers"),
                "opencv-python": _pkg_version("opencv-python"),
                "numpy": _pkg_version("numpy"),
                "pillow": _pkg_version("pillow"),
                "pydantic": _pkg_version("pydantic"),
                "vtracer": _pkg_version("vtracer"),
                "rembg": _pkg_version("rembg"),
                "onnxruntime": _pkg_version("onnxruntime"),
            },
        },
        "dataset_manifest": "paper/data/dataset_manifest.json",
        "pan_angles_deg": PAN_ANGLES,
        "orbit_angles_deg": ORBIT_ANGLES,
        "gt_envelope_angles_deg": GT_ENVELOPE_ANGLES,
        "timing_repeats": TIMING_REPEATS,
        "scenes": scenes_out,
        "parameter_sweeps": sweeps_out,
        "determinism": determinism_out,
        "props": props_out,
        "gt_prop_envelope": gt_envelope_out,
    }
    results["aggregates"] = _compute_aggregates(results)

    json_path = paper_data_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    tex_path = paper_data_dir / "tables.tex"
    _generate_latex_tables(results, tex_path)

    print(f"\nWrote v3.0 benchmark JSON -> {json_path}")
    print(f"Wrote v3.0 LaTeX tables   -> {tex_path}")


if __name__ == "__main__":
    main()
