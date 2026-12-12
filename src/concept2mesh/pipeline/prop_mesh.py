"""2D isolated object image -> edge-bled albedo, alpha mask, and hybrid 16-bit heightmap.

Prepares clean CPU-friendly texture assets (``albedo.png``, ``alpha.png``,
``heightmap.png``) for ``blender_prop.py`` to sculpt into a watertight, game-ready
3D ``.glb`` prop.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PropAssets:
    """Intermediate textures generated for headless Blender prop sculpting."""

    albedo_path: Path
    alpha_path: Path
    heightmap_path: Path
    width: int
    height: int
    used_depth: bool


def _has_clean_alpha(img: Image.Image) -> bool:
    """Return True if ``img`` already has meaningful transparency (cutout alpha channel)."""
    if img.mode not in ("RGBA", "LA") and "transparency" not in img.info:
        return False
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[:, :, 3]
    total = alpha.size
    if total == 0:
        return False
    transparent_ratio = float(np.count_nonzero(alpha < 16)) / total
    opaque_ratio = float(np.count_nonzero(alpha > 200)) / total
    return transparent_ratio >= 0.01 and opaque_ratio >= 0.01


def _remove_background_rembg(img: Image.Image) -> Image.Image:
    """Lazily run ``rembg`` on CPU using ``birefnet-general-lite`` (fallback: ``u2net``)."""
    try:
        from rembg import new_session, remove
    except ImportError as exc:
        raise ImportError(
            "Background removal requires `rembg`. Install it via "
            "`pip install \"concept2mesh[prop]\"` or `uv pip install \"rembg[cpu]\"`, "
            "or pass `--skip-rembg` if your image already has a transparent background."
        ) from exc

    session = None
    for model_name in ("birefnet-general-lite", "u2net"):
        try:
            logger.info("Loading rembg model %s on CPU...", model_name)
            session = new_session(model_name, providers=["CPUExecutionProvider"])
            break
        except Exception as exc:
            logger.warning("rembg model %s unavailable (%s); trying fallback.", model_name, exc)

    if session is None:
        return remove(img).convert("RGBA")
    return remove(img, session=session).convert("RGBA")


def _crop_with_padding(rgba: np.ndarray, pad: int = 16) -> np.ndarray:
    """Tightly crop to non-transparent pixels and add a clean transparent border of ``pad`` px."""
    alpha = rgba[:, :, 3]
    fg = alpha >= 128
    if not np.any(fg):
        fg = alpha > 0
    if not np.any(fg):
        raise ValueError("Input prop image is completely transparent (no foreground pixels found).")

    ys, xs = np.nonzero(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    cropped = rgba[y0:y1, x0:x1]
    ch, cw = cropped.shape[:2]
    padded = np.zeros((ch + 2 * pad, cw + 2 * pad, 4), dtype=np.uint8)
    padded[pad : pad + ch, pad : pad + cw] = cropped
    return padded


def _edge_bleed_albedo(rgb: np.ndarray, alpha: np.ndarray, bleed_px: int = 12) -> np.ndarray:
    """Bleed opaque border RGB colors outward into transparent pixels to prevent UV halos."""
    filled_mask = (alpha >= 128).astype(np.uint8)
    if not np.any(filled_mask):
        return rgb.copy()

    out = rgb.astype(np.float32)
    out[filled_mask == 0] = 0.0
    kernel = np.ones((3, 3), dtype=np.float32)

    for _ in range(max(1, bleed_px)):
        # Sum neighbor colors and count filled neighbors for each pixel
        count = cv2.filter2D(filled_mask.astype(np.float32), cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
        border_unfilled = (filled_mask == 0) & (count > 0.5)
        if not np.any(border_unfilled):
            break
        for c in range(3):
            channel_sum = cv2.filter2D(out[:, :, c], cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
            out[:, :, c][border_unfilled] = channel_sum[border_unfilled] / count[border_unfilled]
        filled_mask[border_unfilled] = 1

    result = np.clip(np.round(out), 0, 255).astype(np.uint8)

    # Fill any remaining exterior transparent pixels with median foreground color so
    # mipmaps never blend with black or white background padding.
    remaining = filled_mask == 0
    if np.any(remaining):
        fg_pixels = rgb[alpha >= 128]
        fill_color = np.median(fg_pixels, axis=0).astype(np.uint8) if fg_pixels.size else np.array([128, 128, 128], dtype=np.uint8)
        result[remaining] = fill_color

    return result


def _try_estimate_masked_depth(
    albedo_rgb: np.ndarray,
    bin_mask: np.ndarray,
    *,
    device: str = "auto",
) -> np.ndarray | None:
    """Attempt local Depth Anything V2 relief estimation; return None if unavailable."""
    try:
        from concept2mesh.pipeline.depth import (
            DEFAULT_DEPTH_MODEL,
            _estimate_depth_torch,
            normalize_depth,
        )
    except Exception:
        return None

    try:
        pil_rgb = Image.fromarray(albedo_rgb, mode="RGB")
        raw = _estimate_depth_torch(pil_rgb, model_id=DEFAULT_DEPTH_MODEL, device=device)
        h, w = bin_mask.shape
        if raw.shape != (h, w):
            raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
        # normalize_depth(invert=True) gives 0.0 = closest, 1.0 = farthest;
        # flip to relief where 1.0 = closest bulge, 0.0 = farthest
        depth_norm = normalize_depth(raw, invert=True)
        relief = 1.0 - depth_norm
        fg_vals = relief[bin_mask > 0]
        if fg_vals.size == 0:
            return None
        r_min = float(np.percentile(fg_vals, 2))
        r_max = float(np.percentile(fg_vals, 98))
        if r_max - r_min < 1e-4:
            return None
        return np.clip((relief - r_min) / (r_max - r_min), 0.0, 1.0).astype(np.float32)
    except Exception as exc:
        logger.info("Depth Anything V2 unavailable for prop relief (%s); using distance profile.", exc)
        return None


def _compute_hybrid_heightmap(
    albedo_rgb: np.ndarray,
    alpha: np.ndarray,
    *,
    use_depth: bool = True,
    device: str = "auto",
) -> tuple[np.ndarray, bool]:
    """Build a smooth ``[0.0, 1.0]`` float32 inflation heightmap from distance transform (+ optional depth)."""
    bin_mask = (alpha >= 128).astype(np.uint8)
    dist = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5).astype(np.float32)
    max_dist = float(dist.max())
    if max_dist < 1e-6:
        return np.zeros_like(dist, dtype=np.float32), False

    dist_norm = dist / max_dist
    # sqrt profile rounds edges organically like an inflated pillow/sculpt rather than a sharp cone
    profile = np.sqrt(np.clip(dist_norm, 0.0, 1.0)).astype(np.float32)

    used_depth = False
    if use_depth:
        depth_relief = _try_estimate_masked_depth(albedo_rgb, bin_mask, device=device)
        if depth_relief is not None:
            # Modulate depth relief by sqrt(profile) so height smoothly tapers to 0.0 at silhouette border
            height = 0.60 * profile + 0.40 * (depth_relief * np.sqrt(profile))
            used_depth = True
        else:
            height = profile
    else:
        height = profile

    # Light Gaussian blur to eliminate spiky micro-noise while keeping clean silhouette zeroing
    h, w = height.shape
    sigma = max(1.0, min(h, w) * 0.008)
    height = cv2.GaussianBlur(height, (0, 0), sigmaX=sigma, sigmaY=sigma)
    height *= bin_mask.astype(np.float32)

    peak = float(height.max())
    if peak > 1e-6:
        height = np.clip(height / peak, 0.0, 1.0).astype(np.float32)

    return height, used_depth


def prepare_prop_assets(
    image_path: str | Path,
    out_dir: str | Path,
    *,
    skip_rembg: bool = False,
    padding_px: int = 16,
    bleed_px: int = 12,
    use_depth: bool = True,
    device: str = "auto",
) -> PropAssets:
    """Prepare ``albedo.png``, ``alpha.png``, and 16-bit ``heightmap.png`` for a single prop."""
    src_path = Path(image_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Input prop image not found: {src_path}")

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src_path) as raw_img:
        if skip_rembg or _has_clean_alpha(raw_img):
            rgba_pil = raw_img.convert("RGBA")
        else:
            rgba_pil = _remove_background_rembg(raw_img)

    rgba = np.asarray(rgba_pil, dtype=np.uint8)
    cropped_rgba = _crop_with_padding(rgba, pad=padding_px)

    rgb = cropped_rgba[:, :, :3]
    alpha = cropped_rgba[:, :, 3]
    albedo_rgb = _edge_bleed_albedo(rgb, alpha, bleed_px=bleed_px)

    height_f32, used_depth = _compute_hybrid_heightmap(
        albedo_rgb,
        alpha,
        use_depth=use_depth,
        device=device,
    )

    albedo_path = output_dir / "albedo.png"
    alpha_path = output_dir / "alpha.png"
    heightmap_path = output_dir / "heightmap.png"

    Image.fromarray(albedo_rgb, mode="RGB").save(albedo_path)
    Image.fromarray(alpha, mode="L").save(alpha_path)

    height_u16 = np.clip(np.round(height_f32 * 65535.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(str(heightmap_path), height_u16)

    h, w = alpha.shape
    return PropAssets(
        albedo_path=albedo_path,
        alpha_path=alpha_path,
        heightmap_path=heightmap_path,
        width=w,
        height=h,
        used_depth=used_depth,
    )
