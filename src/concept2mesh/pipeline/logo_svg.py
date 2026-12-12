"""Hybrid logo/illustration raster-to-SVG vectorizer with OCR typography separation.

Pipeline architecture:
1. Optional lazy OCR detection via ``rapidocr-onnxruntime`` (only loaded when
   ``text_mode`` is ``"native"`` or ``"trace"``).
2. Branch A (``<g id="artwork">``): Erase detected text boxes with sampled local
   background color, optionally strip uniform corner background via flood-fill
   (``--remove-bg``), apply native-resolution OpenCV cleanup (bilateral filter ->
   k-means palette quantization -> median blur), and trace with ``vtracer``.
3. Branch B (``<g id="typography">``):
   - ``native``: Inject editable SVG ``<text>`` elements calibrated to tight ink
     bounds, baseline, width, and sampled dominant foreground hex color.
   - ``trace``: Crop each text box, run strict 1-bit Otsu binarization with
     polarity normalization (zero gray halos), trace with sharp ``vtracer`` binary
     settings, recolor paths, and translate back into document coordinates.
   - ``off``: Skip OCR and leave ``<g id="typography">`` empty.
4. Composite into a single namespace-clean SVG with explicit ``viewBox="0 0 W H"``.
"""

from __future__ import annotations

import copy
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image

SVG_NS = "http://www.w3.org/2000/svg"
DEFAULT_FONT_FAMILY = "Inter, Montserrat, Arial, sans-serif"
TextMode = Literal["native", "trace", "off"]


@dataclass(frozen=True)
class TextDetection:
    """Single OCR text detection with tight ink bounds and sampled colors."""

    text: str
    polygon: list[tuple[float, float]]
    x: int
    y: int
    w: int
    h: int
    ink_x: int
    ink_y: int
    ink_w: int
    ink_h: int
    confidence: float
    fg_hex: str
    bg_bgr: tuple[int, int, int]


@dataclass(frozen=True)
class LogoSvgResult:
    """Summary returned by :func:`convert_image_to_hybrid_svg`."""

    svg_path: Path
    image_size: tuple[int, int]
    text_mode: TextMode
    detections: list[TextDetection]
    artwork_path_count: int
    typography_element_count: int


def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = (int(np.clip(c, 0, 255)) for c in bgr)
    return f"#{r:02X}{g:02X}{b:02X}"


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return (b, g, r)


def _bgr_luma(bgr: tuple[int, int, int]) -> float:
    b, g, r = bgr
    return 0.114 * float(b) + 0.587 * float(g) + 0.299 * float(r)


def _load_image_bgra(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an image via Pillow into ``(bgr, alpha)`` uint8 arrays."""
    with Image.open(image_path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = rgba[:, :, 3].copy()
    return bgr, alpha


def _composite_over_white(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Composite a BGRA image onto solid white for clean OCR contrast."""
    if np.all(alpha == 255):
        return bgr
    a = (alpha.astype(np.float32) / 255.0)[:, :, None]
    blended = bgr.astype(np.float32) * a + 255.0 * (1.0 - a)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _load_rapidocr() -> Any:
    """Lazily import and construct ``RapidOCR``."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise ImportError(
            "rapidocr-onnxruntime is required for --text-mode 'native' or 'trace'. "
            "Install it with: uv pip install rapidocr-onnxruntime"
        ) from exc
    return RapidOCR()


def _sample_perimeter_bg(
    img_bgr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[int, int, int]:
    """Sample median background BGR color from a perimeter ring around ``(x0, y0, x1, y1)``."""
    h, w = img_bgr.shape[:2]
    pad = max(4, min(16, int(round(min(max(1, x1 - x0), max(1, y1 - y0)) * 0.12))))
    bx0 = max(0, x0 - pad)
    by0 = max(0, y0 - pad)
    bx1 = min(w, x1 + pad)
    by1 = min(h, y1 + pad)

    patch = img_bgr[by0:by1, bx0:bx1]
    ring_mask = np.ones((by1 - by0, bx1 - bx0), dtype=bool)
    ring_mask[y0 - by0 : y1 - by0, x0 - bx0 : x1 - bx0] = False

    ring_pixels = patch[ring_mask]
    if ring_pixels.size == 0:
        # Fallback if the box touches every border of the image: use outer 1px edge of box
        roi = img_bgr[y0:y1, x0:x1]
        border_pixels = np.concatenate(
            [roi[0, :], roi[-1, :], roi[:, 0], roi[:, -1]],
            axis=0,
        )
        med = np.median(border_pixels, axis=0)
    else:
        med = np.median(ring_pixels, axis=0)

    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def _sample_fg_and_ink_bounds(
    roi_bgr: np.ndarray,
    bg_bgr: tuple[int, int, int],
    x0: int,
    y0: int,
) -> tuple[str, tuple[int, int, int, int]]:
    """Extract dominant foreground hex color and tight ink bounding box inside an OCR crop."""
    roi_h, roi_w = roi_bgr.shape[:2]
    bg_vec = np.array(bg_bgr, dtype=np.float32)
    dist = np.linalg.norm(roi_bgr.astype(np.float32) - bg_vec, axis=2)
    dist_u8 = np.clip(dist, 0.0, 255.0).astype(np.uint8)

    otsu_thr, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_mask = dist_u8 >= max(int(otsu_thr), 25)

    if not np.any(fg_mask):
        # Fallback to top 10% most contrasting pixels inside the box
        cutoff = float(np.percentile(dist, 90))
        fg_mask = dist >= max(cutoff, 1.0)

    if not np.any(fg_mask):
        return "#000000", (x0, y0, roi_w, roi_h)

    ys, xs = np.where(fg_mask)
    ink_x0 = x0 + int(xs.min())
    ink_y0 = y0 + int(ys.min())
    ink_w = max(1, int(xs.max()) - int(xs.min()) + 1)
    ink_h = max(1, int(ys.max()) - int(ys.min()) + 1)

    # Sample dominant foreground color from core ink pixels (top 50% distance from bg),
    # eliminating blended anti-aliasing halos along glyph edges.
    fg_dists = dist[fg_mask]
    core_cutoff = float(np.percentile(fg_dists, 50))
    core_mask = fg_mask & (dist >= core_cutoff)
    core_pixels = roi_bgr[core_mask] if np.any(core_mask) else roi_bgr[fg_mask]
    fg_med = np.median(core_pixels, axis=0)
    fg_bgr = (int(round(fg_med[0])), int(round(fg_med[1])), int(round(fg_med[2])))

    return _bgr_to_hex(fg_bgr), (ink_x0, ink_y0, ink_w, ink_h)


def detect_text_regions(img_bgr: np.ndarray) -> list[TextDetection]:
    """Detect text regions using RapidOCR and sample foreground/background colors."""
    ocr = _load_rapidocr()
    result, _ = ocr(img_bgr)
    if not result:
        return []

    height, width = img_bgr.shape[:2]
    detections: list[TextDetection] = []
    for entry in result:
        if len(entry) < 3:
            continue
        box, raw_text, score = entry[0], entry[1], entry[2]
        text = str(raw_text).strip()
        if not text:
            continue

        pts = np.asarray(box, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] < 2:
            continue

        x0 = max(0, int(np.floor(float(pts[:, 0].min()))))
        y0 = max(0, int(np.floor(float(pts[:, 1].min()))))
        x1 = min(width, int(np.ceil(float(pts[:, 0].max()))))
        y1 = min(height, int(np.ceil(float(pts[:, 1].max()))))
        w = x1 - x0
        h = y1 - y0
        if w <= 0 or h <= 0:
            continue

        bg_bgr = _sample_perimeter_bg(img_bgr, x0, y0, x1, y1)
        roi = img_bgr[y0:y1, x0:x1]
        fg_hex, (ink_x, ink_y, ink_w, ink_h) = _sample_fg_and_ink_bounds(roi, bg_bgr, x0, y0)

        polygon = [(float(pt[0]), float(pt[1])) for pt in pts]
        detections.append(
            TextDetection(
                text=text,
                polygon=polygon,
                x=x0,
                y=y0,
                w=w,
                h=h,
                ink_x=ink_x,
                ink_y=ink_y,
                ink_w=ink_w,
                ink_h=ink_h,
                confidence=float(score),
                fg_hex=fg_hex,
                bg_bgr=bg_bgr,
            )
        )

    detections.sort(key=lambda d: (d.ink_y, d.ink_x))
    return detections


def _quantize_kmeans(img_bgr: np.ndarray, max_colors: int) -> np.ndarray:
    """Quantize an image to ``max_colors`` via OpenCV k-means at native resolution."""
    h, w = img_bgr.shape[:2]
    pixels = img_bgr.reshape((-1, 3))
    n_pixels = pixels.shape[0]

    # Fast check for images with very few unique colors (e.g., synthetic graphics)
    sample_step = max(1, n_pixels // 50_000)
    unique_sample = np.unique(pixels[::sample_step], axis=0)
    k = min(max(1, int(max_colors)), max(1, len(unique_sample)))
    if k <= 1:
        mean_bgr = np.round(pixels.mean(axis=0)).astype(np.uint8)
        return np.broadcast_to(mean_bgr, (h, w, 3)).copy()

    # Fit cluster centers deterministically; subsample only when images are very large
    # so 2048x2048 logos stay snappy while preserving exact full-res pixel assignment.
    max_fit_samples = 200_000
    if n_pixels > max_fit_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_pixels, size=max_fit_samples, replace=False)
        fit_data = pixels[idx].astype(np.float32)
    else:
        fit_data = pixels.astype(np.float32)

    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, _, centers = cv2.kmeans(
        fit_data,
        k,
        None,
        criteria,
        attempts=3,
        flags=cv2.KMEANS_PP_CENTERS,
    )
    centers_u8 = np.clip(np.round(centers), 0, 255).astype(np.uint8)
    centers_f32 = centers.astype(np.float32)

    # Assign every full-resolution pixel to its nearest k-means center in chunks
    labels = np.empty(n_pixels, dtype=np.int32)
    chunk_size = 250_000
    for start in range(0, n_pixels, chunk_size):
        end = min(n_pixels, start + chunk_size)
        chunk = pixels[start:end].astype(np.float32)
        # Squared Euclidean distance: ||x - c||^2
        diffs = chunk[:, None, :] - centers_f32[None, :, :]
        dists = np.sum(diffs * diffs, axis=2)
        labels[start:end] = np.argmin(dists, axis=1)

    return centers_u8[labels].reshape((h, w, 3))


def _flood_fill_corner_background(img_bgr: np.ndarray, tolerance: int = 18) -> np.ndarray:
    """Return a boolean mask of uniform exterior background pixels flood-filled from corners."""
    h, w = img_bgr.shape[:2]
    corner_coords = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]

    # Sample 3x3 patches at corners to avoid single-pixel artifacts
    corner_colors = []
    for cx, cy in corner_coords:
        x0, x1 = max(0, cx - 1), min(w, cx + 2)
        y0, y1 = max(0, cy - 1), min(h, cy + 2)
        corner_colors.append(np.median(img_bgr[y0:y1, x0:x1].reshape(-1, 3), axis=0))
    corner_colors_arr = np.asarray(corner_colors, dtype=np.float32)
    ref_color = np.median(corner_colors_arr, axis=0)

    bg_mask = np.zeros((h, w), dtype=bool)
    lo_up = (tolerance, tolerance, tolerance)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE

    for (cx, cy), col in zip(corner_coords, corner_colors_arr):
        if float(np.linalg.norm(col - ref_color)) > max(30.0, tolerance * 1.6):
            continue
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(img_bgr.copy(), ff_mask, (cx, cy), (0, 0, 0), lo_up, lo_up, flags)
        bg_mask |= ff_mask[1:-1, 1:-1] > 0

    return bg_mask


def _prepare_artwork_image(
    img_bgr: np.ndarray,
    alpha: np.ndarray,
    detections: list[TextDetection],
    *,
    max_colors: int,
    remove_bg: bool,
    erase_pad: int = 4,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Erase text boxes, run native-res OpenCV cleanup, and optionally strip background."""
    h, w = img_bgr.shape[:2]
    work_bgr = _composite_over_white(img_bgr, alpha).copy()

    # Paint out every detected text box (padded by ~4px) with its sampled local background
    for det in detections:
        ex0 = max(0, det.x - erase_pad)
        ey0 = max(0, det.y - erase_pad)
        ex1 = min(w, det.x + det.w + erase_pad)
        ey1 = min(h, det.y + det.h + erase_pad)
        work_bgr[ey0:ey1, ex0:ex1] = det.bg_bgr

    # Native-resolution OpenCV cleanup (no bicubic upscaling before k-means)
    filtered = cv2.bilateralFilter(work_bgr, d=9, sigmaColor=75, sigmaSpace=75)
    quant = _quantize_kmeans(filtered, max_colors=max_colors)
    cleaned = cv2.medianBlur(quant, 5)

    has_input_alpha = bool(np.any(alpha < 128))
    if not remove_bg and not has_input_alpha:
        return cleaned, None

    out_alpha = alpha.copy()
    if remove_bg:
        # Flood-fill on the quantized/median-cleaned image for crisp, fringe-free cutout
        bg_mask = _flood_fill_corner_background(cleaned, tolerance=12)
        out_alpha[bg_mask] = 0

    return cleaned, out_alpha


def _run_vtracer_color(input_png: Path, output_svg: Path) -> None:
    """Trace a color PNG to SVG using vtracer >= 1.0 (with 0.6.x fallback)."""
    import vtracer

    if hasattr(vtracer, "Config") and hasattr(vtracer, "convert_file"):
        cfg = vtracer.Config(
            mode="spline",
            hierarchical="stacked",
            filter_speckle=20,
            corner_threshold=55,
            simplify=1.5,
        )
        vtracer.convert_file(str(input_png), str(output_svg), cfg)
    else:
        vtracer.convert_image_to_svg_py(
            str(input_png),
            str(output_svg),
            colormode="color",
            hierarchical="stacked",
            mode="spline",
            filter_speckle=20,
            corner_threshold=55,
        )


def _run_vtracer_binary(input_png: Path, output_svg: Path) -> None:
    """Trace a 1-bit dark-on-white PNG with sharp typography settings."""
    import vtracer

    if hasattr(vtracer, "Config") and hasattr(vtracer, "convert_file"):
        cfg = vtracer.Config(
            clustering="binary",
            mode="spline",
            corner_threshold=30,
            simplify=0.3,
            filter_speckle=4,
        )
        vtracer.convert_file(str(input_png), str(output_svg), cfg)
    else:
        vtracer.convert_image_to_svg_py(
            str(input_png),
            str(output_svg),
            colormode="binary",
            mode="spline",
            corner_threshold=30,
            filter_speckle=4,
        )


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _clone_with_svg_ns(element: ET.Element) -> ET.Element:
    """Deep-copy an XML element tree, ensuring every tag uses ``SVG_NS``."""
    cloned = copy.deepcopy(element)
    for node in cloned.iter():
        local = _strip_ns(node.tag)
        node.tag = f"{{{SVG_NS}}}{local}"
    return cloned


def _build_native_text_element(det: TextDetection, font_family: str) -> ET.Element:
    """Build a calibrated editable ``<text>`` SVG element for one OCR detection."""
    has_descender = any(ch in "gjpqy" for ch in det.text)
    if has_descender:
        font_size = float(det.ink_h) / 0.90
        baseline_y = float(det.ink_y + det.ink_h) - 0.20 * font_size
    else:
        font_size = float(det.ink_h) / 0.72
        baseline_y = float(det.ink_y + det.ink_h)

    center_x = float(det.ink_x) + float(det.ink_w) / 2.0

    attrs = {
        "x": f"{center_x:.1f}",
        "y": f"{baseline_y:.1f}",
        "text-anchor": "middle",
        "font-family": font_family,
        "font-size": f"{font_size:.1f}",
        "font-weight": "700",
        "fill": det.fg_hex,
    }
    if len(det.text.strip()) >= 2:
        attrs["textLength"] = f"{float(det.ink_w):.1f}"
        attrs["lengthAdjust"] = "spacing"

    el = ET.Element(f"{{{SVG_NS}}}text", attrs)
    el.text = det.text
    return el


def _binarize_text_crop(
    crop_bgr: np.ndarray,
    det: TextDetection,
) -> np.ndarray:
    """Produce a crisp 1-bit mask with black (0) text on white (255) background."""
    bg_luma = _bgr_luma(det.bg_bgr)
    fg_luma = _bgr_luma(_hex_to_bgr(det.fg_hex))

    if abs(fg_luma - bg_luma) >= 25.0:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if fg_luma > bg_luma:
            # Light text on dark background -> invert so text is 0 (black) on 255 (white)
            bw = cv2.bitwise_not(bw)
    else:
        # Isoluminant colored text on colored background: threshold by color distance from bg
        bg_vec = np.array(det.bg_bgr, dtype=np.float32)
        dist = np.linalg.norm(crop_bgr.astype(np.float32) - bg_vec, axis=2)
        dist_u8 = np.clip(dist, 0.0, 255.0).astype(np.uint8)
        _, fg_white = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw = cv2.bitwise_not(fg_white)

    # Polarity guard: ensure the 1px border of the crop is predominantly white (255)
    border = np.concatenate([bw[0, :], bw[-1, :], bw[:, 0], bw[:, -1]])
    if float(border.mean()) < 127.5:
        bw = cv2.bitwise_not(bw)

    return bw


def _build_traced_text_group(
    img_bgr: np.ndarray,
    det: TextDetection,
    all_detections: list[TextDetection],
    tmp_dir: Path,
    index: int,
    crop_pad: int = 6,
) -> ET.Element | None:
    """Crop, 1-bit Otsu binarize, trace, recolor, and position one text detection."""
    h, w = img_bgr.shape[:2]
    cx0 = max(0, det.x - crop_pad)
    cy0 = max(0, det.y - crop_pad)
    cx1 = min(w, det.x + det.w + crop_pad)
    cy1 = min(h, det.y + det.h + crop_pad)

    crop = img_bgr[cy0:cy1, cx0:cx1].copy()

    # Mask out any neighboring text detections that fall inside the padded crop
    for other in all_detections:
        if other is det:
            continue
        ix0 = max(cx0, other.x)
        iy0 = max(cy0, other.y)
        ix1 = min(cx1, other.x + other.w)
        iy1 = min(cy1, other.y + other.h)
        if ix1 > ix0 and iy1 > iy0:
            crop[iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0] = det.bg_bgr

    bw = _binarize_text_crop(crop, det)
    bw_png = tmp_dir / f"text_{index:02d}.png"
    bw_svg = tmp_dir / f"text_{index:02d}.svg"
    Image.fromarray(bw, mode="L").save(bw_png)
    _run_vtracer_binary(bw_png, bw_svg)

    traced_root = ET.fromstring(bw_svg.read_text(encoding="utf-8"))
    paths = [el for el in traced_root.iter() if _strip_ns(el.tag) == "path"]
    if not paths:
        return None

    group = ET.Element(f"{{{SVG_NS}}}g", {"transform": f"translate({cx0}, {cy0})"})
    for path_el in paths:
        cloned = _clone_with_svg_ns(path_el)
        cloned.set("fill", det.fg_hex)
        group.append(cloned)
    return group


def convert_image_to_hybrid_svg(
    image_path: str | Path,
    out_svg: str | Path,
    *,
    max_colors: int = 7,
    text_mode: TextMode = "native",
    font_family: str = DEFAULT_FONT_FAMILY,
    remove_bg: bool = False,
) -> LogoSvgResult:
    """Convert a raster logo/illustration into a clean, layered hybrid SVG.

    Args:
        image_path: Input raster image path (``.png``, ``.jpg``, ``.jpeg``, ``.webp``).
        out_svg: Destination ``.svg`` file path.
        max_colors: Target palette size for OpenCV k-means quantization on artwork.
        text_mode: ``"native"`` (editable ``<text>``), ``"trace"`` (1-bit Otsu traced
            glyph paths), or ``"off"`` (trace full image as artwork).
        font_family: CSS font-family stack for ``--text-mode native``.
        remove_bg: Flood-fill and strip uniform corner background pixels before tracing
            so the output SVG has a transparent background.
    """
    if text_mode not in ("native", "trace", "off"):
        raise ValueError(f"Unsupported text_mode {text_mode!r}; expected 'native', 'trace', or 'off'.")
    if max_colors < 2:
        raise ValueError(f"max_colors must be >= 2, got {max_colors}.")

    src_path = Path(image_path).resolve()
    dst_path = Path(out_svg).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Input image not found: {src_path}")

    img_bgr, alpha = _load_image_bgra(src_path)
    height, width = img_bgr.shape[:2]
    ocr_bgr = _composite_over_white(img_bgr, alpha)

    # Stage 1: Optional lazy OCR
    detections: list[TextDetection] = []
    if text_mode in ("native", "trace"):
        detections = detect_text_regions(ocr_bgr)

    # Stage 2 & 3: Trace artwork and build typography inside a temporary workspace
    with tempfile.TemporaryDirectory(prefix="concept2mesh_svg_") as tmp_name:
        tmp_dir = Path(tmp_name)

        cleaned_bgr, cleaned_alpha = _prepare_artwork_image(
            img_bgr,
            alpha,
            detections,
            max_colors=max_colors,
            remove_bg=remove_bg,
        )

        artwork_png = tmp_dir / "artwork.png"
        artwork_svg = tmp_dir / "artwork.svg"
        cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
        if cleaned_alpha is not None:
            rgba = np.dstack([cleaned_rgb, cleaned_alpha])
            Image.fromarray(rgba, mode="RGBA").save(artwork_png)
        else:
            Image.fromarray(cleaned_rgb, mode="RGB").save(artwork_png)

        _run_vtracer_color(artwork_png, artwork_svg)
        artwork_root = ET.fromstring(artwork_svg.read_text(encoding="utf-8"))

        # Stage 4: Composite SVG with clean default namespace (no ns0: prefixes)
        ET.register_namespace("", SVG_NS)
        root = ET.Element(
            f"{{{SVG_NS}}}svg",
            {
                "version": "1.1",
                "width": str(width),
                "height": str(height),
                "viewBox": f"0 0 {width} {height}",
            },
        )

        artwork_group = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "artwork"})
        artwork_path_count = 0
        for child in list(artwork_root):
            local = _strip_ns(child.tag)
            if local in ("path", "g", "polygon", "polyline", "rect", "circle", "ellipse"):
                cloned = _clone_with_svg_ns(child)
                artwork_group.append(cloned)
                if local == "path":
                    artwork_path_count += 1
                else:
                    artwork_path_count += sum(
                        1 for node in cloned.iter() if _strip_ns(node.tag) == "path"
                    )

        typography_group = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "typography"})
        typography_element_count = 0

        if text_mode == "native":
            for det in detections:
                text_el = _build_native_text_element(det, font_family)
                typography_group.append(text_el)
                typography_element_count += 1
        elif text_mode == "trace":
            for idx, det in enumerate(detections):
                traced_group = _build_traced_text_group(
                    ocr_bgr, det, detections, tmp_dir, idx
                )
                if traced_group is not None:
                    typography_group.append(traced_group)
                    typography_element_count += sum(
                        1 for node in traced_group.iter() if _strip_ns(node.tag) == "path"
                    )

        ET.indent(root, space="  ")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tree = ET.ElementTree(root)
        tree.write(dst_path, encoding="utf-8", xml_declaration=True)

    return LogoSvgResult(
        svg_path=dst_path,
        image_size=(width, height),
        text_mode=text_mode,
        detections=detections,
        artwork_path_count=artwork_path_count,
        typography_element_count=typography_element_count,
    )
