"""Stage 2: Depth-plane segmentation and mask cleanup.

Segments a normalized ``[0.0, 1.0]`` depth map into ``N`` discrete depth planes
(foreground silhouette, playable terrain, midground, background) using quantile
slicing or 1D k-means clustering, cleans masks with morphological open/close
operations, extracts dominant hex colors, and provides a modular hook for
optional SAM 2 mask refinement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from concept2mesh.schema import LayerRole

logger = logging.getLogger(__name__)

SegmentMethod = Literal["quantile", "kmeans"]

# Fixed seed re-applied before every k-means call. cv2.kmeans(KMEANS_PP_CENTERS) draws its initial
# centers from OpenCV's process-global RNG; without a reset, identical inputs give different layer
# partitions depending on how many k-means calls ran earlier in the same process.
_KMEANS_SEED = 20240


def _seeded_kmeans(data: np.ndarray, k: int, criteria: tuple, attempts: int):
    """``cv2.kmeans`` with k-means++ centers and a pinned global RNG (reproducible across calls)."""
    cv2.setRNGSeed(_KMEANS_SEED)
    return cv2.kmeans(data, k, None, criteria, attempts=attempts, flags=cv2.KMEANS_PP_CENTERS)


@dataclass(slots=True)
class SegmentedLayer:
    """Intermediate representation of a segmented depth layer."""

    index: int
    id: str
    role: LayerRole
    collider: bool
    mask: np.ndarray  # uint8 binary mask with values {0, 255}
    mask_path: Path
    mean_depth: float
    median_depth: float
    base_color_hex: str
    pixel_count: int
    raw_mask: np.ndarray | None = None  # original un-dilated mask for occlusion inpainting


def assign_layer_role(rank: int, total_layers: int) -> tuple[LayerRole, bool]:
    """Map front-to-back layer rank to semantic ``(role, collider)``.

    Conventions:
    - 1 layer: ``playable_terrain`` (collider=True)
    - 2 layers: [``playable_terrain`` (True), ``background`` (False)]
    - 3 layers: [``foreground_silhouette`` (False), ``playable_terrain`` (True), ``background`` (False)]
    - 4+ layers: rank 0 = ``foreground_silhouette`` (False), rank 1 = ``playable_terrain`` (True),
      last rank = ``background`` (False), interior ranks = ``midground`` (False).
    """
    if total_layers <= 1:
        return "playable_terrain", True
    if total_layers == 2:
        if rank == 0:
            return "playable_terrain", True
        return "background", False
    if rank == 0:
        return "foreground_silhouette", False
    if rank == 1:
        return "playable_terrain", True
    if rank == total_layers - 1:
        return "background", False
    return "midground", False


def extract_dominant_hex(
    rgb_image: np.ndarray,
    mask: np.ndarray,
    *,
    k: int = 3,
    max_samples: int = 4096,
) -> str:
    """Extract the dominant sRGB hex color from ``rgb_image`` inside ``mask > 0``."""
    pixels = rgb_image[mask > 0]
    if pixels.size == 0:
        return "#808080"

    if len(pixels) < k * 4:
        med = np.median(pixels, axis=0)
        r, g, b = (int(np.clip(round(c), 0, 255)) for c in med[:3])
        return f"#{r:02X}{g:02X}{b:02X}"

    if len(pixels) > max_samples:
        step = max(1, len(pixels) // max_samples)
        sample = pixels[::step][:max_samples]
    else:
        sample = pixels

    data = sample[:, :3].astype(np.float32)
    unique_count = len(np.unique(sample[:, :3], axis=0))
    clusters = max(1, min(k, unique_count))

    if clusters == 1:
        color = data[0]
    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = _seeded_kmeans(data, clusters, criteria, attempts=3)
        counts = np.bincount(labels.ravel(), minlength=clusters)
        dominant_idx = int(np.argmax(counts))
        color = centers[dominant_idx]

    r, g, b = (int(np.clip(round(c), 0, 255)) for c in color[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def _clean_binary_mask(
    mask_u8: np.ndarray,
    kernel_size: int,
    min_component_area: int,
) -> np.ndarray:
    """Remove speckle noise and tiny fragments using morphological open/close."""
    cleaned = mask_u8.copy()
    if kernel_size >= 3:
        k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    if min_component_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        filtered = np.zeros_like(cleaned)
        for label_id in range(1, num_labels):
            if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_component_area:
                filtered[labels == label_id] = 255
        cleaned = filtered

    return cleaned


def _bucket_depth_labels(
    depth_map: np.ndarray,
    num_layers: int,
    method: SegmentMethod,
) -> tuple[np.ndarray, int]:
    """Assign each pixel to a discrete depth bucket index ``0..K-1`` (ordered front-to-back)."""
    flat = depth_map.astype(np.float32).ravel()
    unique_vals = np.unique(np.round(flat, 4))
    effective_k = max(1, min(num_layers, len(unique_vals)))

    if effective_k == 1:
        return np.zeros(depth_map.shape, dtype=np.int32), 1

    use_kmeans = method == "kmeans"
    if method == "quantile":
        quantiles = np.linspace(0.0, 1.0, effective_k + 1)
        edges = np.quantile(flat, quantiles)
        # If flat depth plateaus collapse any bin boundary (including endpoints),
        # fall back to 1D k-means so distinct discrete depth planes stay separated.
        if len(np.unique(edges)) < effective_k + 1:
            use_kmeans = True
        else:
            interior = edges[1:-1]
            label_map = np.digitize(depth_map, interior, right=False).astype(np.int32)
            return label_map, effective_k

    if use_kmeans:
        max_fit = 50_000
        if flat.size > max_fit:
            stride = max(1, flat.size // max_fit)
            fit_data = flat[::stride][:max_fit].reshape(-1, 1)
        else:
            fit_data = flat.reshape(-1, 1)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
        _, _, centers = _seeded_kmeans(fit_data, effective_k, criteria, attempts=5)
        sorted_centers = np.sort(centers.ravel())
        # Assign every pixel to its nearest sorted depth center
        dists = np.abs(depth_map[..., None] - sorted_centers[None, None, :])
        label_map = np.argmin(dists, axis=-1).astype(np.int32)
        return label_map, effective_k

    raise ValueError(f"Unsupported segmentation method: {method!r}")


def refine_masks_with_sam2(
    rgb_image: np.ndarray,
    raw_masks: list[np.ndarray],
    *,
    model_id: str = "facebook/sam2-hiera-tiny",
) -> list[np.ndarray]:
    """Optional SAM 2 mask refinement hook using depth-plane bounding boxes as prompts.

    Kept decoupled from Stage 3 so ``--use-sam2`` drops cleanly into the pipeline
    without changing downstream SVG vectorization or manifest generation.
    """
    try:
        import torch
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise ImportError(
            "SAM 2 refinement requested (`--use-sam2`), but the `sam2` package is not installed. "
            "Install it via `pip install concept2mesh[sam2]` or omit `--use-sam2` to use "
            "lightweight depth-quantile segmentation."
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = SAM2ImagePredictor.from_pretrained(model_id, device=device)
    predictor.set_image(rgb_image)

    refined: list[np.ndarray] = []
    for mask in raw_masks:
        ys, xs = np.nonzero(mask > 0)
        if xs.size == 0:
            refined.append(mask)
            continue
        box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
        pred_masks, scores, _ = predictor.predict(box=box[None, :], multimask_output=True)
        best_idx = int(np.argmax(scores))
        best_mask = (pred_masks[best_idx] > 0.5).astype(np.uint8) * 255
        refined.append(best_mask)
    return refined


def _ground_mask_to_bottom(mask_u8: np.ndarray, *, min_row_ratio: float = 0.20) -> np.ndarray:
    """Extend a terrain/midground binary mask downward to the bottom edge of the frame.

    For each column containing mask pixels below ``min_row_ratio * height``, fills from
    the lowest occupied row down to the bottom edge so foreground occlusions do not
    leave floating gaps beneath terrain when the parallax camera pans.
    """
    grounded = mask_u8.copy()
    height, _width = grounded.shape
    min_row = int(round(height * min_row_ratio))

    has_fg = np.any(grounded > 0, axis=0)
    if not np.any(has_fg):
        return grounded

    # Find bottommost active row per column
    rev_idx = np.argmax(grounded[::-1, :] > 0, axis=0)
    bottom_rows = (height - 1) - rev_idx

    for col in np.flatnonzero(has_fg):
        y_bot = int(bottom_rows[col])
        if y_bot >= min_row:
            grounded[y_bot:, col] = 255
    return grounded


def _dilate_mask(mask_u8: np.ndarray, radius_px: int) -> np.ndarray:
    """Slightly expand a binary mask outward so deeper layers tuck behind closer silhouettes."""
    if radius_px <= 0:
        return mask_u8
    k = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask_u8, kernel, iterations=1)


def segment_depth_planes(
    image_path: str | Path,
    depth_map: np.ndarray,
    out_dir: str | Path,
    *,
    num_layers: int = 5,
    method: SegmentMethod = "kmeans",
    morph_kernel_size: int | None = None,
    min_area_ratio: float = 0.002,
    layer_dilation_px: int = 4,
    ground_layers: bool = False,
    use_sam2: bool = False,
    sam2_model_id: str = "facebook/sam2-hiera-tiny",
) -> list[SegmentedLayer]:
    """Segment an image into ordered, cleaned binary depth-plane masks.

    Parameters
    ----------
    image_path:
        Original RGB concept art path (used for dominant color extraction and optional SAM 2).
    depth_map:
        Float32 2D depth map normalized to ``[0.0, 1.0]`` (0 = closest, 1 = farthest).
    out_dir:
        Output directory; binary masks are written under ``out_dir/masks/``.
    num_layers:
        Desired number of depth planes (default 5).
    method:
        ``"kmeans"`` (default, separates natural depth discontinuities) or ``"quantile"``.
    morph_kernel_size:
        Odd kernel size for morphological open/close cleanup. Auto-scaled from image size if None.
    min_area_ratio:
        Minimum connected-component area as a fraction of total image pixels.
    use_sam2:
        If True, refine depth-bucket masks with SAM 2.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")

    src_path = Path(image_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Input image not found: {src_path}")

    with Image.open(src_path) as img:
        rgb_image = np.asarray(img.convert("RGB"), dtype=np.uint8)

    height, width = rgb_image.shape[:2]
    depth = np.asarray(depth_map, dtype=np.float32)
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)

    if morph_kernel_size is None:
        auto_k = max(3, int(round(min(height, width) * 0.008)))
        morph_kernel_size = auto_k if auto_k % 2 == 1 else auto_k + 1

    min_component_area = max(16, int(round(height * width * min_area_ratio)))

    label_map, bucket_count = _bucket_depth_labels(depth, num_layers=num_layers, method=method)

    raw_masks: list[np.ndarray] = []
    for bucket_idx in range(bucket_count):
        binary = np.where(label_map == bucket_idx, 255, 0).astype(np.uint8)
        cleaned = _clean_binary_mask(
            binary,
            kernel_size=morph_kernel_size,
            min_component_area=min_component_area,
        )
        if int(np.count_nonzero(cleaned)) > 0:
            raw_masks.append(cleaned)

    if use_sam2 and raw_masks:
        raw_masks = refine_masks_with_sam2(rgb_image, raw_masks, model_id=sam2_model_id)
        raw_masks = [
            _clean_binary_mask(m, kernel_size=morph_kernel_size, min_component_area=min_component_area)
            for m in raw_masks
            if int(np.count_nonzero(m)) > 0
        ]

    # Sort front-to-back by median depth so layer ranks are deterministic
    layer_records: list[tuple[float, float, np.ndarray]] = []
    for mask in raw_masks:
        vals = depth[mask > 0]
        if vals.size == 0:
            continue
        med_d = float(np.median(vals))
        mean_d = float(np.mean(vals))
        layer_records.append((med_d, mean_d, mask))

    layer_records.sort(key=lambda item: item[0])

    masks_dir = Path(out_dir) / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    total = len(layer_records)
    layers: list[SegmentedLayer] = []
    for rank, (med_d, mean_d, mask) in enumerate(layer_records):
        role, collider = assign_layer_role(rank, total)
        layer_id = f"layer_{rank:02d}_{role}"
        hex_color = extract_dominant_hex(rgb_image, mask)

        out_mask = mask
        if rank > 0 and layer_dilation_px > 0:
            out_mask = _dilate_mask(out_mask, layer_dilation_px)
        if ground_layers and role in ("playable_terrain", "midground"):
            out_mask = _ground_mask_to_bottom(out_mask)

        mask_path = masks_dir / f"{layer_id}.png"
        Image.fromarray(out_mask, mode="L").save(mask_path)

        layers.append(
            SegmentedLayer(
                index=rank,
                id=layer_id,
                role=role,
                collider=collider,
                mask=out_mask,
                mask_path=mask_path,
                mean_depth=round(float(np.clip(med_d, 0.0, 1.0)), 4),
                median_depth=round(float(np.clip(med_d, 0.0, 1.0)), 4),
                base_color_hex=hex_color,
                pixel_count=int(np.count_nonzero(out_mask)),
                raw_mask=mask,
            )
        )

    logger.info("Segmented %d non-empty depth layers into %s", len(layers), masks_dir)
    return layers
