"""Per-layer occlusion inpainting to eliminate foreground ghosting on deeper layers.

When deeper depth layers are slightly dilated behind closer silhouettes so panning
does not expose hairline gaps, planar UV projection from the unmodified source image
would sample foreground pixels onto the background layer.

For each layer ``i > 0``, this module builds an ``occluder_mask`` equal to the union
of all closer layers (``0 .. i-1``), dilates it to sweep up anti-aliased edges, and
inpaints those occluded pixels via OpenCV Telea inpainting so deeper layers sample
clean surrounding terrain/sky/mountain colors instead.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from concept2mesh.pipeline.segment import SegmentedLayer

logger = logging.getLogger(__name__)


def generate_inpainted_layer_textures(
    source_image_path: str | Path,
    layers: list[SegmentedLayer],
    out_dir: str | Path,
    *,
    occluder_dilation_px: int = 7,
    inpaint_radius: int = 7,
) -> dict[str, str]:
    """Generate per-layer cleaned textures and return a mapping ``layer.id -> texture_path``.

    - Layer 0 (closest foreground) maps directly to ``source_image_path`` (nothing occludes it).
    - Each deeper layer ``i > 0`` saves an inpainted PNG to
      ``out_dir/textures/layer_{i:02d}_inpainted.png`` and returns its manifest-relative
      POSIX path (``textures/layer_{i:02d}_inpainted.png``).
    """
    src_path = Path(source_image_path).resolve()
    bgr_img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise FileNotFoundError(f"Could not read source image for inpainting: {src_path}")

    height, width = bgr_img.shape[:2]
    output_dir = Path(out_dir)
    textures_dir = output_dir / "textures"
    textures_dir.mkdir(parents=True, exist_ok=True)

    dilate_k = max(3, 2 * occluder_dilation_px + 1)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))

    occluder_union = np.zeros((height, width), dtype=np.uint8)
    texture_paths: dict[str, str] = {}

    for idx, layer in enumerate(layers):
        if idx == 0:
            texture_paths[layer.id] = src_path.as_posix()
        else:
            if np.any(occluder_union > 0):
                occluder_mask = cv2.dilate(occluder_union, dilate_kernel, iterations=1)
                inpainted = cv2.inpaint(
                    bgr_img,
                    occluder_mask,
                    inpaintRadius=float(inpaint_radius),
                    flags=cv2.INPAINT_TELEA,
                )
            else:
                inpainted = bgr_img

            tex_file = textures_dir / f"layer_{idx:02d}_inpainted.png"
            cv2.imwrite(str(tex_file), inpainted)
            texture_paths[layer.id] = tex_file.relative_to(output_dir).as_posix()

        # Accumulate this layer's exact un-dilated silhouette into closer occluders
        # for all deeper layers (idx + 1 .. N - 1).
        base_mask = layer.raw_mask if layer.raw_mask is not None else layer.mask
        if base_mask.shape != (height, width):
            base_mask = cv2.resize(base_mask, (width, height), interpolation=cv2.INTER_NEAREST)
        occluder_union = np.where(base_mask > 0, 255, occluder_union).astype(np.uint8)

    logger.info(
        "Generated %d inpainted layer texture(s) in %s",
        max(0, len(layers) - 1),
        textures_dir,
    )
    return texture_paths
