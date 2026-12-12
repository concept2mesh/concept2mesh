"""Regression tests: Stage 2 must not depend on OpenCV's global RNG state.

``cv2.kmeans(..., KMEANS_PP_CENTERS)`` draws its initial centers from a process-global RNG.
Unless that RNG is re-seeded before each call, the layer partition (and the dominant hex colors
written to ``scene_manifest.json``) depends on how many k-means calls ran earlier in the process,
so identical inputs can give different masks. These tests perturb the global RNG between calls
and require bit-identical output, which is the property the paper's "deterministic" claim needs.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from concept2mesh.pipeline.segment import extract_dominant_hex, segment_depth_planes

# Distinct pre-seeds stand in for "a different number of earlier k-means calls in this process".
_PRE_SEEDS = tuple(range(12))


def _smooth_scene(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """Smooth diagonal depth ramp: near-uniform depth histogram has many near-tied k-means optima,
    which is exactly where initialization differences surface; bands also survive morphology."""
    h, w = 360, 640
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    depth = np.clip(0.65 * xs / (w - 1) + 0.35 * ys / (h - 1), 0.0, 1.0).astype(np.float32)
    rgb = np.stack([xs / w * 255, ys / h * 255, (1 - xs / w) * 255], axis=-1).astype(np.uint8)
    img_path = tmp_path / "scene.png"
    Image.fromarray(rgb).save(img_path)
    return img_path, depth


def _mask_signature(layers) -> tuple[str, ...]:
    return tuple(hashlib.sha256(np.ascontiguousarray(l.mask).tobytes()).hexdigest() for l in layers)


def test_depth_bucketing_ignores_global_rng_state(tmp_path: Path) -> None:
    img_path, depth = _smooth_scene(tmp_path)
    signatures = set()
    for seed in _PRE_SEEDS:
        cv2.setRNGSeed(seed)  # simulate arbitrary prior RNG consumption
        layers = segment_depth_planes(
            img_path, depth, tmp_path / f"run_{seed}", num_layers=5, method="kmeans", layer_dilation_px=0
        )
        signatures.add(_mask_signature(layers))
    assert len(signatures) == 1, f"layer masks depend on global RNG state ({len(signatures)} distinct outputs)"


def test_dominant_hex_ignores_global_rng_state() -> None:
    rng = np.random.default_rng(11)  # fixed: the fixture itself must be reproducible
    rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    mask = np.full((64, 64), 255, dtype=np.uint8)
    colors = set()
    for seed in _PRE_SEEDS:
        cv2.setRNGSeed(seed)
        colors.add(extract_dominant_hex(rgb, mask))
    assert len(colors) == 1, f"dominant hex depends on global RNG state: {sorted(colors)}"
