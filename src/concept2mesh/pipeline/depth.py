"""Stage 1: Monocular depth estimation via Depth Anything V2 (PyTorch or ONNX).

Outputs a float32 ``depth_map.npy`` normalized to ``[0.0, 1.0]``
(``0.0`` = closest foreground, ``1.0`` = farthest background) and a grayscale
``depth_preview.png``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
DepthBackend = Literal["torch", "onnx"]

# In-process cache for loaded Hugging Face depth pipelines (avoids reloading weights on warm calls)
_TORCH_PIPELINE_CACHE: dict[tuple[str, str], object] = {}


@dataclass(slots=True)
class DepthResult:
    """Artifacts produced by Stage 1 depth estimation."""

    depth_map: np.ndarray
    depth_npy_path: Path
    preview_png_path: Path
    image_size: tuple[int, int]  # (width, height)


def normalize_depth(raw_depth: np.ndarray, *, invert: bool = True) -> np.ndarray:
    """Normalize a raw depth/disparity map to float32 ``[0.0, 1.0]``.

    Parameters
    ----------
    raw_depth:
        2D numeric array predicted by the depth model.
    invert:
        Depth Anything V2 predicts relative *disparity* where larger values
        correspond to closer objects. Setting ``invert=True`` maps closest
        foreground to ``0.0`` and farthest background to ``1.0``.
    """
    arr = np.asarray(raw_depth, dtype=np.float32)
    if arr.ndim != 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth map, got shape {arr.shape}")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    d_min = float(arr.min())
    d_max = float(arr.max())
    span = d_max - d_min
    if span < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)

    norm = (arr - d_min) / span
    if invert:
        norm = 1.0 - norm
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def _resolve_torch_device(device: str) -> str | int:
    import torch

    if device == "cpu":
        return "cpu"
    if device == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    if device == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        logger.warning("MPS requested but unavailable; falling back to CPU.")
        return "cpu"

    # auto
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _estimate_depth_torch(
    image: Image.Image,
    model_id: str,
    device: str = "auto",
) -> np.ndarray:
    try:
        import torch
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:
        raise ImportError(
            "PyTorch depth backend requires `torch` and `transformers`. "
            "Install them via `pip install torch transformers` or use `--depth-backend onnx`."
        ) from exc

    resolved_device = _resolve_torch_device(device)
    cache_key = (model_id, str(resolved_device))

    try:
        estimator = _TORCH_PIPELINE_CACHE.get(cache_key)
        if estimator is None:
            logger.info("Loading depth model %s on device=%s", model_id, resolved_device)
            estimator = hf_pipeline(
                task="depth-estimation",
                model=model_id,
                device=resolved_device,
            )
            _TORCH_PIPELINE_CACHE[cache_key] = estimator
        output = estimator(image)  # type: ignore[operator]
    except Exception as exc:
        if resolved_device != "cpu":
            logger.warning(
                "Depth estimation on %s failed (%s); falling back to CPU.",
                resolved_device,
                exc,
            )
            cpu_key = (model_id, "cpu")
            estimator = _TORCH_PIPELINE_CACHE.get(cpu_key)
            if estimator is None:
                estimator = hf_pipeline(
                    task="depth-estimation",
                    model=model_id,
                    device="cpu",
                )
                _TORCH_PIPELINE_CACHE[cpu_key] = estimator
            output = estimator(image)  # type: ignore[operator]
        else:
            raise

    predicted = output.get("predicted_depth")
    if predicted is not None:
        if isinstance(predicted, torch.Tensor):
            raw = predicted.detach().cpu().float().numpy()
        else:
            raw = np.asarray(predicted, dtype=np.float32)
    else:
        raw = np.asarray(output["depth"], dtype=np.float32)

    return np.squeeze(raw).astype(np.float32)


def _estimate_depth_onnx(
    image: Image.Image,
    onnx_model_path: str | Path,
    device: str = "auto",
) -> np.ndarray:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "ONNX depth backend requires `onnxruntime`. "
            "Install it via `pip install onnxruntime`."
        ) from exc

    model_file = Path(onnx_model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"ONNX depth model not found: {model_file}")

    available = ort.get_available_providers()
    providers: list[str]
    if device == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        preferred = [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]
        providers = [p for p in preferred if p in available] or ["CPUExecutionProvider"]

    session = ort.InferenceSession(str(model_file), providers=providers)
    inp = session.get_inputs()[0]
    shape = inp.shape

    # Determine expected spatial input dimensions (default 518x518 for Depth Anything V2)
    target_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0 else 518
    target_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) and shape[3] > 0 else 518

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    # Standard ImageNet normalization expected by Depth Anything V2 ONNX exports
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = ((resized - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)

    outputs = session.run(None, {inp.name: tensor})
    return np.squeeze(np.asarray(outputs[0], dtype=np.float32))


def estimate_depth(
    image_path: str | Path,
    out_dir: str | Path,
    *,
    model_id: str = DEFAULT_DEPTH_MODEL,
    backend: DepthBackend = "torch",
    onnx_model_path: str | Path | None = None,
    device: str = "auto",
    invert_depth: bool = True,
) -> DepthResult:
    """Run Stage 1 depth estimation and write ``depth_map.npy`` and ``depth_preview.png``.

    Parameters
    ----------
    image_path:
        Path to the input 2D concept art image.
    out_dir:
        Output directory where ``depth_map.npy`` and ``depth_preview.png`` are written.
    model_id:
        Hugging Face model ID for the PyTorch backend.
    backend:
        ``"torch"`` (default) or ``"onnx"``.
    onnx_model_path:
        Local path to an exported Depth Anything V2 ``.onnx`` model (required if ``backend="onnx"``).
    device:
        ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"mps"``.
    invert_depth:
        Invert relative disparity so ``0.0`` = closest foreground and ``1.0`` = farthest background.
    """
    src_path = Path(image_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Input image not found: {src_path}")

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src_path) as img:
        rgb_image = img.convert("RGB")
        width, height = rgb_image.size

    if backend == "torch":
        raw_depth = _estimate_depth_torch(rgb_image, model_id=model_id, device=device)
    elif backend == "onnx":
        if onnx_model_path is None:
            raise ValueError("`onnx_model_path` must be provided when backend='onnx'.")
        raw_depth = _estimate_depth_onnx(rgb_image, onnx_model_path=onnx_model_path, device=device)
    else:
        raise ValueError(f"Unsupported depth backend: {backend!r}")

    if raw_depth.shape != (height, width):
        raw_depth = cv2.resize(raw_depth, (width, height), interpolation=cv2.INTER_LINEAR)

    depth_map = normalize_depth(raw_depth, invert=invert_depth)

    depth_npy_path = output_dir / "depth_map.npy"
    np.save(depth_npy_path, depth_map)

    preview_u8 = np.clip(np.round(depth_map * 255.0), 0, 255).astype(np.uint8)
    preview_png_path = output_dir / "depth_preview.png"
    Image.fromarray(preview_u8, mode="L").save(preview_png_path)

    return DepthResult(
        depth_map=depth_map,
        depth_npy_path=depth_npy_path,
        preview_png_path=preview_png_path,
        image_size=(width, height),
    )
