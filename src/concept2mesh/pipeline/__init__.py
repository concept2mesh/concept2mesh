"""2D concept art to 3D scene pipeline stages (depth -> segment -> vectorize -> Blender)."""

from concept2mesh.pipeline.depth import DepthResult, estimate_depth, normalize_depth
from concept2mesh.pipeline.inpaint import generate_inpainted_layer_textures
from concept2mesh.pipeline.prop_mesh import PropAssets, prepare_prop_assets
from concept2mesh.pipeline.segment import SegmentedLayer, extract_dominant_hex, segment_depth_planes
from concept2mesh.pipeline.vectorize import vectorize_layers, vectorize_mask_opencv

__all__ = [
    "DepthResult",
    "PropAssets",
    "SegmentedLayer",
    "estimate_depth",
    "extract_dominant_hex",
    "generate_inpainted_layer_textures",
    "normalize_depth",
    "prepare_prop_assets",
    "segment_depth_planes",
    "vectorize_layers",
    "vectorize_mask_opencv",
]
