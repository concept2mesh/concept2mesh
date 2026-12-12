"""Pydantic data models for ``scene_manifest.json``.

The manifest decouples computer vision (depth estimation, segmentation, vectorization)
from 3D assembly in headless Blender so humans or LLM agents can inspect, merge, or
tweak layer parameters deterministically without re-running CV models.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

LayerRole = Literal[
    "foreground_silhouette",
    "playable_terrain",
    "midground",
    "background",
]

SceneStyle = Literal["seamless", "diorama"]
EngineTarget = Literal["generic", "godot", "unity"]

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


class ImageSize(BaseModel):
    """Dimensions of the source concept art image in pixels."""

    width: int = Field(..., gt=0, description="Image width in pixels.")
    height: int = Field(..., gt=0, description="Image height in pixels.")


class SceneConfig(BaseModel):
    """Scene-wide 3D assembly and stylized shading configuration."""

    world_width_meters: float = Field(
        default=10.0,
        gt=0.0,
        description="Real-world width of the assembled 2.5D scene in meters.",
    )
    depth_span_meters: float = Field(
        default=8.0,
        ge=0.0,
        description="Total Z-depth span from closest foreground (0.0) to farthest background (1.0).",
    )
    roughness: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Principled BSDF roughness for stylized low-poly look.",
    )
    metallic: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Principled BSDF metallic factor.",
    )
    flat_shading: bool = Field(
        default=True,
        description="Use flat shading for crisp faceted low-poly surfaces.",
    )
    project_texture: bool = Field(
        default=True,
        description="Project source concept art onto front/back faces via planar UVs.",
    )
    frustum_scaling: bool = Field(
        default=True,
        description="Scale deeper layers by camera frustum ratio |y_i - cam_y| / d_ref to fill the 16:9 frame.",
    )
    style: SceneStyle = Field(
        default="seamless",
        description="Extrusion style preset: 'seamless' (thin parallax cards) or 'diorama' (chunky shadowbox slabs).",
    )
    engine: EngineTarget = Field(
        default="generic",
        description="Target game engine naming convention ('generic', 'godot', or 'unity').",
    )


class LayerSpec(BaseModel):
    """Geometry, placement, shading, and engine metadata for a single scene depth layer."""

    id: str = Field(..., min_length=1, description="Unique layer identifier.")
    svg_path: str = Field(
        ...,
        min_length=1,
        description="Path to the simplified vector SVG (relative to manifest directory or absolute).",
    )
    mask_path: str | None = Field(
        default=None,
        description="Optional path to the binary mask PNG used to generate this SVG.",
    )
    texture_path: str | None = Field(
        default=None,
        description=(
            "Path to the per-layer texture PNG (inpainted for deeper layers to remove "
            "foreground ghosting, or source_image_path for layer_00)."
        ),
    )
    mean_depth: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized depth in [0.0, 1.0] (0.0 = closest foreground, 1.0 = farthest background).",
    )
    z_offset: float = Field(
        ...,
        description="Placement offset along the scene depth axis in meters.",
    )
    extrude_depth: float = Field(
        default=0.35,
        ge=0.0,
        description="Total extrusion thickness of the layer in meters.",
    )
    bevel_width: float = Field(
        default=0.025,
        ge=0.0,
        description="Edge bevel width in meters.",
    )
    bevel_resolution: int = Field(
        default=1,
        ge=0,
        le=8,
        description="Bevel segment count (default 1 for a crisp faceted low-poly bevel).",
    )
    base_color_hex: str = Field(
        ...,
        description="Dominant sRGB hex color extracted from the original concept art (#RRGGBB).",
    )
    role: LayerRole = Field(
        ...,
        description="Semantic scene role exported as glTF custom property (extras).",
    )
    collider: bool = Field(
        default=False,
        description="Whether game engines should generate physics collision on import.",
    )
    vertex_count: int | None = Field(
        default=None,
        ge=0,
        description="Total polygon vertices in the simplified SVG.",
    )
    contour_count: int | None = Field(
        default=None,
        ge=0,
        description="Number of polygon contours in the simplified SVG.",
    )

    @field_validator("base_color_hex")
    @classmethod
    def _validate_hex_color(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized.startswith("#"):
            normalized = f"#{normalized}"
        if not _HEX_COLOR_RE.match(normalized):
            raise ValueError(f"base_color_hex must be a 6-digit hex color like #3A5F7D, got {value!r}")
        return normalized.upper()


class SceneManifest(BaseModel):
    """Top-level ``scene_manifest.json`` contract shared between CV and Blender stages."""

    schema_version: str = Field(default="1.0", description="Manifest schema version.")
    source_image_path: str | None = Field(
        default=None,
        description="Path to the original 2D concept art image (used for planar UV texture projection).",
    )
    source_image: str | None = Field(
        default=None,
        description="Legacy alias for source_image_path.",
    )
    image_size: ImageSize
    config: SceneConfig = Field(default_factory=SceneConfig)
    layers: list[LayerSpec] = Field(
        default_factory=list,
        description="Ordered list of depth layers (front to back).",
    )

    def to_json_file(self, path: str | Path) -> Path:
        """Validate and write this manifest to disk as pretty-printed JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_json_file(cls, path: str | Path) -> "SceneManifest":
        """Load and validate a manifest JSON file from disk."""
        in_path = Path(path)
        return cls.model_validate_json(in_path.read_text(encoding="utf-8"))
