"""Stage 3: Binary mask vectorization to low-vertex SVG + ``scene_manifest.json``.

Converts cleaned binary masks into closed, low-poly polygon SVGs using either:
- ``opencv`` (default): ``cv2.findContours`` (with hole hierarchy) + ``cv2.approxPolyDP``
- ``vtracer`` (optional): ``vtracer.convert_image_to_svg_py`` in ``polygon`` mode

Then emits a Pydantic-validated ``scene_manifest.json`` ready for Stage 4 headless Blender
assembly or interactive editing by a human / AI agent.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from concept2mesh.pipeline.inpaint import generate_inpainted_layer_textures
from concept2mesh.pipeline.segment import SegmentedLayer
from concept2mesh.schema import (
    EngineTarget,
    ImageSize,
    LayerRole,
    LayerSpec,
    SceneConfig,
    SceneManifest,
    SceneStyle,
)

logger = logging.getLogger(__name__)

TracerMode = Literal["opencv", "vtracer"]

# Role-based default 3D extrusion thicknesses (meters) and bevel widths (meters) per style preset
_STYLE_GEOMETRY_DEFAULTS: dict[SceneStyle, dict[LayerRole, tuple[float, float]]] = {
    "seamless": {
        "foreground_silhouette": (0.03, 0.0),
        "playable_terrain": (0.05, 0.0),
        "midground": (0.04, 0.0),
        "background": (0.02, 0.0),
    },
    "diorama": {
        "foreground_silhouette": (0.15, 0.012),
        "playable_terrain": (0.35, 0.020),
        "midground": (0.25, 0.015),
        "background": (0.05, 0.0),
    },
}


def _contour_to_subpath(approx: np.ndarray) -> str:
    pts = approx.reshape(-1, 2)
    if len(pts) < 3:
        return ""
    segments = [f"M {pts[0][0]},{pts[0][1]}"]
    for x, y in pts[1:]:
        segments.append(f"L {x},{y}")
    segments.append("Z")
    return " ".join(segments)


def vectorize_mask_opencv(
    mask: np.ndarray,
    width: int,
    height: int,
    fill_hex: str,
    *,
    epsilon: float = 0.002,
    min_contour_area: float = 16.0,
) -> tuple[str, int, int]:
    """Convert a binary uint8 mask to a clean, closed, low-vertex SVG string.

    Uses ``cv2.RETR_CCOMP`` so exterior silhouettes and interior holes (such as arches
    or foreground framing cutouts) are grouped into compound ``fill-rule="evenodd"`` paths.

    Returns ``(svg_xml, total_vertices, total_contours)``.
    """
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    path_elements: list[str] = []
    total_vertices = 0
    total_contours = 0

    if contours and hierarchy is not None:
        hier = hierarchy[0]
        # Outer contours have parent == -1 in RETR_CCOMP
        for idx, contour in enumerate(contours):
            if hier[idx][3] != -1:
                continue
            if cv2.contourArea(contour) < min_contour_area:
                continue

            peri = cv2.arcLength(contour, closed=True)
            approx = cv2.approxPolyDP(contour, max(0.5, epsilon * peri), closed=True)
            if len(approx) < 3:
                continue

            subpaths = [_contour_to_subpath(approx)]
            total_vertices += len(approx)
            total_contours += 1

            # Collect direct hole children for this outer contour
            child_idx = int(hier[idx][2])
            while child_idx != -1:
                hole = contours[child_idx]
                if cv2.contourArea(hole) >= min_contour_area:
                    hole_peri = cv2.arcLength(hole, closed=True)
                    hole_approx = cv2.approxPolyDP(
                        hole, max(0.5, epsilon * hole_peri), closed=True
                    )
                    if len(hole_approx) >= 3:
                        subpaths.append(_contour_to_subpath(hole_approx))
                        total_vertices += len(hole_approx)
                        total_contours += 1
                child_idx = int(hier[child_idx][0])

            d_attr = " ".join(sp for sp in subpaths if sp)
            if d_attr:
                path_elements.append(
                    f'  <path d="{d_attr}" fill="{fill_hex}" fill-rule="evenodd" stroke="none" />'
                )

    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width}px" height="{height}px" '
            f'viewBox="0 0 {width} {height}">'
        ),
        *path_elements,
        "</svg>",
        "",
    ]
    return "\n".join(svg_lines), total_vertices, total_contours


def _vectorize_mask_vtracer(
    mask_path: Path,
    svg_path: Path,
    width: int,
    height: int,
    fill_hex: str,
    *,
    epsilon: float = 0.005,
) -> tuple[int, int]:
    """Vectorize a binary mask PNG using ``vtracer`` in ``polygon`` mode."""
    try:
        import vtracer
    except ImportError as exc:
        raise ImportError(
            "Tracer mode `vtracer` requires the `vtracer` package. "
            "Install it via `pip install vtracer` or use `--tracer opencv`."
        ) from exc

    # Map epsilon (~0.001..0.02) to vtracer's filter_speckle
    filter_speckle = max(2, int(round(epsilon * 1200)))

    # vtracer traces dark foreground on light background in binary/bw mode,
    # whereas our saved binary masks use 255 (white) for foreground on 0 (black).
    mask_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_u8 is None:
        raise FileNotFoundError(f"Could not read binary mask: {mask_path}")
    inverted_u8 = np.where(mask_u8 > 0, 0, 255).astype(np.uint8)
    tmp_mask_path = svg_path.with_suffix(".vtracer_tmp.png")
    cv2.imwrite(str(tmp_mask_path), inverted_u8)

    try:
        if hasattr(vtracer, "convert_file") and hasattr(vtracer, "Config"):
            # vtracer >= 1.0 API
            cfg = vtracer.Config.bw()
            cfg.mode = "polygon"
            cfg.filter_speckle = filter_speckle
            cfg.corner_threshold = 60
            cfg.length_threshold = 4.0
            cfg.splice_threshold = 45
            cfg.path_precision = 2
            vtracer.convert_file(str(tmp_mask_path), str(svg_path), cfg)
        elif hasattr(vtracer, "convert_image_to_svg_py"):
            # Legacy vtracer 0.6.x API
            vtracer.convert_image_to_svg_py(
                str(tmp_mask_path),
                str(svg_path),
                colormode="binary",
                hierarchical="stacked",
                mode="polygon",
                filter_speckle=filter_speckle,
                corner_threshold=60,
                length_threshold=4.0,
                splice_threshold=45,
                path_precision=2,
            )
        else:
            raise RuntimeError("Unsupported vtracer version: missing convert_file / convert_image_to_svg_py")
    finally:
        tmp_mask_path.unlink(missing_ok=True)

    # Normalize SVG root viewBox and fill color for consistency with OpenCV SVGs
    tree = ET.parse(svg_path)
    root = tree.getroot()
    if "viewBox" not in root.attrib:
        root.attrib["viewBox"] = f"0 0 {width} {height}"
    root.attrib["width"] = f"{width}px"
    root.attrib["height"] = f"{height}px"

    contour_count = 0
    vertex_count = 0
    for elem in root.iter():
        if elem.tag.endswith("path"):
            elem.attrib["fill"] = fill_hex
            contour_count += 1
            d_str = elem.attrib.get("d", "")
            # Approximate vertex count from coordinate command tokens
            vertex_count += d_str.count("L") + d_str.count("l") + d_str.count("M")

    tree.write(svg_path, encoding="utf-8", xml_declaration=True)
    return vertex_count, contour_count


def vectorize_layers(
    layers: list[SegmentedLayer],
    image_size: tuple[int, int],
    out_dir: str | Path,
    *,
    source_image: str | Path | None = None,
    epsilon: float = 0.002,
    tracer: TracerMode = "opencv",
    world_width_meters: float = 10.0,
    depth_span_meters: float = 8.0,
    bevel_resolution: int = 1,
    min_layer_gap_meters: float = 0.25,
    project_texture: bool = True,
    frustum_scaling: bool = True,
    style: SceneStyle = "seamless",
    engine: EngineTarget = "generic",
    inpaint_occlusions: bool = True,
) -> tuple[SceneManifest, Path]:
    """Vectorize all segmented layers to SVGs and emit ``scene_manifest.json``.

    Parameters
    ----------
    layers:
        Ordered front-to-back list of ``SegmentedLayer`` objects from Stage 2.
    image_size:
        ``(width, height)`` of the source image in pixels.
    out_dir:
        Root output directory; SVGs are saved to ``out_dir/svgs/`` and manifest to
        ``out_dir/scene_manifest.json``.
    source_image:
        Optional original image path stored in manifest metadata.
    epsilon:
        Contour approximation factor (fraction of contour perimeter for ``approxPolyDP``).
    tracer:
        ``"opencv"`` (default) or ``"vtracer"``.
    world_width_meters:
        Assembled 3D scene width in meters.
    depth_span_meters:
        Total depth offset span between normalized depth 0.0 and 1.0 in meters.
    bevel_resolution:
        Curve bevel segment count (default ``1`` for faceted low-poly bevels).
    """
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}")

    if style not in _STYLE_GEOMETRY_DEFAULTS:
        raise ValueError(f"Unsupported style: {style!r}. Choose 'seamless' or 'diorama'.")

    output_dir = Path(out_dir)
    svgs_dir = output_dir / "svgs"
    svgs_dir.mkdir(parents=True, exist_ok=True)

    width, height = image_size
    role_defaults = _STYLE_GEOMETRY_DEFAULTS[style]

    texture_paths: dict[str, str] = {}
    if project_texture and source_image is not None and Path(source_image).is_file():
        if inpaint_occlusions and len(layers) > 1:
            texture_paths = generate_inpainted_layer_textures(
                source_image,
                layers,
                output_dir,
            )
        else:
            src_posix = Path(source_image).resolve().as_posix()
            texture_paths = {layer.id: src_posix for layer in layers}

    layer_specs: list[LayerSpec] = []

    for layer in layers:
        svg_path = svgs_dir / f"{layer.id}.svg"
        if tracer == "opencv":
            svg_xml, vertex_count, contour_count = vectorize_mask_opencv(
                layer.mask,
                width=width,
                height=height,
                fill_hex=layer.base_color_hex,
                epsilon=epsilon,
            )
            if contour_count == 0:
                logger.warning("Skipping layer %s: no valid contours after simplification.", layer.id)
                continue
            svg_path.write_text(svg_xml, encoding="utf-8")
        elif tracer == "vtracer":
            vertex_count, contour_count = _vectorize_mask_vtracer(
                layer.mask_path,
                svg_path,
                width=width,
                height=height,
                fill_hex=layer.base_color_hex,
                epsilon=epsilon,
            )
            if contour_count == 0:
                logger.warning("Skipping layer %s: vtracer produced no paths.", layer.id)
                continue
        else:
            raise ValueError(f"Unsupported tracer: {tracer!r}")

        extrude_depth, bevel_width = role_defaults.get(layer.role, (0.04, 0.0))

        rel_svg = svg_path.relative_to(output_dir).as_posix()
        rel_mask: str | None = None
        try:
            rel_mask = layer.mask_path.relative_to(output_dir).as_posix()
        except ValueError:
            rel_mask = layer.mask_path.as_posix()

        layer_specs.append(
            LayerSpec(
                id=layer.id,
                svg_path=rel_svg,
                mask_path=rel_mask,
                texture_path=texture_paths.get(layer.id),
                mean_depth=layer.mean_depth,
                z_offset=0.0,
                extrude_depth=extrude_depth,
                bevel_width=bevel_width,
                bevel_resolution=bevel_resolution,
                base_color_hex=layer.base_color_hex,
                role=layer.role,
                collider=layer.collider,
                vertex_count=vertex_count,
                contour_count=contour_count,
            )
        )

    # Compute normalized parallax Z-offsets across active [min_depth, max_depth] -> [0, depth_span]
    # and enforce minimum non-overlapping clearance between consecutive layers.
    if layer_specs:
        min_d = min(spec.mean_depth for spec in layer_specs)
        max_d = max(spec.mean_depth for spec in layer_specs)
        d_span = max_d - min_d
        n_specs = len(layer_specs)

        for idx, spec in enumerate(layer_specs):
            if n_specs == 1:
                raw_z = 0.0
            elif d_span > 1e-4:
                raw_z = ((spec.mean_depth - min_d) / d_span) * depth_span_meters
            else:
                raw_z = (idx / (n_specs - 1)) * depth_span_meters

            if idx > 0:
                prev = layer_specs[idx - 1]
                min_allowed_z = (
                    prev.z_offset
                    + 0.5 * (prev.extrude_depth + spec.extrude_depth)
                    + prev.bevel_width
                    + spec.bevel_width
                    + min_layer_gap_meters
                )
                raw_z = max(raw_z, min_allowed_z)

            spec.z_offset = round(raw_z, 4)

    src_str = Path(source_image).resolve().as_posix() if source_image is not None else None
    manifest = SceneManifest(
        source_image_path=src_str,
        source_image=src_str,
        image_size=ImageSize(width=width, height=height),
        config=SceneConfig(
            world_width_meters=world_width_meters,
            depth_span_meters=depth_span_meters,
            project_texture=project_texture,
            frustum_scaling=frustum_scaling,
            style=style,
            engine=engine,
        ),
        layers=layer_specs,
    )

    manifest_path = output_dir / "scene_manifest.json"
    manifest.to_json_file(manifest_path)
    logger.info("Wrote scene manifest with %d layers to %s", len(layer_specs), manifest_path)
    return manifest, manifest_path
