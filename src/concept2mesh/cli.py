"""Typer CLI entry point for ``concept2mesh`` (``scene``, ``build``, ``optimize``, ``svg``, ``prop``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from pydantic import ValidationError

from concept2mesh import __version__
from concept2mesh.blender_utils import (
    BlenderExecutionError,
    BlenderNotFoundError,
    run_blender_script,
)
from concept2mesh.optimize import BLENDER_RETOPO_SCRIPT
from concept2mesh.pipeline.depth import DEFAULT_DEPTH_MODEL, estimate_depth
from concept2mesh.pipeline.logo_svg import (
    DEFAULT_FONT_FAMILY,
    convert_image_to_hybrid_svg,
)
from concept2mesh.pipeline.prop_mesh import prepare_prop_assets
from concept2mesh.pipeline.segment import segment_depth_planes
from concept2mesh.pipeline.vectorize import vectorize_layers
from concept2mesh.schema import SceneManifest

BLENDER_SCENE_SCRIPT = Path(__file__).resolve().parent / "pipeline" / "blender_scene.py"
BLENDER_PROP_SCRIPT = Path(__file__).resolve().parent / "pipeline" / "blender_prop.py"

app = typer.Typer(
    name="concept2mesh",
    help=(
        "Local-first CLI tool that converts 2D concept art into clean, low-poly 3D scenes "
        "(.glb / .blend) and optimizes high-poly 3D meshes to strict triangle budgets using "
        "headless Blender."
    ),
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"concept2mesh {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show concept2mesh version and exit.",
    ),
) -> None:
    """concept2mesh CLI."""


def _extract_blender_summary(stdout: str) -> dict[str, object] | None:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("[concept2mesh] "):
            payload = stripped[len("[concept2mesh] ") :].strip()
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return None


def _fail(message: str) -> None:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


@app.command()
def scene(
    image_path: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to the input 2D concept art image (.png, .jpg, .webp).",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="Output directory for depth map, masks, SVGs, scene_manifest.json, and 3D exports.",
    ),
    layers: int = typer.Option(
        5,
        "--layers",
        "-l",
        min=1,
        max=24,
        help="Number of discrete depth planes to segment.",
    ),
    epsilon: float = typer.Option(
        0.002,
        "--epsilon",
        "-e",
        min=0.0001,
        max=0.1,
        help="Polygon simplification factor (higher = fewer vertices / lower poly).",
    ),
    tracer: str = typer.Option(
        "opencv",
        "--tracer",
        help="Mask-to-SVG vectorizer backend: 'opencv' (default) or 'vtracer'.",
    ),
    segment_method: str = typer.Option(
        "kmeans",
        "--segment-method",
        help="Depth bucketing strategy: 'kmeans' (default) or 'quantile'.",
    ),
    use_sam2: bool = typer.Option(
        False,
        "--use-sam2",
        help="Refine depth-bucketed masks with SAM 2 (requires optional sam2 dependency).",
    ),
    depth_backend: str = typer.Option(
        "torch",
        "--depth-backend",
        help="Depth inference backend: 'torch' (Hugging Face transformers) or 'onnx'.",
    ),
    depth_model: str = typer.Option(
        DEFAULT_DEPTH_MODEL,
        "--depth-model",
        help="Hugging Face model ID used when --depth-backend=torch.",
    ),
    onnx_model: Optional[Path] = typer.Option(
        None,
        "--onnx-model",
        help="Path to local ONNX Depth Anything V2 model when --depth-backend=onnx.",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="Compute device: 'auto', 'cpu', 'cuda', or 'mps'.",
    ),
    world_width: float = typer.Option(
        10.0,
        "--world-width",
        min=0.1,
        help="Assembled 3D scene width in meters.",
    ),
    depth_span: float = typer.Option(
        8.0,
        "--depth-span",
        min=0.0,
        help="Total Z-depth spacing from foreground (0.0) to background (1.0) in meters.",
    ),
    project_texture: bool = typer.Option(
        True,
        "--project-texture/--no-project-texture",
        help="Project the source concept art onto front/back faces via planar UVs (2-slot materials).",
    ),
    style: str = typer.Option(
        "seamless",
        "--style",
        help="Extrusion style preset: 'seamless' (default, thin parallax cards) or 'diorama' (chunky shadowbox slabs).",
    ),
    engine: str = typer.Option(
        "generic",
        "--engine",
        help="Target game engine naming convention: 'generic' (default), 'godot' (adds -col to colliders), or 'unity'.",
    ),
    ground_layers: bool = typer.Option(
        False,
        "--ground-layers/--no-ground-layers",
        help="Extend playable_terrain and midground masks downward to the bottom edge to prevent floating gaps.",
    ),
    skip_blender: bool = typer.Option(
        False,
        "--skip-blender",
        help="Stop after generating SVGs and scene_manifest.json without invoking Blender.",
    ),
    blender_path: Optional[Path] = typer.Option(
        None,
        "--blender-path",
        help="Explicit path to the local Blender executable (auto-detected if omitted).",
    ),
) -> None:
    """Convert 2D concept art into a layered low-poly 3D scene (.glb & .blend)."""
    if tracer not in ("opencv", "vtracer"):
        _fail(f"Invalid --tracer {tracer!r}. Choose 'opencv' or 'vtracer'.")
    if segment_method not in ("quantile", "kmeans"):
        _fail(f"Invalid --segment-method {segment_method!r}. Choose 'quantile' or 'kmeans'.")
    if depth_backend not in ("torch", "onnx"):
        _fail(f"Invalid --depth-backend {depth_backend!r}. Choose 'torch' or 'onnx'.")
    if style not in ("seamless", "diorama"):
        _fail(f"Invalid --style {style!r}. Choose 'seamless' or 'diorama'.")
    if engine not in ("generic", "godot", "unity"):
        _fail(f"Invalid --engine {engine!r}. Choose 'generic', 'godot', or 'unity'.")

    out_dir = out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        typer.echo("[1/4] Estimating depth map...")
        depth_res = estimate_depth(
            image_path,
            out_dir,
            model_id=depth_model,
            backend=depth_backend,  # type: ignore[arg-type]
            onnx_model_path=onnx_model,
            device=device,
        )
        typer.echo(f"      Saved {depth_res.depth_npy_path} & {depth_res.preview_png_path}")

        typer.echo(f"[2/4] Segmenting into {layers} depth plane(s) ({segment_method})...")
        seg_layers = segment_depth_planes(
            image_path,
            depth_res.depth_map,
            out_dir,
            num_layers=layers,
            method=segment_method,  # type: ignore[arg-type]
            ground_layers=ground_layers,
            use_sam2=use_sam2,
        )
        if not seg_layers:
            _fail("Segmentation produced 0 non-empty layers. Try reducing --layers or check input image.")
        typer.echo(f"      Produced {len(seg_layers)} cleaned depth layer(s).")

        typer.echo(f"[3/4] Vectorizing masks ({tracer}, epsilon={epsilon}, style={style})...")
        manifest, manifest_path = vectorize_layers(
            seg_layers,
            image_size=depth_res.image_size,
            out_dir=out_dir,
            source_image=image_path.resolve(),
            epsilon=epsilon,
            tracer=tracer,  # type: ignore[arg-type]
            world_width_meters=world_width,
            depth_span_meters=depth_span,
            project_texture=project_texture,
            style=style,  # type: ignore[arg-type]
            engine=engine,  # type: ignore[arg-type]
        )
        typer.echo(
            f"      Wrote {manifest_path} ({len(manifest.layers)} layer(s))."
        )

        if skip_blender:
            typer.secho(
                f"Done (skipped Stage 4 Blender build). Edit {manifest_path} and run "
                f"`concept2mesh build {manifest_path}` when ready.",
                fg=typer.colors.GREEN,
            )
            return

        typer.echo("[4/4] Assembling 3D scene in headless Blender...")
        proc = run_blender_script(
            BLENDER_SCENE_SCRIPT,
            [str(manifest_path), str(out_dir), engine],
            blender_path=blender_path,
        )
        summary = _extract_blender_summary(proc.stdout)
        if summary:
            typer.secho(
                f"Done! Built {summary.get('layers_built')} layer(s) "
                f"({summary.get('total_tris')} tris) -> {summary.get('glb_path')}",
                fg=typer.colors.GREEN,
            )
        else:
            typer.secho(
                f"Done! Scene exported to {out_dir / 'scene.glb'} and {out_dir / 'scene.blend'}",
                fg=typer.colors.GREEN,
            )
    except (
        FileNotFoundError,
        ValueError,
        ImportError,
        BlenderNotFoundError,
        BlenderExecutionError,
    ) as exc:
        _fail(str(exc))


@app.command()
def build(
    manifest_path: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to an existing scene_manifest.json file.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Output directory for scene.glb and scene.blend (defaults to manifest directory).",
    ),
    engine: Optional[str] = typer.Option(
        None,
        "--engine",
        help="Override target game engine naming ('generic', 'godot', or 'unity').",
    ),
    blender_path: Optional[Path] = typer.Option(
        None,
        "--blender-path",
        help="Explicit path to the local Blender executable (auto-detected if omitted).",
    ),
) -> None:
    """Run ONLY Stage 4 (headless Blender) from an existing or hand-edited scene_manifest.json."""
    if engine is not None and engine not in ("generic", "godot", "unity"):
        _fail(f"Invalid --engine {engine!r}. Choose 'generic', 'godot', or 'unity'.")

    resolved_manifest = manifest_path.resolve()
    out_dir = (out if out is not None else resolved_manifest.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        manifest = SceneManifest.from_json_file(resolved_manifest)
    except ValidationError as exc:
        _fail(f"Invalid scene_manifest.json:\n{exc}")
        return

    if not manifest.layers:
        _fail("scene_manifest.json contains no layers to build.")

    effective_engine = engine or manifest.config.engine
    typer.echo(
        f"Building {len(manifest.layers)} layer(s) from {resolved_manifest.name} in headless Blender..."
    )
    try:
        proc = run_blender_script(
            BLENDER_SCENE_SCRIPT,
            [str(resolved_manifest), str(out_dir), effective_engine],
            blender_path=blender_path,
        )
    except (BlenderNotFoundError, BlenderExecutionError, FileNotFoundError) as exc:
        _fail(str(exc))
        return

    summary = _extract_blender_summary(proc.stdout)
    if summary:
        typer.secho(
            f"Done! Built {summary.get('layers_built')} layer(s) "
            f"({summary.get('total_tris')} tris) -> {summary.get('glb_path')}",
            fg=typer.colors.GREEN,
        )
    else:
        typer.secho(
            f"Done! Exported {out_dir / 'scene.glb'} and {out_dir / 'scene.blend'}",
            fg=typer.colors.GREEN,
        )


@app.command()
def optimize(
    mesh_path: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to input high-poly 3D mesh (.glb, .gltf, .fbx, .obj, .stl, .ply).",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="Output directory for optimized.glb, optimized.blend, and baked textures.",
    ),
    target_tris: int = typer.Option(
        ...,
        "--target-tris",
        "-t",
        min=4,
        help="Target triangle budget for decimation.",
    ),
    bake_res: int = typer.Option(
        1024,
        "--bake-res",
        "-r",
        min=64,
        max=8192,
        help="Resolution (width=height) of baked Normal/Albedo/AO textures.",
    ),
    bake_ao: bool = typer.Option(
        True,
        "--bake-ao/--no-bake-ao",
        help="Bake an Ambient Occlusion map in addition to Normal and Albedo.",
    ),
    blender_path: Optional[Path] = typer.Option(
        None,
        "--blender-path",
        help="Explicit path to the local Blender executable (auto-detected if omitted).",
    ),
) -> None:
    """Decimate a high-poly 3D mesh to a strict triangle budget and bake Normal/Albedo/AO maps."""
    resolved_mesh = mesh_path.resolve()
    out_dir = out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    typer.echo(
        f"Optimizing {resolved_mesh.name} -> target {target_tris} tris "
        f"(bake_res={bake_res}px, ao={bake_ao})..."
    )
    try:
        proc = run_blender_script(
            BLENDER_RETOPO_SCRIPT,
            [
                str(resolved_mesh),
                str(out_dir),
                str(target_tris),
                str(bake_res),
                "true" if bake_ao else "false",
            ],
            blender_path=blender_path,
        )
    except (BlenderNotFoundError, BlenderExecutionError, FileNotFoundError) as exc:
        _fail(str(exc))
        return

    summary = _extract_blender_summary(proc.stdout)
    if summary:
        typer.secho(
            f"Done! {summary.get('original_tris')} -> {summary.get('optimized_tris')} tris "
            f"(target {target_tris}) -> {summary.get('glb_path')}",
            fg=typer.colors.GREEN,
        )
    else:
        typer.secho(
            f"Done! Exported {out_dir / 'optimized.glb'}",
            fg=typer.colors.GREEN,
        )


@app.command()
def svg(
    image_path: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to the input raster logo/illustration (.png, .jpg, .jpeg, .webp).",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="Output SVG file path (e.g., logo.svg).",
    ),
    max_colors: int = typer.Option(
        7,
        "--max-colors",
        min=2,
        max=64,
        help="Target palette size for OpenCV k-means quantization on the artwork branch.",
    ),
    text_mode: str = typer.Option(
        "native",
        "--text-mode",
        help="Typography handling mode: 'native' (editable <text>), 'trace' (1-bit Otsu paths), or 'off'.",
    ),
    font: str = typer.Option(
        DEFAULT_FONT_FAMILY,
        "--font",
        help="Font family stack used when --text-mode native is active.",
    ),
    remove_bg: bool = typer.Option(
        False,
        "--remove-bg",
        help="Flood-fill and strip uniform corner background color for a transparent SVG.",
    ),
) -> None:
    """Convert a raster logo or illustration into a clean, layered hybrid SVG."""
    if text_mode not in ("native", "trace", "off"):
        _fail(f"Invalid --text-mode {text_mode!r}. Choose 'native', 'trace', or 'off'.")

    typer.echo(
        f"Vectorizing {image_path.name} -> {out} "
        f"(text_mode={text_mode}, max_colors={max_colors}, remove_bg={remove_bg})..."
    )
    try:
        result = convert_image_to_hybrid_svg(
            image_path,
            out,
            max_colors=max_colors,
            text_mode=text_mode,  # type: ignore[arg-type]
            font_family=font,
            remove_bg=remove_bg,
        )
    except (FileNotFoundError, ValueError, ImportError) as exc:
        _fail(str(exc))
        return

    typer.secho(
        f"Done! Wrote {result.svg_path} "
        f"({result.artwork_path_count} artwork path(s), "
        f"{len(result.detections)} text region(s), "
        f"{result.typography_element_count} typography element(s))",
        fg=typer.colors.GREEN,
    )


@app.command()
def prop(
    image_path: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to an isolated 2D object image (.png, .jpg, .webp).",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="Output directory for albedo.png, alpha.png, heightmap.png, prop.blend, and prop.glb.",
    ),
    height: float = typer.Option(
        2.0,
        "--height",
        min=0.05,
        help="Target real-world Z height of the sculpted prop in meters.",
    ),
    thickness: float = typer.Option(
        0.35,
        "--thickness",
        min=0.01,
        help="Peak front-to-back inflation thickness in meters.",
    ),
    target_tris: int = typer.Option(
        2500,
        "--target-tris",
        "-t",
        min=16,
        help="Target triangle budget after decimation.",
    ),
    engine: str = typer.Option(
        "generic",
        "--engine",
        help="Target game engine: 'generic' (default), 'godot' (adds convex-hull <name>-col), or 'unity'.",
    ),
    skip_rembg: bool = typer.Option(
        False,
        "--skip-rembg",
        help="Skip rembg background removal (use input image alpha channel directly).",
    ),
    skip_depth: bool = typer.Option(
        False,
        "--skip-depth",
        help="Skip Depth Anything V2 relief blending and use pure distance-transform inflation.",
    ),
    blender_path: Optional[Path] = typer.Option(
        None,
        "--blender-path",
        help="Explicit path to the local Blender executable (auto-detected if omitted).",
    ),
) -> None:
    """Convert an isolated 2D object image into a smooth, inflated, game-ready 3D .glb prop."""
    if engine not in ("generic", "godot", "unity"):
        _fail(f"Invalid --engine {engine!r}. Choose 'generic', 'godot', or 'unity'.")

    resolved_img = image_path.resolve()
    out_dir = out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prop_name = resolved_img.stem

    try:
        typer.echo(
            f"[1/2] Preparing prop cutout, edge-bleed albedo, and heightmap for {resolved_img.name}..."
        )
        assets = prepare_prop_assets(
            resolved_img,
            out_dir,
            skip_rembg=skip_rembg,
            use_depth=not skip_depth,
        )
        mode_desc = "hybrid distance+depth" if assets.used_depth else "distance-profile"
        typer.echo(
            f"      Saved albedo.png, alpha.png, heightmap.png "
            f"({assets.width}x{assets.height}, {mode_desc})."
        )

        typer.echo(
            f"[2/2] Sculpting watertight prop in headless Blender "
            f"(height={height}m, thickness={thickness}m, target_tris={target_tris}, engine={engine})..."
        )
        proc = run_blender_script(
            BLENDER_PROP_SCRIPT,
            [
                str(assets.albedo_path),
                str(assets.alpha_path),
                str(assets.heightmap_path),
                str(out_dir),
                str(height),
                str(thickness),
                str(target_tris),
                engine,
                prop_name,
            ],
            blender_path=blender_path,
        )
    except (
        FileNotFoundError,
        ValueError,
        ImportError,
        BlenderNotFoundError,
        BlenderExecutionError,
    ) as exc:
        _fail(str(exc))
        return

    summary = _extract_blender_summary(proc.stdout)
    if summary:
        typer.secho(
            f"Done! Sculpted '{summary.get('prop_name')}' "
            f"({summary.get('final_tris')} tris, dims={summary.get('dimensions_m')}m) "
            f"-> {summary.get('glb_path')}",
            fg=typer.colors.GREEN,
        )
    else:
        typer.secho(
            f"Done! Exported {out_dir / 'prop.glb'} and {out_dir / 'prop.blend'}",
            fg=typer.colors.GREEN,
        )


if __name__ == "__main__":
    app()
