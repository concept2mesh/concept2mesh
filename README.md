# concept2mesh

Local-first, open-source Python CLI tool that converts **2D concept art into clean, low-poly, game-engine-ready 3D scenes (`.glb` / `.blend`)** and **optimizes existing high-poly 3D props to strict triangle budgets** using headless Blender.

## Overview

- **Low-poly silhouettes from simplified polygons:** Traces depth-layer masks with `approxPolyDP` (`--epsilon` controls vertex count directly) instead of decimating dense meshes after the fact.
- **2.5D parallax stages:** Splits concept art into ordered depth planes (`foreground_silhouette`, `playable_terrain`, `midground`, `background`) with camera frustum scaling and per-layer Telea occlusion inpainting.
- **Editable JSON manifest (`scene_manifest.json`):** Decouples image analysis from Blender assembly. Edit extrusions, bevels, colors, depth offsets, or collider flags in JSON and rebuild in seconds with `concept2mesh build` without re-running depth estimation.
- **Inflated 2.5D relief props (`concept2mesh prop`):** Turns an isolated 2D object image into a watertight, smooth-shaded `.glb` prop with bottom-center pivot alignment and a convex-hull collider capped at 128 triangles.
- **Engine metadata:** Exports `layer_id`, `role`, `collider`, `z_offset`, `mean_depth`, and `frustum_scale` in glTF 2.0 `extras`, with optional Godot `-col` naming (`--engine godot`).
- **Local mesh optimization (`concept2mesh optimize`):** Decimates existing `.glb`, `.fbx`, `.obj`, `.stl`, or `.ply` assets to a target triangle budget and bakes Normal, Albedo, and Ambient Occlusion maps in headless Cycles.

## Architecture

```text
2D Concept Art (.png/.jpg)
  │
  ├─ Stage 1: depth.py         (Depth-Anything-V2-Small-hf via PyTorch or ONNX -> depth_map.npy)
  ├─ Stage 2: segment.py       (Depth quantile/k-means bucketing + morph cleanup + optional SAM 2)
  ├─ Stage 3: vectorize.py     (OpenCV approxPolyDP or vtracer -> low-vertex SVGs + scene_manifest.json)
  └─ Stage 4: blender_scene.py (Headless Blender -> extrude, bevel, flat shade, glTF extras -> .glb/.blend)

High-Poly 3D Mesh (.glb/.fbx/.obj)
  └─ Branch 2: blender_retopo.py (Headless Blender -> Decimate + Smart UV + Cycles Normal/Albedo/AO Bake -> optimized.glb)
```

## Requirements

- **Python 3.10+**
- **Blender 3.6+** (tested on Blender 5.2 LTS). Auto-detected from `PATH`, `BLENDER_PATH`, or standard OS install directories on Windows, macOS, and Linux, or passed explicitly via `--blender-path`.

## Installation

```bash
pip install -e .
```

Optional extras:

```bash
# Lightweight ONNX Runtime inference
pip install -e ".[onnx]"

# Optional SAM 2 mask refinement
pip install -e ".[sam2]"

# Hybrid raster-to-SVG logo vectorization with OCR text separation
pip install -e ".[svg]"

# Local CPU background removal for `concept2mesh prop`
pip install -e ".[prop]"

# Development & test tools
pip install -e ".[dev]"
```

## Usage

### 1. Convert 2D Concept Art to a 3D Scene

```bash
concept2mesh scene art/cliff_meadow.png --out out/cliff_meadow --layers 5 --epsilon 0.002
```

Common options:

| Flag | Default | Description |
| --- | --- | --- |
| `--out`, `-o` | *(required)* | Output directory for `depth_map.npy`, `masks/`, `svgs/`, `scene_manifest.json`, `scene.blend`, `scene.glb` |
| `--layers`, `-l` | `5` | Number of discrete depth planes |
| `--epsilon`, `-e` | `0.002` | Polygon simplification factor (higher = lower poly) |
| `--tracer` | `opencv` | `opencv` (`approxPolyDP` with hole cutouts) or `vtracer` (`polygon` mode) |
| `--segment-method` | `kmeans` | `kmeans` (depth discontinuities) or `quantile` (equal-area) bucketing |
| `--project-texture / --no-project-texture` | `true` | Planar UV projection with per-layer occlusion inpainting for deeper layers |
| `--style` | `seamless` | `seamless` (thin 0.02–0.05m parallax cards) or `diorama` (chunky beveled shadowbox slabs) |
| `--engine` | `generic` | `generic`, `godot` (appends `-col` to collider meshes), or `unity` |
| `--ground-layers / --no-ground-layers` | `false` | Fill `playable_terrain` and `midground` masks downward to the bottom edge to avoid floating gaps |
| `--use-sam2` | `false` | Refine depth masks with SAM 2 |
| `--depth-backend` | `torch` | `torch` (Hugging Face) or `onnx` (with `--onnx-model <path>`) |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps` (automatic CPU fallback) |
| `--skip-blender` | `false` | Generate `scene_manifest.json` and SVGs without launching Blender |
| `--blender-path` | *(auto)* | Explicit path to `blender` executable |

### 2. Edit `scene_manifest.json` & Rebuild in Seconds

After editing extrusions, bevels, colors, roles, or colliders in `scene_manifest.json`, re-run only Stage 4:

```bash
concept2mesh build out/cliff_meadow/scene_manifest.json
```

Example `scene_manifest.json` layer entry:

```json
{
  "id": "layer_01_playable_terrain",
  "svg_path": "svgs/layer_01_playable_terrain.svg",
  "mean_depth": 0.48,
  "z_offset": 3.84,
  "extrude_depth": 0.65,
  "bevel_width": 0.03,
  "bevel_resolution": 1,
  "base_color_hex": "#5E7A4C",
  "role": "playable_terrain",
  "collider": true
}
```

### 3. Auto-Retopo & Bake High-Poly 3D Props

```bash
concept2mesh optimize sculpt/rock_high.glb --out out/rock_low --target-tris 2000 --bake-res 1024
```

Outputs:
- `optimized.glb` (decimated mesh with packed Normal, Albedo, and AO textures + stats in glTF extras)
- `optimized.blend`
- `textures/baked_normal.png`, `textures/baked_albedo.png`, `textures/baked_ao.png`
- `optimize_report.json`

### 4. Hybrid Raster-to-SVG Logo Vectorization (`concept2mesh svg`)

Separate artwork and typography into clean `<g id="artwork">` and `<g id="typography">` SVG layers:

```bash
# Editable native SVG <text> elements (default)
concept2mesh svg logo.jpeg --out logo_native.svg --text-mode native

# Strict 1-bit Otsu traced glyph paths (zero anti-aliasing halos)
concept2mesh svg logo.jpeg --out logo_traced.svg --text-mode trace --remove-bg

# Pure artwork tracing (skip OCR)
concept2mesh svg icon.png --out icon.svg --text-mode off --max-colors 7
```

Common options:

| Flag | Default | Description |
| --- | --- | --- |
| `--out`, `-o` | *(required)* | Output `.svg` file path |
| `--max-colors` | `7` | Target palette size for OpenCV k-means quantization on the artwork layer |
| `--text-mode` | `native` | `native` (editable `<text>`), `trace` (1-bit Otsu binarized paths), or `off` |
| `--font` | `"Inter, Montserrat, Arial, sans-serif"` | CSS font-family stack used in `--text-mode native` |
| `--remove-bg` | `false` | Flood-fill and strip uniform corner background pixels for a transparent SVG |

### 5. Single-Object Inflated 3D Props (`concept2mesh prop`)

Convert an isolated 2D prop image into a watertight, smoothly inflated, bottom-centered 3D `.glb` prop:

```bash
concept2mesh prop art/lantern.png --out out/lantern --height 2.0 --thickness 0.35 --target-tris 2500 --engine godot
```

Outputs:
- `albedo.png` (edge-bled RGB texture), `alpha.png`, and `heightmap.png` (16-bit grayscale inflation heightmap)
- `prop.glb` (decimated, smooth-shaded, UV-mapped with packed albedo, bottom-center origin `(0, 0, 0)`, optional Godot `<name>-col` convex hull collider)
- `prop.blend`

## Reproducing Paper Results

All quantitative tables, ablation metrics, parameter sweeps, and raw headless Blender renders reported in our JCGT submission (`schema_version = "3.0"`) can be reproduced strictly on CPU with a single command (pass `--resume` to continue from stage checkpoints):

```bash
python benchmarks/run_benchmarks.py
```

Prerequisites:
- Install the package in editable mode with prop and dev extras: `pip install -e ".[prop,dev]"` (pinned environment in `requirements-lock.txt`).
- Have Blender 3.6+ installed locally (auto-detected, or pass `--blender-path <path>`).

This command executes:
1. **4-Condition 2.5D Scene Parallax Ablation & Dense Depth-Mesh Baseline (`N = 10` scenes)** listed in `paper/data/dataset_manifest.json` (provenance & licences in `benchmarks/dataset/PROVENANCE.md`): compares `raw`, `frustum_nodilate`, `frustum_only`, and `full` (+ Telea occlusion inpainting) alongside a `256×144` dense depth-displaced mesh (LDI) baseline across `0°, ±5°, ±10°, ±15°` headless Cycles pans, decomposing border-edge vs. interior cracks, measuring non-circular ground-truth inpainting vs. Navier–Stokes (`INPAINT_NS`), and recording 5× warm median/IQR CPU timings and isolated subprocess peak RSS.
2. **Parameter Sensitivity Sweeps** across 4 diverse scenes (`--epsilon` triangle/IoU Pareto curve, `--layers 3/5/7`, and `--ground-layers OFF/ON`).
3. **True End-to-End 5× Determinism & 10-Seed Sensitivity** verifying bit-identical SHA-256 hashes from raw RGB input through Stage 1 Depth Anything V2 CPU inference, `scene_manifest.json`, masks, and `scene.glb`.
4. **2.5D Relief Prop Benchmark (`N = 6` props) & Ground-Truth 3D Envelope Study (`N = 5` meshes)**: audits watertightness, bottom-center pivot alignment, strict `<= 128`-tri Godot convex-hull colliders, 5× warm sculpt timings, and `0°..90°` silhouette IoU / metric depth RMSE against procedural ground-truth 3D Blender meshes.

Additional standalone evaluation scripts included in `benchmarks/`:
- `python benchmarks/run_baseline_sweep.py` — 3×3 dense depth-mesh baseline sweep (`128/256/512` × `2.5%/4.5%/9.0%`) across all 10 scenes (`paper/data/baseline_sweep.json`)
- `python benchmarks/run_inpaint_ci_study.py` — 30-placement ground-truth occlusion inpainting CI study at 7 px and 4 px (`paper/data/inpaint_ci_study.json`)
- `python benchmarks/run_ir_case_study.py` — manifest-edit rebuild timing and determinism check (`paper/data/ir_case_study.json`)
- `python benchmarks/export_godot_demo.py` — Godot 4 `.glb` export (`out/godot_demo/`) and binary glTF 2.0 audit (`paper/data/godot_glb_audit.json`)
- `python benchmarks/fetch_public_domain.py` & `python benchmarks/run_public_domain_eval.py` — 3 public-domain oil paintings validation (`paper/data/public_domain_eval.json`)
- `python benchmarks/run_heightfield_ablation.py` — 4-way prop heightfield ablation across all 5 ground-truth 3D meshes (`paper/data/heightfield_ablation.json`)

Outputs are written to:
- `paper/data/*.json` (machine-readable metrics)
- `paper/data/tables.tex` (auto-generated `booktabs` LaTeX tables)
- `paper/figures/raw/*.png` (headless Cycles renders and Godot 4.8 verification screenshots)

## Testing

```bash
pytest
```

The smoke test suite (`tests/test_smoke.py`) generates a synthetic 3-layer test scene (dark foreground frame, mid cliff, far mountain), runs Stages 2 -> 3 -> 4, validates `scene_manifest.json` and SVG geometry, and—when local Blender is installed—verifies end-to-end `.glb`/`.blend` assembly (including glTF `extras` metadata) as well as Branch 2 mesh optimization and Cycles texture baking.

## License

MIT
