"""Export and binary-audit Godot 4 ready `.glb` assets (`meadow_scene.glb` + `lantern_prop.glb`).

Creates a drop-in Godot 4 project folder at `out/godot_demo/` containing:
  - `project.godot`
  - `meadow_scene.glb` (seamless 2.5D parallax scene with `--engine godot` `-col` + glTF `extras`)
  - `lantern_prop.glb` (2.5D inflated watertight prop with `lantern-col` <=128-tri collider)
  - `verify_import.gd` (Godot 4 script to inspect auto-generated StaticBody3D / CollisionShape3D + extras)

Writes strict binary glTF 2.0 inspection proof to `paper/data/godot_glb_audit.json`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from pathlib import Path
from typing import Any

from concept2mesh.blender_utils import find_blender, run_blender_script
from concept2mesh.schema import SceneManifest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_MEADOW_DIR = REPO_ROOT / "benchmarks" / "_work" / "scenes" / "meadow" / "full"
SRC_LANTERN_DIR = REPO_ROOT / "benchmarks" / "_work" / "props" / "lantern"
BLENDER_SCENE_SCRIPT = REPO_ROOT / "src" / "concept2mesh" / "pipeline" / "blender_scene.py"
GODOT_DEMO_DIR = REPO_ROOT / "out" / "godot_demo"
OUT_JSON = REPO_ROOT / "paper" / "data" / "godot_glb_audit.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_glb(glb_path: Path) -> dict[str, Any]:
    raw = glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError(f"Invalid GLB magic in {glb_path}")
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A:
        raise ValueError(f"Missing JSON chunk in {glb_path}")
    gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))

    # Compute triangle counts per mesh from primitive indices accessors
    accessors = gltf.get("accessors", [])
    mesh_tris: list[int] = []
    for mesh in gltf.get("meshes", []):
        tris = 0
        for prim in mesh.get("primitives", []):
            idx_acc = prim.get("indices")
            if idx_acc is not None:
                tris += int(accessors[idx_acc]["count"]) // 3
        mesh_tris.append(tris)

    nodes_out = []
    for node in gltf.get("nodes", []):
        name = node.get("name", "")
        mesh_idx = node.get("mesh")
        nodes_out.append(
            {
                "name": name,
                "mesh_tris": mesh_tris[mesh_idx] if mesh_idx is not None else 0,
                "is_godot_col": name.endswith("-col"),
                "extras": node.get("extras", {}),
            }
        )

    return {
        "file": glb_path.relative_to(REPO_ROOT).as_posix(),
        "gltf_version": version,
        "file_size_kb": round(total_len / 1024.0, 2),
        "sha256": _sha256_file(glb_path),
        "mesh_count": len(gltf.get("meshes", [])),
        "material_count": len(gltf.get("materials", [])),
        "embedded_image_count": len(gltf.get("images", [])),
        "godot_col_nodes": [n["name"] for n in nodes_out if n["is_godot_col"]],
        "nodes": nodes_out,
    }


def main() -> None:
    blender_exe = find_blender()
    GODOT_DEMO_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build seamless Meadow scene with --engine godot
    work_meadow = REPO_ROOT / "benchmarks" / "_work" / "godot_meadow_seamless"
    if work_meadow.exists():
        shutil.rmtree(work_meadow)
    work_meadow.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC_MEADOW_DIR / "svgs", work_meadow / "svgs")
    shutil.copytree(SRC_MEADOW_DIR / "textures", work_meadow / "textures")
    shutil.copytree(SRC_MEADOW_DIR / "masks", work_meadow / "masks")

    manifest_data = json.loads((SRC_MEADOW_DIR / "scene_manifest.json").read_text(encoding="utf-8"))
    manifest_data["config"]["engine"] = "godot"
    SceneManifest.model_validate(manifest_data)
    manifest_path = work_meadow / "scene_manifest.json"
    manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    run_blender_script(
        BLENDER_SCENE_SCRIPT,
        [str(manifest_path), str(work_meadow)],
        blender_path=blender_exe,
    )

    meadow_glb = GODOT_DEMO_DIR / "meadow_scene.glb"
    shutil.copy2(work_meadow / "scene.glb", meadow_glb)

    # 2. Copy verified v3.0 lantern prop (already built with --engine godot)
    lantern_src = SRC_LANTERN_DIR / "prop.glb"
    if not lantern_src.exists():
        raise FileNotFoundError(f"Expected {lantern_src} from v3.0 run")
    lantern_glb = GODOT_DEMO_DIR / "lantern_prop.glb"
    shutil.copy2(lantern_src, lantern_glb)

    # 3. Write minimal Godot 4 project + verification script
    (GODOT_DEMO_DIR / "project.godot").write_text(
        '; Engine configuration file.\n'
        'config_version=5\n\n'
        '[application]\n'
        'config/name="concept2mesh_godot_verification"\n'
        'config/features=PackedStringArray("4.3", "Forward Plus")\n',
        encoding="utf-8",
    )

    (GODOT_DEMO_DIR / "verify_import.gd").write_text(
        "@tool\n"
        "extends EditorScript\n\n"
        "# Run in Godot 4 Editor: File -> Run (Ctrl+Shift+X)\n"
        "func _run() -> void:\n"
        '    for path in ["res://meadow_scene.glb", "res://lantern_prop.glb"]:\n'
        "        var scene: PackedScene = load(path)\n"
        "        if scene == null:\n"
        '            push_error("Failed to load " + path)\n'
        "            continue\n"
        "        var root := scene.instantiate()\n"
        '        print("=== ", path, " ===")\n'
        "        _walk(root, 0)\n"
        "        root.queue_free()\n\n"
        "func _walk(node: Node, depth: int) -> void:\n"
        '    var pad := "  ".repeat(depth)\n'
        '    var extras = node.get_meta("extras", null)\n'
        '    print(pad, node.name, " [", node.get_class(), "]", (" extras=" + str(extras)) if extras != null else "")\n'
        "    for child in node.get_children():\n"
        "        _walk(child, depth + 1)\n",
        encoding="utf-8",
    )

    # 4. Run strict glTF 2.0 binary audit on both exported files
    audit = {
        "audit_type": "gltf2_binary_engine_contract_verification",
        "godot_demo_dir": GODOT_DEMO_DIR.relative_to(REPO_ROOT).as_posix(),
        "assets": {
            "meadow_scene_godot": audit_glb(meadow_glb),
            "lantern_prop_godot": audit_glb(lantern_glb),
        },
    }
    OUT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[Godot GLB Audit] meadow -col={audit['assets']['meadow_scene_godot']['godot_col_nodes']} | "
        f"lantern -col={audit['assets']['lantern_prop_godot']['godot_col_nodes']}"
    )


if __name__ == "__main__":
    main()
