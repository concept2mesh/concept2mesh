"""Branch 2: Headless Blender auto-retopology and Cycles texture baking."""

from pathlib import Path

BLENDER_RETOPO_SCRIPT = Path(__file__).with_name("blender_retopo.py")

__all__ = ["BLENDER_RETOPO_SCRIPT"]
