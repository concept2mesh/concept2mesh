"""Cross-platform Blender executable discovery and headless subprocess execution."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path


class BlenderNotFoundError(FileNotFoundError):
    """Raised when a local Blender executable cannot be located."""


class BlenderExecutionError(RuntimeError):
    """Raised when a headless Blender script exits with a non-zero status code."""

    def __init__(
        self,
        message: str,
        returncode: int,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _version_sort_key(path: Path) -> tuple[int, ...]:
    """Extract numeric version segments from a Blender path for descending sort."""
    nums = re.findall(r"\d+", str(path))
    return tuple(int(n) for n in nums) if nums else (0,)


def _windows_candidates() -> list[Path]:
    candidates: list[Path] = []
    program_dirs = [
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        os.environ.get("LOCALAPPDATA", ""),
    ]
    for base in program_dirs:
        if not base:
            continue
        bf_dir = Path(base) / "Blender Foundation"
        if bf_dir.is_dir():
            for exe in bf_dir.glob("Blender*/blender.exe"):
                candidates.append(exe)
        # Also check Scoop / Steam / portable layouts
        steam_exe = Path(base) / "Steam" / "steamapps" / "common" / "Blender" / "blender.exe"
        if steam_exe.is_file():
            candidates.append(steam_exe)

    # Sort newest Blender version first
    candidates.sort(key=_version_sort_key, reverse=True)
    return candidates


def _macos_candidates() -> list[Path]:
    candidates: list[Path] = []
    app_roots = [Path("/Applications"), Path.home() / "Applications"]
    for root in app_roots:
        if not root.is_dir():
            continue
        direct = root / "Blender.app" / "Contents" / "MacOS" / "Blender"
        if direct.is_file():
            candidates.append(direct)
        for app in sorted(root.glob("Blender*.app"), key=_version_sort_key, reverse=True):
            exe = app / "Contents" / "MacOS" / "Blender"
            if exe.is_file() and exe not in candidates:
                candidates.append(exe)
    return candidates


def _linux_candidates() -> list[Path]:
    raw = [
        Path("/usr/bin/blender"),
        Path("/usr/local/bin/blender"),
        Path("/snap/bin/blender"),
        Path("/opt/blender/blender"),
    ]
    return [p for p in raw if p.is_file()]


def find_blender(blender_path: str | Path | None = None) -> Path:
    """Locate the local Blender binary across Windows, macOS, and Linux.

    Search order:
    1. Explicit ``blender_path`` argument.
    2. ``CONCEPT2MESH_BLENDER_PATH`` or ``BLENDER_PATH`` environment variable.
    3. ``blender`` on ``PATH``.
    4. Standard OS installation locations (preferring the newest installed version).
    """
    if blender_path is not None:
        explicit = Path(blender_path).expanduser()
        if explicit.is_file():
            return explicit.resolve()
        raise BlenderNotFoundError(
            f"Specified Blender executable does not exist: {explicit}"
        )

    for env_var in ("CONCEPT2MESH_BLENDER_PATH", "BLENDER_PATH"):
        env_val = os.environ.get(env_var)
        if env_val:
            env_path = Path(env_val).expanduser()
            if env_path.is_file():
                return env_path.resolve()

    on_path = shutil.which("blender")
    if on_path:
        return Path(on_path).resolve()

    system = platform.system().lower()
    if system == "windows":
        candidates = _windows_candidates()
    elif system == "darwin":
        candidates = _macos_candidates()
    else:
        candidates = _linux_candidates()

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise BlenderNotFoundError(
        "Could not find a local Blender installation. Install Blender 3.6+ "
        "(https://www.blender.org/download/) and either add `blender` to PATH, "
        "set BLENDER_PATH, or pass `--blender-path <path>`."
    )


def run_blender_script(
    script_path: str | Path,
    script_args: list[str],
    blender_path: str | Path | None = None,
    timeout: int | None = 600,
) -> subprocess.CompletedProcess[str]:
    """Execute a Python script inside headless Blender (`--background`).

    Parameters
    ----------
    script_path:
        Path to the ``bpy`` script to run.
    script_args:
        Arguments passed after ``--`` to the Blender script.
    blender_path:
        Optional explicit path to the Blender binary.
    timeout:
        Timeout in seconds (defaults to 600s for Cycles baking).
    """
    blender_exe = find_blender(blender_path)
    script = Path(script_path).resolve()
    if not script.is_file():
        raise FileNotFoundError(f"Blender script not found: {script}")

    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--",
        *script_args,
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )

    if result.returncode != 0:
        tail_stdout = "\n".join(result.stdout.splitlines()[-40:])
        tail_stderr = "\n".join(result.stderr.splitlines()[-40:])
        raise BlenderExecutionError(
            f"Blender script {script.name} failed with exit code {result.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"--- STDERR (tail) ---\n{tail_stderr}\n"
            f"--- STDOUT (tail) ---\n{tail_stdout}",
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    return result
