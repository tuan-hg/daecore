"""Structural installed-runtime fixtures for pointer and custody tests."""
from __future__ import annotations

import sys
from pathlib import Path


def make_runtime_target(home_dir: Path, name: str = "daecore-1.0.0") -> Path:
    """Materialise a structurally valid managed runtime target."""
    target = home_dir / "runtime" / name
    py_dir = target / ("Scripts" if sys.platform == "win32" else "bin")
    py_dir.mkdir(parents=True)
    base = Path(getattr(sys, '_base_executable', sys.executable)).resolve().parent
    (target / 'pyvenv.cfg').write_text(f'home = {base}\ninclude-system-site-packages = false\n')
    programs = ("python.exe", "pythonw.exe", "daecore.exe", "daecore-mcp.exe") if sys.platform == "win32" else (
        "python", "daecore", "daecore-mcp",
    )
    for program in programs:
        (py_dir / program).write_text("")
    site = (
        target / "Lib" / "site-packages"
        if sys.platform == "win32"
        else target / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    )
    package = site / "daecore"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    dist = site / "daecore-1.0.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: daecore\nVersion: 1.0.0\n")
    (dist / "RECORD").write_text("daecore/__init__.py,,\n")
    return target
