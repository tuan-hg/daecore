"""Filesystem-backed interpreter layouts for host-rendering tests."""
from __future__ import annotations

import sys
from types import SimpleNamespace

from daecore.setup import render


def interpreter_layout(monkeypatch, root, *, platform=None):
    """Give only the renderer a fake venv and base; never launch either."""
    platform = platform or sys.platform
    base = root / 'render-base'
    scripts = root / 'render-venv' / ('Scripts' if platform == 'win32' else 'bin')
    base.mkdir(parents=True, exist_ok=True)
    scripts.mkdir(parents=True, exist_ok=True)
    for name in ('python', 'python.exe', 'pythonw.exe'):
        (base / name).touch()
    executable = scripts / ('python.exe' if platform == 'win32' else 'python')
    executable.touch()
    (scripts.parent / 'pyvenv.cfg').write_text(f'home = {base}\n', encoding='utf-8')
    runtime = SimpleNamespace(
        platform=platform,
        executable=str(executable),
        prefix=str(scripts.parent),
        base_prefix=str(base),
        _base_executable=str(base / ('python.exe' if platform == 'win32' else 'python')),
    )
    monkeypatch.delenv('DAECORE_SEED_VENV', raising=False)
    monkeypatch.delenv('PIPX_HOME', raising=False)
    monkeypatch.setattr(render, 'sys', runtime)
    monkeypatch.setattr(render, 'find_executable', lambda _name: None)
    return runtime
