"""Install into an explicit runtime using the shared package cache when available."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryFile

from daecore.subprocesses import failure_output, no_window_kwargs


def runtime_executable(venv_root: Path, name: str) -> Path:
    """Resolve a runtime's script with the platform's one directory/suffix rule."""
    directory, suffix = ('Scripts', '.exe') if os.name == 'nt' else ('bin', '')
    return venv_root / directory / f'{name}{suffix}'


def uv_executable(python_executable: str) -> str | None:
    """Prefer PATH, then the target's or current runtime's bundled installer."""
    executable = shutil.which('uv')
    if executable:
        return executable
    name = 'uv.exe' if sys.platform == 'win32' else 'uv'
    for python in (python_executable, sys.executable):
        candidate = Path(python).parent / name
        if candidate.is_file():
            return str(candidate)
    return None


def install_packages(python_executable: str, requirements: tuple[str, ...], *,
                     prefer_uv: bool = False, timeout: float | None = None) -> None:
    """Install into an explicit target, preserving the caller's installer policy.

    Complete runtime installs keep pip's configuration and unrestricted overall
    duration. Accelerator preparation opts into uv and its own shorter bound.
    An installer failure never retries with different resolution semantics.
    """
    uv = uv_executable(python_executable) if prefer_uv else None
    command = (
        [uv, 'pip', 'install', '--python', python_executable]
        if uv else [python_executable, '-m', 'pip', 'install']
    )
    with TemporaryFile() as transcript:
        try:
            result = subprocess.run(
                [*command, *requirements], stdout=transcript, stderr=subprocess.STDOUT,
                timeout=timeout, check=False, **no_window_kwargs(),
            )
        except subprocess.TimeoutExpired as exc:
            detail = failure_output(transcript)
            raise RuntimeError(f'package installation timed out after {timeout:g} seconds' +
                               (f'\n{detail}' if detail else '')) from exc
        if result.returncode:
            detail = failure_output(transcript)
            raise RuntimeError(f'package installation failed (exit {result.returncode})' +
                               (f'\n{detail}' if detail else ''))
