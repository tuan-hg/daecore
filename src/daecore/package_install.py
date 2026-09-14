"""Install into an explicit runtime using the shared package cache when available."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryFile

from daecore.subprocesses import failure_output, no_window_kwargs


def pip_command(python_executable: str, arguments: tuple[str, ...], *, work_path: Path | None = None) -> list[str]:
    """Run pip in the target interpreter, pinning any shared wheel files there.

    Pip owns the final wheel copy and installation reads. Its build backends
    use pip's own temporary directories. A wrapper that launched pip as another
    subprocess could die first and release still-used files, so execute pip in
    the same process that holds this reader.
    """
    if work_path is None:
        return [python_executable, '-m', 'pip', *arguments]
    bootstrap = '''import runpy, sys
from pathlib import Path
source_root, work_path, *arguments = sys.argv[1:]
sys.path.insert(0, source_root)
from daecore.work import WorkArea
sys.path.pop(0)
work = Path(work_path)
with WorkArea(work.parent.parent).read_payload(work):
    sys.argv = ['pip', *arguments]
    runpy.run_module('pip', run_name='__main__', alter_sys=True)
'''
    # The fresh target may not contain Daecore yet. Only the custody imports
    # use this source root; pip and its dependencies still resolve in the target.
    source_root = Path(__file__).resolve().parent.parent
    return [python_executable, '-c', bootstrap, str(source_root), str(work_path), *arguments]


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
                     prefer_uv: bool = False, timeout: float | None = None,
                     work_path: Path | None = None) -> None:
    """Install into an explicit target, preserving the caller's installer policy.

    Complete runtime installs keep pip's configuration and unrestricted overall
    duration. Accelerator preparation opts into uv and its own shorter bound.
    An installer failure never retries with different resolution semantics.
    """
    if prefer_uv and work_path is not None:
        raise ValueError('shared wheel files require the pip reader lifetime')
    uv = uv_executable(python_executable) if prefer_uv else None
    command = (
        [uv, 'pip', 'install', '--python', python_executable]
        if uv else pip_command(python_executable, ('install', *requirements), work_path=work_path)
    )
    if uv:
        command.extend(requirements)
    with TemporaryFile() as transcript:
        try:
            result = subprocess.run(
                command, stdout=transcript, stderr=subprocess.STDOUT,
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
