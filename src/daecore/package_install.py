"""Install into an explicit runtime using the shared package cache when available."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from daecore.relay_support.startup import find_executable
from daecore.subprocesses import failure_output, no_window_kwargs


def pip_command(python_executable: str, arguments: tuple[str, ...], *, work_path: Path | None = None) -> list[str]:
    """Run pip in the target interpreter, pinning any shared wheel files there.

    Pip owns the final wheel copy and installation reads. Its build backends
    use pip's own temporary directories. A wrapper that launched pip as another
    subprocess could die first and release still-used files, so execute pip in
    the same process that holds this reader.
    """
    if work_path is None:
        return [python_executable, '-I', '-X', 'utf8', '-m', 'pip', *arguments]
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
    # Leased wheel builds run in a prepared Daecore runtime. Only the custody
    # imports borrow this source root; pip still resolves in that selected runtime.
    source_root = Path(__file__).resolve().parent.parent
    return [python_executable, '-I', '-X', 'utf8', '-c', bootstrap, str(source_root), str(work_path), *arguments]


def runtime_executable(venv_root: Path, name: str) -> Path:
    """Resolve a runtime's script with the platform's one directory/suffix rule."""
    directory, suffix = ('Scripts', '.exe') if os.name == 'nt' else ('bin', '')
    return venv_root / directory / f'{name}{suffix}'


def install_wheels(python_executable: str, artifacts) -> None:
    """Keep private wheel copies alive for the child installer."""
    with TemporaryDirectory(prefix='daecore-install-', ignore_cleanup_errors=True) as staging:
        copies = tuple(str(shutil.copy2(artifact, Path(staging) / Path(artifact).name)) for artifact in artifacts)
        install_packages(python_executable, copies, prefer_uv=True, compile=True)


def uv_executable(python_executable: str) -> str | None:
    """The target's or current runtime's bundled installer, then one on PATH.

    A runtime ships uv as a dependency, so its bundled copy is the version the
    release was tested with; a uv on PATH is whatever the operator installed
    and serves only when no runtime carries one.
    """
    name = 'uv.exe' if sys.platform == 'win32' else 'uv'
    for python in (python_executable, sys.executable):
        candidate = Path(python).parent / name
        if candidate.is_file():
            return str(candidate)
    return find_executable('uv')


def install_packages(python_executable: str, requirements: tuple[str, ...], *,
                     prefer_uv: bool = False, timeout: float | None = None,
                     compile: bool = False) -> None:
    """Install into an explicit target, preserving the caller's installer policy.

    Every runtime install prefers uv when a runtime carries one: it links
    unchanged distributions from its cache, compiles bytecode as pip would when
    ``compile`` asks for it, and resolves against its own index settings
    (``UV_INDEX_URL``, explicit and user/system ``uv.toml``) rather than pip's.
    Workspace discovery is anchored in a private empty project. Local wheels arrive as
    the caller's private copies, so neither installer reads a shared file.
    Accelerator preparation uses its own shorter bound. An installer failure
    never retries with different resolution semantics.
    """
    uv = uv_executable(python_executable) if prefer_uv else None
    command = (
        [uv, 'pip', 'install', *(['--compile-bytecode'] if compile else []), '--python', python_executable]
        if uv else pip_command(python_executable, ('install', *requirements))
    )
    if uv:
        command.extend(requirements)
    with (TemporaryDirectory(prefix='daecore-installer-') if uv else nullcontext()) as directory, TemporaryFile() as transcript:
        env = None
        if directory is not None:
            # Pin uv project discovery to owned input without changing cwd:
            # explicit relative installer policy still belongs to the caller.
            staging = Path(directory)
            (staging / 'uv.toml').write_text('', encoding='utf-8')
            (staging / 'pyproject.toml').write_text(
                '[project]\nname = "daecore-installer"\nversion = "0"\n[tool.uv.workspace]\nmembers = []\n',
                encoding='utf-8',
            )
            env = dict(os.environ)
            env['UV_PROJECT'] = str(staging)
        try:
            result = subprocess.run(
                command, stdout=transcript, stderr=subprocess.STDOUT,
                timeout=timeout, check=False, env=env, **no_window_kwargs(),
            )
        except subprocess.TimeoutExpired as exc:
            detail = failure_output(transcript)
            raise RuntimeError(f'package installation timed out after {timeout:g} seconds' +
                               (f'\n{detail}' if detail else '')) from exc
        if result.returncode:
            detail = failure_output(transcript)
            raise RuntimeError(f'package installation failed (exit {result.returncode})' +
                               (f'\n{detail}' if detail else ''))
