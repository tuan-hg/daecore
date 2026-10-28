"""Install into an explicit runtime with the uv installer every runtime ships."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from daecore import file_probe, runtime_use
from daecore.private_files import control_directory, create_private_directory
from daecore.relay_support.environment import child_environment
from daecore.relay_support.spawn_broker import find_executable
from daecore.subprocesses import failure_output, no_window_kwargs


def runtime_executable(venv_root: Path, name: str) -> Path:
    """Resolve a runtime's script with the platform's one directory/suffix rule."""
    directory, suffix = ('Scripts', '.exe') if os.name == 'nt' else ('bin', '')
    return venv_root / directory / f'{name}{suffix}'


def install_wheels(python_executable: str, artifacts) -> None:
    """Keep private wheel copies alive for the child installer."""
    with TemporaryDirectory(prefix='daecore-install-', ignore_cleanup_errors=True) as staging:
        copies = tuple(str(shutil.copy2(artifact, Path(staging) / Path(artifact).name)) for artifact in artifacts)
        install_packages(python_executable, copies, compile=True)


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


def require_uv(python_executable: str) -> str:
    """The installer for ``python_executable``; runtimes carry no pip to fall back on."""
    uv = uv_executable(python_executable)
    if uv is None:
        raise RuntimeError('the uv installer Daecore ships with is missing; reinstall Daecore')
    return uv


@contextmanager
def private_uv_project() -> Iterator[Path]:
    """An empty project for ``UV_PROJECT``, so uv reads no ``uv.toml`` or
    ``[tool.uv]`` from whatever folder the command runs in. The operator's
    user, system and environment settings still apply, without changing cwd."""
    with TemporaryDirectory(prefix='daecore-installer-') as directory:
        project = Path(directory)
        (project / 'uv.toml').write_text('', encoding='utf-8')
        (project / 'pyproject.toml').write_text(
            '[project]\nname = "daecore-installer"\nversion = "0"\n[tool.uv.workspace]\nmembers = []\n',
            encoding='utf-8',
        )
        yield project


def create_runtime(target: Path, *, initialize: Callable[[Path], None] | None = None) -> None:
    """Create a private portable environment with ownership before its first child.

    Managed environments require their runtime owner's initializer, called
    under directory custody before uv can fail or start populating the tree.
    The child then holds the enrolled runtime's process pin through exit.
    """
    target = Path(target).absolute()
    if runtime_use.is_managed_runtime_location(target) and initialize is None:
        raise ValueError('managed runtime creation requires its ownership initializer')
    with control_directory(target.parent, create=True, trusted=True):
        if file_probe.path_exists(target, follow_symlinks=False):
            raise FileExistsError(f'runtime creation requires a new directory: {target}')
        create_private_directory(target)
        with control_directory(target, private=True):
            if initialize is not None:
                initialize(target)
            with private_uv_project() as project, TemporaryFile() as transcript:
                command = [
                    require_uv(sys.executable), 'venv', '--relocatable', '--allow-existing',
                    '--no-python-downloads', '--python', sys.executable, str(target),
                ]
                result = runtime_use.runtime_run(
                    command, stdout=transcript, stderr=subprocess.STDOUT, check=False,
                    runtime_roots=(target,),
                    env={**child_environment(), 'UV_PROJECT': str(project), 'UV_VENV_CLEAR': 'false'},
                    **no_window_kwargs(),
                )
                if result.returncode:
                    detail = failure_output(transcript)
                    raise RuntimeError(f'runtime creation failed (exit {result.returncode})' +
                                       (f'\n{detail}' if detail else ''))


def install_packages(python_executable: str, requirements: tuple[str, ...], *,
                     timeout: float | None = None, compile: bool = False) -> None:
    """Install into an explicit runtime with uv.

    uv links unchanged distributions from its cache, compiles bytecode when
    ``compile`` asks for it, and resolves against its own index settings
    (``UV_INDEX_URL``, explicit and user/system ``uv.toml``). Workspace
    discovery is anchored in a private empty project. Local wheels arrive as
    the caller's private copies, so the installer reads no shared file.
    Accelerator preparation uses its own shorter bound. An installer failure
    never retries with different resolution semantics.
    """
    command = [
        require_uv(python_executable), 'pip', 'install', *(['--compile-bytecode'] if compile else []),
        '--python', python_executable, *requirements,
    ]
    with private_uv_project() as project, TemporaryFile() as transcript:
        env = {**child_environment(), 'UV_PROJECT': str(project)}
        try:
            result = runtime_use.runtime_run(
                command, stdout=transcript, stderr=subprocess.STDOUT,
                runtime_roots=(Path(python_executable).parent.parent,),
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
