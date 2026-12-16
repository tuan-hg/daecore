"""Create runtimes and install into them: the one owner of how packages land.

Every path that makes a runtime goes through here, in a handover's small environment as
well as inside a runtime.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from daecore import file_probe, runtime_enrollment, runtime_use
from daecore.private_files import control_directory, create_private_directory
from daecore.relay_support.environment import child_environment
from daecore.relay_support.spawn_broker import find_executable
from daecore.subprocesses import failure_output, no_window_kwargs

#: The locked lists this release builds its runtime from.
RELEASE_LISTS = Path(__file__).with_name('_release')


#: The package cache managed runtimes install from, inside their ``runtime`` folder.
PACKAGE_CACHE_NAME = 'uv-cache'
# Cached files no runtime uses may add up to this much before cleanup clears the cache.
_UNUSED_CACHE_BUDGET = 2 * 1024 ** 3
_CACHE_CLEAN_SECONDS = 300
_OWN_BUILD = re.compile(r'daecore(_core)?-[^-]+\.dist-info')


class PackageDownloadError(RuntimeError):
    """The installer could not reach the package source or finish the transfer."""


def runtime_executable(venv_root: Path, name: str) -> Path:
    """Resolve a runtime's script with the platform's one directory/suffix rule."""
    directory, suffix = ('Scripts', '.exe') if os.name == 'nt' else ('bin', '')
    return venv_root / directory / f'{name}{suffix}'


def package_cache(runtime: Path) -> Path | None:
    """Where uv keeps packages for ``runtime``'s installs, or None to leave uv's own choice.

    A managed runtime's cache sits beside it. They then share a volume, so uv links each
    file into the runtime and it takes its space once, and Daecore owns the folder, so
    cleanup can bound it. A ``UV_CACHE_DIR`` the operator set wins, and a runtime anywhere
    else keeps uv's cache, which is not Daecore's to manage.
    """
    if os.environ.get('UV_CACHE_DIR') or not runtime_use.is_managed_runtime_location(runtime):
        return None
    return Path(runtime).absolute().parent / PACKAGE_CACHE_NAME


def _installer_environment(runtime: Path) -> dict[str, str]:
    cache = package_cache(runtime)
    return {**child_environment(), **({} if cache is None else {'UV_CACHE_DIR': str(cache)})}


def install_wheels(python_executable: str, artifacts, *, uv: str | None = None) -> None:
    """Install exactly these wheels, keeping private copies alive for the child installer."""
    with TemporaryDirectory(prefix='daecore-install-', ignore_cleanup_errors=True) as staging:
        copies = tuple(str(shutil.copy2(artifact, Path(staging) / Path(artifact).name)) for artifact in artifacts)
        # Staging protects the wheel input. Its installed relay must also be
        # independent of uv's unpacked cache, just as on a published install.
        install_packages(python_executable, ('--no-deps', '--link-mode', 'copy', *copies), compile=True, uv=uv)


def install_runtime(python_executable: str, *, requirement: str | None = None, wheels=(),
                    lists: Path = RELEASE_LISTS, uv: str | None = None) -> None:
    """The one locked install: every dependency by hash, then Daecore itself alone.

    A published release takes the core from its lock and Daecore by ``requirement``. A
    source build or a kept release passes its own ``wheels``, and a core among them
    replaces the lock's. A tree with no compiled source builds none and keeps the lock's.
    """
    own_core = any(Path(wheel).name.startswith('daecore_core-') for wheel in wheels)
    locked = ('-r', str(lists / 'runtime.lock'), *(() if own_core else ('-r', str(lists / 'core.lock'))))
    install_packages(python_executable, ('--require-hashes', *locked), compile=True, uv=uv)
    if wheels:
        install_wheels(python_executable, wheels, uv=uv)
    else:
        # A platform app needs its compiled relay. Never build a missing
        # wheel from source or link its program to the installer cache.
        options = ('--only-binary', 'daecore', '--link-mode', 'copy') if file_probe.path_is_dir(
            lists.parent / '_relay'
        ) else ()
        install_packages(python_executable, ('--no-deps', *options, requirement), compile=True, uv=uv)


def install_overlay(python_executable: str, mode: str, *, timeout: float | None = None) -> None:
    """Add one accelerator mode's locked packages to a runtime that holds the base list.

    The base list is already what CPU mode needs.
    """
    name = 'runtime.lock' if mode == 'cpu' else f'overlay-{mode}.lock'
    install_packages(python_executable, ('--require-hashes', '-r', str(RELEASE_LISTS / name)), timeout=timeout)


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
    """An empty folder to run uv from, so it reads no ``uv.toml`` or ``[tool.uv]``
    from the operator's current folder or the folders above it. User, system and
    environment settings still apply. Resolution stays explicit on each command,
    because a ``UV_RESOLUTION`` of ``lowest`` would otherwise pick an older package.

    Removing the folder is best effort: a helper the stopped installer started can
    still hold it, and Windows then refuses to delete it. That leaves an empty
    scratch folder in the temporary directory instead of replacing the
    installer's own result or error with the removal's."""
    with TemporaryDirectory(prefix='daecore-installer-', ignore_cleanup_errors=True) as directory:
        project = Path(directory)
        (project / 'uv.toml').write_text('', encoding='utf-8')
        (project / 'pyproject.toml').write_text(
            '[project]\nname = "daecore-installer"\nversion = "0"\n[tool.uv.workspace]\nmembers = []\n',
            encoding='utf-8',
        )
        yield project


def create_runtime(target: Path, *, initialize: Callable[[Path], None] | None = None,
                   python: str | None = None, uv: str | None = None) -> None:
    """Create a private portable environment with ownership before its first child.

    Managed environments require their runtime owner's initializer, called
    under directory custody before uv can fail or start populating the tree.
    The child then holds the enrolled runtime's process pin through exit.
    ``python`` is the interpreter the runtime runs on, by default this one.
    """
    target = Path(target).absolute()
    python = python or sys.executable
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
                    uv or require_uv(sys.executable), 'venv', '--relocatable', '--allow-existing',
                    '--no-python-downloads', '--python', python, str(target),
                ]
                result = runtime_use.runtime_run(
                    command, stdout=transcript, stderr=subprocess.STDOUT, check=False,
                    runtime_roots=(target,), cwd=project,
                    env={**_installer_environment(target), 'UV_VENV_CLEAR': 'false'},
                    **no_window_kwargs(),
                )
                if result.returncode:
                    detail = failure_output(transcript)
                    raise RuntimeError(f'runtime creation failed (exit {result.returncode})' +
                                       (f'\n{detail}' if detail else ''))
            if initialize is not None:
                runtime_enrollment.install_runtime_hook(target)


def _download_interrupted(transcript) -> bool:
    """Use the installer's final cause, excluding earlier warnings and our local diagnostic paths."""
    end = transcript.seek(0, os.SEEK_END)
    transcript.seek(max(0, end - 4000))
    tail = transcript.read().decode('utf-8', errors='replace').strip().casefold()
    if not tail or 'hash mismatch' in tail:
        return False
    cause = tail.splitlines()[-1].lstrip(' ╰─▶')
    return cause.startswith(('error sending request for url', 'failed to lookup address', 'connection refused',
                             'connection reset', 'connection timed out', 'network is unreachable', 'operation timed out'))


def install_packages(python_executable: str, requirements: tuple[str, ...], *,
                     timeout: float | None = None, compile: bool = False, uv: str | None = None) -> None:
    """Install into an explicit runtime with uv.

    uv links unchanged distributions from its cache, compiles bytecode when
    ``compile`` asks for it, and resolves against its own index settings
    (``UV_INDEX_URL``, explicit and user/system ``uv.toml``). It runs from a
    private empty folder and always takes the highest version it may. Local
    wheels arrive as the caller's private copies, so the installer reads no
    shared file. Accelerator preparation uses its own shorter bound. An
    installer failure never retries with different resolution semantics.
    """
    command = [
        uv or require_uv(python_executable), 'pip', 'install', '--resolution', 'highest',
        *(['--compile-bytecode'] if compile else []), '--python', python_executable, *requirements,
    ]
    with private_uv_project() as project, TemporaryFile() as transcript:
        try:
            result = runtime_use.runtime_run(
                command, stdout=transcript, stderr=subprocess.STDOUT,
                runtime_roots=(Path(python_executable).parent.parent,), cwd=project,
                timeout=timeout, check=False,
                env=_installer_environment(Path(python_executable).parent.parent), **no_window_kwargs(),
            )
        except subprocess.TimeoutExpired as exc:
            detail = failure_output(transcript)
            raise PackageDownloadError(f'package installation timed out after {timeout:g} seconds' +
                                       (f'\n{detail}' if detail else '')) from exc
        if result.returncode:
            interrupted = _download_interrupted(transcript)
            detail = failure_output(transcript)
            # uv uses the same exit code for connection failures and rejected
            # packages. Only explicit transport errors can skip an optional trial.
            message = f'package installation failed (exit {result.returncode})' + (f'\n{detail}' if detail else '')
            if interrupted:
                raise PackageDownloadError(message)
            raise RuntimeError(message)


def _unused_cache_bytes(cache: Path) -> tuple[int, int]:
    """Bytes only the cache names: in Daecore's own unpacked builds, then in every other package.

    uv links a cached file into each runtime that installs it, so a file with a single
    name is held for nothing but a later install. An unreadable entry counts as used.
    """
    own = other = 0
    builds: list[str] = []
    for folder, children, files in file_probe.path_walk(cache):
        mine = any(folder.startswith(build) for build in builds)
        if not mine and any(_OWN_BUILD.fullmatch(name) for name in children):
            builds.append(folder + os.sep)
            mine = True
        for name in files:
            try:
                info = os.lstat(os.path.join(folder, name))
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                if mine:
                    own += info.st_size
                else:
                    other += info.st_size
    return own, other


def _clean_cache(cache: Path, *packages: str) -> None:
    """Have uv drop ``packages``, or everything, from this cache and no other."""
    with private_uv_project() as project:
        subprocess.run(
            [require_uv(sys.executable), 'cache', 'clean', *packages, '--cache-dir', str(cache)],
            cwd=project, env={**child_environment(), 'UV_CACHE_DIR': str(cache)}, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=_CACHE_CLEAN_SECONDS, check=True,
            **no_window_kwargs(),
        )


def collect_package_cache(home: Path):
    """Bound the managed runtimes' package cache for the artifact janitor.

    Daecore's own builds are unpacked once per update and never installed again, so they
    leave the cache, the current one included: uv links no install record, which keeps a
    few of its bytes unused. Other packages nothing uses stay for the next update to
    link, until they pass the budget; the whole cache then goes, and that update
    downloads what it needs again. Files a runtime uses keep their space either way,
    under the runtime's own names for them. Nothing is judged while an update is
    pending, because its new runtime may not have linked its files yet.
    """
    from daecore.operation_files import WorkResult

    cache = Path(home) / 'runtime' / PACKAGE_CACHE_NAME
    if (file_probe.path_is_symlink(cache) or file_probe.path_is_junction(cache) or not file_probe.path_is_dir(cache)
            or file_probe.path_exists(Path(home) / 'runtime-update.json')):
        return ()
    try:
        own, other = _unused_cache_bytes(cache)
    except OSError as exc:  # uv may be changing the cache; a later pass reads it whole
        return (WorkResult(cache, 'deferred', f'package cache could not be read: {exc}'),)
    results = []
    for size, packages, reason in (
        (own, ('daecore', 'daecore-core'), 'Daecore builds left the package cache; a runtime keeps the files it uses'),
        (other if other > _UNUSED_CACHE_BUDGET else 0, (), 'cached packages no runtime uses passed their budget'),
    ):
        if not size:
            continue
        try:
            _clean_cache(cache, *packages)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            results.append(WorkResult(cache, 'failed', f'package cache cleanup: {exc}'))
            break
        results.append(WorkResult(cache, 'changed', reason, bytes_removed=size))
    return tuple(results)
