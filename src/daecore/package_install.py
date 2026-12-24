"""Create runtimes and install into them: the one owner of how packages land.

Every path that makes a runtime goes through here, in a handover's small environment as
well as inside a runtime.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from daecore import file_probe, runtime_enrollment, runtime_use
from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.private_files import control_directory, create_private_directory
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.environment import child_environment
from daecore.relay_support.runtime_selection import installed_sites
from daecore.relay_support.spawn_broker import find_executable
from daecore.runtime_contracts import unused_package_files
from daecore.subprocesses import failure_output, no_window_kwargs
from daecore.tree_copy import remove_control_file, remove_control_tree

#: The locked lists this release builds its runtime from.
RELEASE_LISTS = Path(__file__).with_name('_release')


#: The package cache managed runtimes install from, inside their ``runtime`` folder.
PACKAGE_CACHE_NAME = 'uv-cache'
# Cached files no runtime uses may add up to this much before cleanup clears the cache.
_UNUSED_CACHE_BUDGET = 2 * 1024 ** 3
_CACHE_CLEAN_SECONDS = 300
# The packages whose cached copies cleanup has taken unused files from, and which files.
_CACHED_LEFT_OUT = 'daecore-left-out.json'
# Files Daecore fetched from inside packages itself, in the same cache, so that its cleanup covers them.
_FETCHED_FILES = 'daecore-files'
_RESTORE_SECONDS = 900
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
    A managed runtime then leaves out the package files this release never loads.
    """
    runtime = Path(python_executable).parent.parent
    _fetch_whole_again(runtime, uv=uv)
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
    _leave_out_unused_files(runtime)


def overlay_download_bytes(mode: str) -> int:
    """What one accelerator mode's packages download on this platform, beyond the base list. 0 when nothing says so."""
    sizes = RELEASE_LISTS / f'overlay-{mode}.sizes'
    if not file_probe.path_is_file(sizes):
        return 0
    rows = (line.split() for line in sizes.read_text(encoding='utf-8').splitlines())
    return next((int(size) for size, system in rows if system == sys.platform), 0)


def install_overlay(python_executable: str, mode: str, *, timeout: float | None = None) -> None:
    """Add one accelerator mode's locked packages to a runtime that holds the base list.

    The base list is already what CPU mode needs. A managed runtime leaves out the files
    this release never loads, as in :func:`install_runtime`, and does not download the large ones.
    """
    runtime = Path(python_executable).parent.parent
    _fetch_whole_again(runtime)
    lock = RELEASE_LISTS / ('runtime.lock' if mode == 'cpu' else f'overlay-{mode}.lock')
    try:
        _install_in_part(python_executable, lock.with_suffix('.records'), seconds=timeout or _RESTORE_SECONDS)
    except Exception as exc:  # noqa: BLE001 - uv installs the whole packages next, whatever went wrong here
        stderr_note(f'daecore: could not fetch single package files, so whole packages are downloaded: {exc}')
    install_packages(python_executable, ('--require-hashes', '-r', str(lock)), timeout=timeout)
    _leave_out_unused_files(runtime)


def _install_in_part(python_executable: str, pins: Path, *, seconds: float) -> None:
    """Install the packages of which this release uses little, so that uv finds them and downloads nothing for them."""
    runtime = Path(python_executable).parent.parent
    cache = package_cache(runtime)
    if cache is None or not file_probe.path_is_file(pins):
        return
    from daecore import partial_packages

    site = next(site for site in installed_sites(runtime) if file_probe.path_is_dir(site))
    packages = [package for package in partial_packages.pinned(pins, unused_package_files())
                if not file_probe.path_exists(site / package.info)]
    wanted = _locked_entries({package.name for package in packages})
    partial_packages.install(
        packages, cache / _FETCHED_FILES, site, seconds=seconds,
        from_cache=lambda: _installed_from_cache(python_executable, wanted),
        addresses=lambda: _package_addresses(python_executable, wanted))


def _installed_from_cache(python_executable: str, wanted: str) -> bool:
    """Whether uv could install the ``wanted`` lock entries from its cache alone."""
    with private_uv_project() as project:
        entries = project / 'wanted.txt'
        entries.write_text(wanted, encoding='utf-8')
        try:
            install_packages(python_executable, ('--offline', '--no-deps', '--require-hashes', '-r', str(entries)))
        except RuntimeError:
            return False
        return True


def _package_addresses(python_executable: str, wanted: str) -> dict[str, str]:
    """Where the index that uv is set up with has each package for this machine, by the package's file name."""
    runtime = Path(python_executable).parent.parent
    command = [require_uv(python_executable), 'pip', 'compile', '--quiet', '--no-deps', '--no-header',
               '--format', 'pylock.toml', '--python', python_executable, 'wanted.txt']
    with private_uv_project() as project:
        (project / 'wanted.txt').write_text(wanted, encoding='utf-8')
        done = runtime_use.runtime_run(command, capture_output=True, runtime_roots=(runtime,), cwd=project, check=True,
                                       env=_installer_environment(runtime), **no_window_kwargs())
    packages = tomllib.loads(done.stdout.decode('utf-8'))['packages']
    addresses = [wheel['url'] for package in packages for wheel in package['wheels']]
    return {address.rpartition('/')[2]: address for address in addresses}


def _unused_in(site: Path) -> list[tuple[str, str]]:
    """The files this release leaves out of each package in ``site``, as (package, path), present or not."""
    try:
        records = [name.split('-')[0] for name in os.listdir(site) if name.endswith('.dist-info')]
    except (FileNotFoundError, NotADirectoryError):
        return []
    installed = {re.sub(r'[-_.]+', '-', name).lower() for name in records}
    return [(package, name) for package, names in unused_package_files().items() if package in installed
            for name in names]


def _unused_in_runtime(runtime: Path) -> list[tuple[str, Path, str]]:
    """The same for a managed runtime, with each package's site-packages folder.

    Nothing for any other environment: whoever made it keeps its packages whole.
    """
    if not runtime_use.is_managed_runtime_location(runtime):
        return []
    # A Linux environment can name one folder twice, as lib and lib64.
    sites = dict.fromkeys(site.resolve() for site in installed_sites(Path(runtime)))
    return [(package, site, name) for site in sites for package, name in _unused_in(site)]


def _remove_unused(site: Path, name: str) -> None:
    if not name.endswith('/'):
        remove_control_file(site / name)
    elif file_probe.path_exists(site / name, follow_symlinks=False):
        remove_control_tree(site / name)


def _leave_out_unused_files(runtime: Path) -> None:
    """Remove the package files this release never loads from a managed runtime just installed.

    Each package's install record stays, so the installer still sees it as installed. A file
    that cannot be removed only keeps its space.
    """
    for _package, site, name in _unused_in_runtime(runtime):
        with suppress(OSError):
            _remove_unused(site, name)


def holds_unused_files(runtime: Path) -> bool:
    """Whether a managed runtime has any file this release leaves out, as after :func:`restore_unused_files`.

    Its models then proved nothing about a runtime without them.
    """
    return any(file_probe.path_exists(site / name) for _package, site, name in _unused_in_runtime(runtime))


def restore_unused_files(runtime: Path) -> bool:
    """Put back the files this release leaves out, for a device whose models do not run without them.

    True when the managed runtime gained any. They come from the locked packages, checked by hash.
    uv links them from its cache, or downloads a package again when cleanup trimmed its cached copy.
    """
    from daecore.operation_files import WorkArea

    runtime = Path(runtime)
    missing = [row for row in _unused_in_runtime(runtime) if not file_probe.path_exists(row[1] / row[2])]
    if not missing:
        return False
    packages = {package for package, _site, _name in missing}
    _fetch_whole_again(runtime, packages)
    restored = False
    with WorkArea(runtime.parent.parent).allocate('package-files', reason='package files put back') as work:
        work.payload.mkdir(mode=0o700)
        wanted, whole = work.payload / 'wanted.txt', work.payload / 'packages'
        wanted.write_text(_locked_entries(packages), encoding='utf-8')
        install_packages(str(runtime_executable(runtime, 'python')),
                         ('--no-deps', '--require-hashes', '--target', str(whole), '-r', str(wanted)),
                         timeout=_RESTORE_SECONDS)
        for _package, site, name in missing:
            if file_probe.path_exists(whole / name):
                (site / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(whole / name, site / name)
                restored = True
    return restored


def _locked_entries(packages: set[str]) -> str:
    """This release's lock entries for ``packages``, with their hashes."""
    locks = (RELEASE_LISTS / 'runtime.lock', *sorted(RELEASE_LISTS.glob('overlay-*.lock')))
    entries = [entry.strip() for lock in locks for entry in re.split(r'\n(?=\S)', lock.read_text(encoding='utf-8'))]
    return '\n'.join(dict.fromkeys(entry for entry in entries if entry.split('==')[0] in packages)) + '\n'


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
            _make_environment(target, python, uv or require_uv(sys.executable))
            if initialize is not None:
                runtime_enrollment.install_runtime_hook(target)


def _make_environment(target: Path, python: str, uv: str) -> None:
    command = [uv, 'venv', '--relocatable', '--allow-existing', '--no-python-downloads', '--python', python, str(target)]
    with private_uv_project() as project, TemporaryFile() as transcript:
        result = runtime_use.runtime_run(
            command, stdout=transcript, stderr=subprocess.STDOUT, check=False, runtime_roots=(target,), cwd=project,
            env={**_installer_environment(target), 'UV_VENV_CLEAR': 'false'}, **no_window_kwargs(),
        )
        if result.returncode:
            raise RuntimeError(_with_output(f'runtime creation failed (exit {result.returncode})', transcript))


def _with_output(message: str, transcript) -> str:
    """``message`` with what the installer printed, when that says anything."""
    detail = failure_output(transcript)
    return f'{message}\n{detail}' if detail else message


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
            raise PackageDownloadError(
                _with_output(f'package installation timed out after {timeout:g} seconds', transcript)) from exc
        if result.returncode:
            # uv uses the same exit code for connection failures and rejected
            # packages. Only explicit transport errors can skip an optional trial.
            failure = PackageDownloadError if _download_interrupted(transcript) else RuntimeError
            raise failure(_with_output(f'package installation failed (exit {result.returncode})', transcript))


def _cached_files(cache: Path) -> Iterator[tuple[bool, os.stat_result]]:
    """Every readable file in the cache, and whether it is part of one of Daecore's own unpacked builds."""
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
            yield mine, info


def _unused_cache_bytes(cache: Path) -> tuple[int, int]:
    """Bytes only the cache names: in Daecore's own unpacked builds, then in every other package.

    uv links a cached file into each runtime that installs it, so a file with a single
    name is held for nothing but a later install. An unreadable entry counts as used.
    """
    unused = {True: 0, False: 0}
    for mine, info in _cached_files(cache):
        if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            unused[mine] += info.st_size
    return unused[True], unused[False]


def _clean_cache(cache: Path, *packages: str, uv: str | None = None) -> None:
    """Have uv drop ``packages``, or everything, from this cache and no other."""
    with private_uv_project() as project:
        subprocess.run(
            [uv or require_uv(sys.executable), 'cache', 'clean', *packages, '--cache-dir', str(cache)],
            cwd=project, env={**child_environment(), 'UV_CACHE_DIR': str(cache)}, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=_CACHE_CLEAN_SECONDS, check=True,
            **no_window_kwargs(),
        )


def _cached_left_out(cache: Path) -> dict[str, list[str]] | None:
    """The files cleanup took from each package's cached copy, or None when that cannot be read."""
    try:
        record = json.loads((cache / _CACHED_LEFT_OUT).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or not all(
            isinstance(names, list) and all(isinstance(name, str) for name in names) for names in record.values()):
        return None
    return record


def _record_left_out(cache: Path, record: dict[str, list[str]]) -> None:
    from daecore._atomic_file import publish_bytes

    publish_bytes(cache / _CACHED_LEFT_OUT, json.dumps(record, indent=1, sort_keys=True).encode('utf-8'))


def _fetch_whole_again(runtime: Path, packages=(), *, uv: str | None = None) -> None:
    """Make uv unpack a package anew where its trimmed cached copy lacks a file this install needs.

    uv links whatever a cached copy holds, so a file a newer release does use would otherwise be
    missing without an error. ``packages`` need every file. A record that cannot be read clears the cache.
    """
    cache = package_cache(runtime)
    if cache is None or (record := _cached_left_out(cache)) == {}:
        return
    if record is None:
        _clean_cache(cache, uv=uv)
        return
    if not (short := _lacking(record, packages)):
        return
    _clean_cache(cache, *short, uv=uv)
    # Read again under the lock, since cleanup may have added to it. Busy or not, a record that
    # still names a package only fetches it once more.
    with suppress(OSError, LockHeldError), _cache_held(cache):
        record = _cached_left_out(cache) or {}
        _record_left_out(cache, {package: names for package, names in record.items() if package not in short})


def _lacking(record: dict[str, list[str]], packages) -> list[str]:
    """The packages whose trimmed copy lacks a file this release uses, and all of ``packages``."""
    unused = unused_package_files()
    return [package for package, names in record.items()
            if package in packages or not set(names) <= set(unused.get(package, ()))]


def _cache_held(cache: Path):
    """uv's own lock on the cache, which every uv command takes, so none reads a package meanwhile.

    uv makes this file writable by every account on Linux and macOS, so that write access is accepted.
    """
    return acquire_lease(cache / '.lock', exclusive=True, create=False, offset=0, others_may_write=True)


def _trim_cached_packages(cache: Path) -> int:
    """Take the files this release leaves out from cached packages, once no runtime links them.

    An older runtime may still use its own names for them, and removing the cache's name would then
    free nothing.
    """
    with _cache_held(cache):
        record = _cached_left_out(cache)
        if record is None:
            return 0  # The next install clears this cache whole.
        found = [(package, unpacked, name, size) for unpacked in sorted(cache.glob('archive-v*/*'))
                 for package, name in _unused_in(unpacked) if (size := _unlinked_bytes(unpacked / name))]
        if found:
            # Recorded first: an interrupted pass then names too much, which only fetches a package again.
            for package, _unpacked, name, _size in found:
                record[package] = sorted({*record.get(package, ()), name})
            _record_left_out(cache, record)
        for _package, unpacked, name, _size in found:
            _remove_unused(unpacked, name)
    return sum(size for *_row, size in found)


def _unlinked_bytes(path: Path) -> int:
    """The size of a cached file or folder that nothing but the cache names, else 0."""
    if file_probe.path_is_dir(path):
        held = [os.lstat(os.path.join(folder, name)) for folder, _children, names in file_probe.path_walk(path)
                for name in names]
    else:
        held = [os.lstat(path)] if file_probe.path_exists(path) else []
    return sum(info.st_size for info in held) if all(info.st_nlink == 1 for info in held) else 0


def _is_own_folder(path: Path) -> bool:
    if file_probe.path_is_symlink(path) or file_probe.path_is_junction(path):
        return False
    return file_probe.path_is_dir(path)


def collect_package_cache(home: Path):
    """Bound the managed runtimes' package cache for the artifact janitor.

    The files this release leaves out of its runtimes leave the cached packages too, once no
    older runtime uses them.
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
    if not _is_own_folder(cache) or file_probe.path_exists(Path(home) / 'runtime-update.json'):
        return ()
    results = []
    try:
        if trimmed := _trim_cached_packages(cache):
            results.append(WorkResult(cache, 'changed', 'package files Daecore does not load left the package cache',
                                      bytes_removed=trimmed))
        own, other = _unused_cache_bytes(cache)
    except (OSError, LockHeldError) as exc:  # uv may be changing the cache; a later pass reads it whole
        return (*results, WorkResult(cache, 'deferred', f'package cache could not be read: {exc}'))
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
