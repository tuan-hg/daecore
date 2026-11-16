"""Current runtime layout and selector changes for a verified home copy."""
from __future__ import annotations

import re
import stat
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.file_read import read_bounded_regular
from daecore.package_install import PACKAGE_CACHE_NAME, runtime_executable
from daecore.relay_support.runtime_selection import read_runtime_pointer
from daecore.tree_copy import CopiedPathChange


def _runtime_roots(source: Path) -> tuple[Path, ...]:
    root = Path(source) / 'runtime'
    if not file_probe.path_exists(root, follow_symlinks=False):
        return ()
    if file_probe.path_is_symlink(root) or file_probe.path_is_junction(root) or not file_probe.path_is_dir(root):
        raise OSError('the runtime directory is not a physical directory')
    runtimes = []
    for candidate in sorted(root.iterdir()):
        if not runtime_use.is_managed_runtime_location(candidate):
            continue
        runtime_use.runtime_directory_identity(candidate)
        if runtime_use.runtime_use_record(candidate) is None:
            raise OSError(f'runtime process ownership is unavailable: {candidate}')
        runtimes.append(candidate)
    return tuple(runtimes)


def _bytecode_caches(root: Path) -> frozenset[str]:
    excluded = set()
    for directory, children, _files in file_probe.path_walk(root):
        if '__pycache__' not in children:
            continue
        cache = Path(directory) / '__pycache__'
        if file_probe.path_is_symlink(cache) or file_probe.path_is_junction(cache):
            continue
        entries = tuple(cache.iterdir())
        if all(re.fullmatch(r'.+\.cpython-\d+(?:\.opt-\d+)?\.pyc', path.name)
               and stat.S_ISREG(path.lstat().st_mode) for path in entries):
            excluded.add(cache.relative_to(root).as_posix())
            children.remove('__pycache__')
    return frozenset(excluded)


def runtime_copy_exclusions(source: Path) -> frozenset[str]:
    """Only wholly recognizable Python bytecode caches and the package cache are disposable here.

    A copy would not share files with the copied runtimes, so the cache would take its
    space a second time; the next install at the new home fills a fresh one.
    """
    excluded = {
        (runtime.relative_to(source) / cache).as_posix()
        for runtime in _runtime_roots(source) for cache in _bytecode_caches(runtime)
    }
    packages = Path(source) / 'runtime' / PACKAGE_CACHE_NAME
    if file_probe.path_is_dir(packages, follow_symlinks=False) and not file_probe.path_is_junction(packages):
        excluded.add(packages.relative_to(source).as_posix())
    return frozenset(excluded)


def require_relocation_execution(source: Path, target: Path, original_fingerprint: str) -> None:
    """Recovery may execute from the original package or its exact runtime copy.

    Location is deliberately part of daemon identity. Relocation can prove
    this one location change without weakening identity checks for other
    maintenance operations or accepting an arbitrary same-version install.
    """
    from daecore.daemon.identity import runtime_fingerprint, runtime_fingerprint_for_install
    from daecore.operations.tree_snapshot import tree_snapshot_entries

    current = runtime_fingerprint()
    if current == original_fingerprint:
        return
    for original in relocation_runtimes(source):
        copied = target / original.relative_to(source)
        if (runtime_fingerprint_for_install(original) != original_fingerprint
                or runtime_fingerprint_for_install(copied) != current):
            continue
        before = tree_snapshot_entries(original, label='original runtime',
                                       excluded_relative_paths=_bytecode_caches(original))
        after = tree_snapshot_entries(copied, label='copied runtime',
                                      excluded_relative_paths=_bytecode_caches(copied))
        if before == after:
            return
    raise OSError('recovery is not running from the original runtime or its verified relocation copy')


def relocation_runtimes(source: Path) -> tuple[Path, ...]:
    """Validate every managed environment without starting or changing it."""
    from ._seed_launcher import recorded_seed_venv

    seed = recorded_seed_venv()
    if seed is not None and Path(seed).resolve().is_relative_to(source.resolve()):
        raise OSError('the stable launcher must remain outside the relocated home')
    root = Path(source) / 'runtime'
    runtimes = _runtime_roots(source)
    for candidate in runtimes:
        configuration = read_bounded_regular(candidate / 'pyvenv.cfg', max_bytes=16384).decode('utf-8')
        settings = dict(line.split('=', 1) for line in configuration.splitlines() if '=' in line)
        settings = {key.strip(): value.strip() for key, value in settings.items()}
        if settings.get('relocatable') != 'true':
            raise OSError(f'runtime layout cannot be relocated: {candidate}; create a current runtime with daecore update')
        base = settings.get('home')
        if base is None or Path(base).resolve().is_relative_to(Path(source).resolve()):
            raise OSError(f'runtime base interpreter must remain outside the relocated home: {candidate}')
        if not file_probe.path_is_file(runtime_executable(candidate, 'python')):
            raise OSError(f'runtime interpreter is missing: {candidate}')
    for name in ('current', 'current.rollback'):
        pointer = root / name
        if not file_probe.path_exists(pointer, follow_symlinks=False):
            continue
        selected = read_runtime_pointer(pointer, max_bytes=4096)
        if selected is None or selected not in runtimes:
            raise OSError(f'runtime selector is unreadable or outside the copied runtimes: {pointer}')
    return runtimes


def runtime_relocation_changes(source: Path, target: Path) -> tuple[CopiedPathChange, ...]:
    """Keep pointer representation while selecting the copied environments."""
    from daecore.daemon.update.state import relocation_state_change
    from daecore.inference.profile import relocation_profile_change

    runtimes = relocation_runtimes(source)
    changes = []
    for name in ('current', 'current.rollback'):
        pointer = source / 'runtime' / name
        selected = read_runtime_pointer(pointer, max_bytes=4096)
        if selected is None:
            continue
        destination = target / selected.relative_to(source)
        relative = pointer.relative_to(source).as_posix()
        changes.append(
            CopiedPathChange(relative, symlink_target=str(destination))
            if file_probe.path_is_symlink(pointer)
            else CopiedPathChange(relative, contents=str(destination).encode('utf-8'))
        )
    for owner_change in (relocation_state_change(source, target, runtimes),
                         relocation_profile_change(source, target, runtimes)):
        if owner_change is not None:
            changes.append(owner_change)
    return tuple(changes)
