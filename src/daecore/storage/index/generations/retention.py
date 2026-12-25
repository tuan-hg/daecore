"""Remove the index files that nothing serves any more."""
from __future__ import annotations

import stat
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from daecore import file_probe
from daecore.operation_files.results import WorkResult
from daecore.storage.index.generations.lease import GenerationLeaseHeldError, generation_lease
from daecore.storage.index.pointer import (
    GenerationActivationError,
    Pointer,
    logical_index_base,
    read_pointer,
)

# Current + one predecessor, which lets a process that opened it just before a
# flip finish. A pointer-relative unserved candidate is also protected.
DEFAULT_KEEP = 2
# How long the predecessor outlives the flip that replaced it. Nothing serves it
# again: an update restores from its own copy, and recovery finishes the selected
# generation. The day leaves room to look into a build that published badly.
PREDECESSOR_GRACE_SECONDS = 24 * 60 * 60


def prune_generations(base: str | Path, *, keep: int = DEFAULT_KEEP) -> int:
    """Remove superseded generation files and return how many files went.

    The ``keep`` newest generations stay, and so do the selected one and its
    next unserved candidate, whatever their numbers. Generations older than the
    selected one leave once it has been selected for
    :data:`PREDECESSOR_GRACE_SECONDS`; a pointer dated in the future keeps them.
    The bare ``index.db`` is retired too once a pointer exists. A file that is
    held open is skipped and goes with a later prune: this never blocks or
    fails a build that already committed.

    While the pointer is unusable, reads refuse every generation, so the copies
    are dead weight and must not starve the recovery build of disk. Only the
    newest survives then, because a recovery build may be writing it: prune is
    not guaranteed the generation lease.
    """
    from daecore.testing.crashpoints import crashpoint

    crashpoint('generation-prune-pre')
    return sum(result.status == 'removed' for result in _prune(Path(base), keep=keep))


def collect_generation_artifacts(base: Path, *, seconds: float = 2.0) -> Iterator[WorkResult]:
    """Retry numeric retirement under the same builder and reader boundaries."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.private_files import control_directory

    require_operation_authority(Authority.INDEX_GENERATION, Effect.DESTROY)
    base = Path(base).absolute()
    if not file_probe.path_exists(base.parent):
        return
    deadline = time.monotonic() + seconds
    try:
        with control_directory(base.parent, trusted=True), generation_lease(base):
            yield from _prune(base, deadline=deadline)
    except GenerationLeaseHeldError:
        yield WorkResult(base, 'deferred', 'an index builder or recovery operation still owns the generation lease')
    except Exception as exc:  # noqa: BLE001 - one index owner must not suppress other cleanup
        yield WorkResult(base, 'failed', f'numeric generation cleanup: {exc}')


def _prune(base: Path, *, keep: int = DEFAULT_KEEP, deadline: float | None = None) -> Iterator[WorkResult]:
    try:
        selection = _selection(base)
    except OSError as exc:
        yield WorkResult(base, 'failed', f'numeric generation cleanup: {exc}')
        return
    if selection is None:
        return

    def still_selected() -> bool:
        return _selection(base) == selection

    for path in _superseded(base, selection, keep):
        if _is_past(deadline):
            yield WorkResult(path, 'deferred', 'numeric generation cleanup will continue on the next maintenance pass')
            return
        yield from remove_generation_family(base, path, authorize=still_selected, deadline=deadline)
    for primary in sorted({path.with_name(path.name[:-4]) for path in orphaned_generation_sidecars(base)}):
        yield from remove_generation_family(
            base, primary, deadline=deadline,
            authorize=lambda primary=primary: still_selected() and not file_probe.path_exists(primary))


def _selection(base: Path) -> Pointer | str | None:
    """What the pointer selects, ``'unusable'``, or None before the first build published one."""
    try:
        return read_pointer(base)
    except GenerationActivationError:
        return 'unusable'


def _superseded(base: Path, selection: Pointer | str, keep: int) -> list[Path]:
    generations = sorted(numeric_generations(base))
    if isinstance(selection, str):
        return [path for _number, path in generations[:-1]] + [base]
    survivors = {number for number, _path in generations[-max(keep, 1):]}
    if time.time() - selection.created_at >= PREDECESSOR_GRACE_SECONDS:
        survivors = {number for number in survivors if number > selection.generation}
    # An irregular higher residue must not evict the next resumable target.
    survivors |= {selection.generation, selection.generation + 1}
    return [path for number, path in generations if number not in survivors] + [base]


def _is_past(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _numbered(base: Path) -> Iterator[tuple[str, Path]]:
    """Every file named after a generation of this index, with what follows ``.gen-`` in its name."""
    prefix = base.name + '.gen-'
    for path in file_probe.path_glob(base.parent, prefix + '*'):
        yield path.name[len(prefix):], path


def numeric_generations(base: str | Path) -> list[tuple[int, Path]]:
    """Each numbered index file with its number. A side file or a staged file is none."""
    return [(int(tail), path) for tail, path in _numbered(Path(base)) if tail.isdigit()]


def orphaned_generation_sidecars(base: str | Path) -> list[Path]:
    """List generation WAL/SHM sidecars whose database file is absent."""
    return [path for tail, path in _numbered(Path(base))
            if tail.endswith(('-wal', '-shm')) and tail[:-4].isdigit()
            and not file_probe.path_exists(path.with_name(path.name[:-4]))]


def remove_generation_family(base: Path, victim: Path, *, authorize: Callable[[], bool] | None = None,
                             deadline: float | None = None) -> Iterator[WorkResult]:
    """Remove one index file with its side files while no reader holds it, side files first.

    The bare file name is what a later cleanup looks for, so it goes last: any
    member that must stay ends the removal, and the rest is tried again later.
    """
    from daecore._exclusive_lock import LockHeldError
    from daecore.private_files import control_directory
    from daecore.storage.index.shared_generations import protect_index_removal

    members = [victim.with_name(victim.name + suffix) for suffix in ('-wal', '-shm', '')]
    try:
        before = {path: _identity(path) for path in members}
        if not any(before.values()):
            yield WorkResult(victim, 'absent', 'generation family was already removed')
            return
        with control_directory(victim.parent, trusted=True), protect_index_removal(base, victim):
            for path in members:
                stays = _why_it_stays(base, victim, authorize, deadline)
                result = WorkResult(path, *stays) if stays else _remove(path, before[path])
                if result is None:
                    continue
                yield result
                if result.status != 'removed':
                    return
    except LockHeldError:
        yield WorkResult(victim, 'deferred', 'an index reader still holds a shared payload root')
    except Exception as exc:  # noqa: BLE001 - uncertainty retains this family and permits independent progress
        yield WorkResult(victim, 'failed', f'generation family ownership could not be verified: {exc}')


def _identity(path: Path) -> tuple[int, int, int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise OSError(f'index family member is linked or not a regular file: {path}')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _why_it_stays(base: Path, victim: Path, authorize: Callable[[], bool] | None,
                  deadline: float | None) -> tuple[str, str] | None:
    """The status and the reason of a family that must not go now, or None."""
    from daecore.storage.index.diagnostics import source_blocker

    if _is_past(deadline):
        return 'deferred', 'generation family cleanup budget reached'
    if authorize is not None and not authorize():
        return 'retained', 'generation selection changed before removal'
    if victim != base and logical_index_base(victim) == base and (blocker := source_blocker(base, victim)):
        return 'retained', blocker
    return None


def _remove(path: Path, seen: tuple[int, int, int, int] | None) -> WorkResult | None:
    """Remove one member unless it changed since ``seen``. None when it is gone already."""
    current = _identity(path)
    if current is None:
        return None
    if current != seen:
        return WorkResult(path, 'changed', 'generation family member changed before removal')
    try:
        path.unlink()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return WorkResult(path, 'failed', f'generation family retained for retry: {exc}')
    return WorkResult(path, 'removed', 'superseded generation family member removed', bytes_removed=current[2],
                      kind='index_generation')
