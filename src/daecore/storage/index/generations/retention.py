"""Remove the index files that nothing serves any more."""
from __future__ import annotations

import stat
import time
from pathlib import Path

from daecore import file_probe
from daecore.storage.index import pointer as _pointer
from daecore.storage.index.generations.lease import GenerationLeaseHeldError, generation_lease
from daecore.storage.index.pointer import GenerationActivationError

# Current + one predecessor, which lets a process that opened it just before a
# flip finish. A pointer-relative unserved candidate is also protected.
DEFAULT_KEEP = 2
# How long the predecessor outlives the flip that replaced it. Nothing serves it
# again: an update restores from its own copy, and recovery finishes the selected
# generation. The day leaves room to look into a build that published badly.
PREDECESSOR_GRACE_SECONDS = 24 * 60 * 60


def prune_generations(base: str | Path, *, keep: int = DEFAULT_KEEP) -> int:
    """Reclaim superseded generation files; returns the count removed.

    Keeps the ``keep`` newest generations, the selected one and its next
    unserved candidate regardless of numbering. Generations older than the
    selected one leave once it has been selected for
    :data:`PREDECESSOR_GRACE_SECONDS`; a pointer dated in the future keeps
    them. Once a pointer exists the direct bare
    ``index.db`` and its sidecars are retired too. Every unlink
    is best-effort: a file held open (Windows sharing violation) is skipped
    silently and reclaimed by a later prune — pruning never blocks or fails a
    build that already committed.

    Within one victim the sidecars go before the database file, and a held
    sidecar aborts that victim: rediscovery keys on the bare generation
    filename, so deleting it while a sidecar lingered would orphan the sidecar
    permanently. Sidecars already orphaned that way are swept independently.

    While generations are activated but the pointer is unusable, reads fail
    closed — nothing can serve ANY generation until a verified rebuild heals
    the pointer, so superseded copies are dead weight and must not starve the
    recovery build of disk. In that state the newest numeric generation alone
    survives (a recovery build may be writing it; prune is not guaranteed the
    generation lease) and everything else, the forbidden base file included,
    is reclaimed.
    """
    from daecore.testing.crashpoints import crashpoint

    crashpoint('generation-prune-pre')
    return sum(result.status == 'removed' for result in _prune_generation_results(Path(base), keep=keep))


def _prune_state(base: Path):
    try:
        return _pointer.read_pointer(base), False
    except GenerationActivationError:
        return None, True


def _prune_generation_results(base: Path, *, keep: int = DEFAULT_KEEP, deadline=None):
    from daecore.operation_files import WorkResult

    state = _prune_state(base)
    pointer, unusable = state
    if pointer is None and not unusable:
        return
    generations = numeric_generations(base)
    if unusable:
        doomed = [path for _number, path in sorted(generations)[:-1]]
    else:
        survivors = {number for number, _path in sorted(generations, reverse=True)[:max(keep, 1)]}
        if time.time() - pointer.created_at >= PREDECESSOR_GRACE_SECONDS:
            survivors = {number for number in survivors if number > pointer.generation}
        # An irregular higher residue must not evict the next resumable target.
        survivors.update((pointer.generation, pointer.generation + 1))
        doomed = [path for number, path in generations if number not in survivors]
    doomed.append(base)
    for path in doomed:
        if deadline is not None and time.monotonic() >= deadline:
            yield WorkResult(path, 'deferred', 'numeric generation cleanup will continue on the next maintenance pass')
            return
        yield from remove_generation_family(base, path, authorize=lambda: _prune_state(base) == state,
                                             deadline=deadline)
    primaries = {path.with_name(path.name[:-4]) for path in orphaned_generation_sidecars(base)}
    for primary in sorted(primaries):
        yield from remove_generation_family(
            base, primary, authorize=lambda primary=primary: _prune_state(base) == state and not file_probe.path_exists(primary),
            deadline=deadline,
        )


def collect_generation_artifacts(base: Path, *, seconds: float = 2.0):
    """Retry numeric retirement under the same builder and reader boundaries."""
    from daecore.operation_files import WorkResult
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
            yield from _prune_generation_results(base, deadline=deadline)
    except GenerationLeaseHeldError:
        yield WorkResult(base, 'deferred', 'an index builder or recovery operation still owns the generation lease')
    except Exception as exc:  # noqa: BLE001 - one index owner must not suppress other cleanup
        yield WorkResult(base, 'failed', f'numeric generation cleanup: {exc}')


def numeric_generations(base: str | Path) -> list[tuple[int, Path]]:
    """List bare numbered generations using the prune/doctor predicate."""
    base = Path(base)
    prefix = base.name + '.gen-'
    out: list[tuple[int, Path]] = []
    for cand in file_probe.path_glob(base.parent, base.name + '.gen-*'):
        tail = cand.name[len(prefix):]
        # Sidecars ('0007-wal') and temps fail isdigit — only bare generations pass.
        if tail.isdigit():
            out.append((int(tail), cand))
    return out


def remove_generation_family(base: Path, victim: Path, *, authorize=None, deadline=None):
    """Remove one exact family under root leases, keeping sidecar retry anchors."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.operation_files import WorkResult
    from daecore.private_files import control_directory
    from daecore.storage.index.diagnostics import source_blocker
    from daecore.storage.index.shared_generations import protect_index_removal

    def identity(path):
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise OSError(f'index family member is linked or not a regular file: {path}')
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    members = (_wal(victim), _shm(victim), victim)
    try:
        before = {path: identity(path) for path in members}
        if not any(before.values()):
            yield WorkResult(victim, 'absent', 'generation family was already removed')
            return
        with control_directory(victim.parent, trusted=True), protect_index_removal(base, victim):
            for path in members:
                if deadline is not None and time.monotonic() >= deadline:
                    yield WorkResult(path, 'deferred', 'generation family cleanup budget reached')
                    return
                if authorize is not None and not authorize():
                    yield WorkResult(path, 'retained', 'generation selection changed before removal')
                    return
                if victim != base and _pointer.logical_index_base(victim) == base:
                    blocker = source_blocker(base, victim)
                    if blocker:
                        yield WorkResult(path, 'retained', blocker)
                        return
                current = identity(path)
                if current is None:
                    continue
                if current != before[path]:
                    yield WorkResult(path, 'changed', 'generation family member changed before removal')
                    return
                try:
                    path.unlink()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    yield WorkResult(path, 'failed', f'generation family retained for retry: {exc}')
                    return
                yield WorkResult(path, 'removed', 'superseded generation family member removed',
                                 bytes_removed=current[2], kind='index_generation')
    except LockHeldError:
        yield WorkResult(victim, 'deferred', 'an index reader still holds a shared payload root')
    except Exception as exc:  # noqa: BLE001 - uncertainty retains this family and permits independent progress
        yield WorkResult(victim, 'failed', f'generation family ownership could not be verified: {exc}')


def orphaned_generation_sidecars(base: str | Path) -> list[Path]:
    """List generation WAL/SHM sidecars whose database file is absent."""
    base = Path(base)
    out: list[Path] = []
    prefix = base.name + '.gen-'
    for cand in file_probe.path_glob(base.parent, base.name + '.gen-*'):
        tail = cand.name[len(prefix):]
        for suffix in ('-wal', '-shm'):
            if tail.endswith(suffix) and tail[:-len(suffix)].isdigit():
                if not file_probe.path_exists(cand.with_name(cand.name[:-len(suffix)])):
                    out.append(cand)
                break
    return out


def _wal(p: Path) -> Path:
    return p.with_name(p.name + '-wal')


def _shm(p: Path) -> Path:
    return p.with_name(p.name + '-shm')
