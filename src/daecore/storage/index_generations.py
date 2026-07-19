"""Generational index files with an atomic pointer flip.

The corpus index is served side-by-side, never replaced in place: each build
writes a fresh generation file (``index.db.gen-0007``) and installs it by
atomically rewriting a tiny pointer file (``index.db.pointer.json``). Readers
resolve the pointer and open the generation it names.

Why generations instead of rename-over-the-live-file: SQLite pairs the
``-wal`` / ``-shm`` sidecars with the database by NAME. Renaming a rebuilt
file over ``index.db`` while another process holds the old database open
leaves the old sidecars on disk; the next open pairs the NEW database with the
STALE sidecars and replays foreign WAL frames into it — "database disk image
is malformed" with no error at swap time. Distinct generation filenames give
each database its own sidecars, so that failure class cannot occur. The same
side-by-side + atomic-flip shape is already daecore's auto-update model for
runtime venvs.

Before the one-time generation cutover, a missing pointer resolves to the bare
base path (``index.db``). The first committed generation publishes an
irreversible activation marker before the pointer; after that marker exists, a
missing, malformed, or dangling pointer fails closed instead of reopening a
stale legacy file. :func:`prune_generations` then retires the legacy file when
no process holds it.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

POINTER_SUFFIX = '.pointer.json'
ACTIVATION_SUFFIX = '.generations-activated.json'
_GEN_FMT = '.gen-{n:04d}'
_POINTER_SCHEMA = 1
# Current + one predecessor: the predecessor survives one build cycle as the
# instant-rollback artifact and to keep serving any process that opened it
# just before a flip. Everything older is reclaimable.
DEFAULT_KEEP = 2


class IndexIntegrityError(RuntimeError):
    """A built index file failed SQLite's integrity verification."""


class GenerationActivationError(RuntimeError):
    """Generation activation forbids fallback but the pointer is unusable."""


class GenerationLeaseHeldError(RuntimeError):
    """Another process or thread owns the full generation lifecycle."""


class GenerationSnapshotChangedError(RuntimeError):
    """The active generation did not stay stable long enough to capture."""


_lease_registry_lock = threading.Lock()
_lease_registry: dict[str, threading.Lock] = {}


@dataclass(frozen=True)
class Pointer:
    generation: int
    path: Path          # absolute path of the generation file
    created_at: float


@dataclass(frozen=True)
class GenerationSnapshot:
    """One stable logical-base to serving-generation binding."""

    base: Path
    path: Path
    generation: int | None
    token: tuple[int, float, int]


@dataclass(frozen=True)
class CandidateAdoption:
    """Result of acquiring the next unserved generation target."""

    target: Path
    adopted: bool
    quarantined: tuple[Path, ...]


def pointer_path(base: str | Path) -> Path:
    base = Path(base)
    return base.with_name(base.name + POINTER_SUFFIX)


def generation_activation_marker(base: str | Path) -> Path:
    base = Path(base)
    return base.with_name(base.name + ACTIVATION_SUFFIX)


def generation_lease_path(base: str | Path) -> Path:
    base = Path(base)
    return base.with_name(base.name + '.generation.lock')


@contextmanager
def generation_lease(base: str | Path):
    """Own allocation through verification, pointer commit, and replay.

    A filename-only ``O_EXCL`` reservation does not serialize two builders:
    both can allocate from the same pointer generation before either commits.
    This lease combines an in-process mutex with the same OS-released file lock
    used by the daemon lifecycle, and callers hold it around the entire build.
    """
    from daecore.daemon.lock import LockHeldError, acquire_exclusive

    base_path = Path(base).resolve(strict=False)
    key = str(generation_lease_path(base_path))
    with _lease_registry_lock:
        local = _lease_registry.setdefault(key, threading.Lock())
    if not local.acquire(blocking=False):
        raise GenerationLeaseHeldError(
            f'generation lifecycle already active for {base_path}'
        )
    try:
        try:
            with acquire_exclusive(generation_lease_path(base_path)):
                yield
        except LockHeldError as exc:
            raise GenerationLeaseHeldError(
                f'generation lifecycle already active for {base_path}'
            ) from exc
    finally:
        local.release()


def _invalid_pointer(base: str | Path, detail: str) -> None:
    marker = generation_activation_marker(base)
    if marker.exists():
        raise GenerationActivationError(
            f'generations are activated at {marker}, but the generation '
            f'pointer is {detail}; refusing legacy {Path(base)} fallback.'
        )


def generation_path(base: str | Path, generation: int) -> Path:
    base = Path(base)
    return base.with_name(base.name + _GEN_FMT.format(n=generation))


def logical_index_base(path: str | Path) -> Path:
    """Return ``index.db`` for an exact ``index.db.gen-NNNN`` path.

    Builders and already-resolved readers legitimately open generation files
    directly. Encryption policy still belongs to the logical base, where the
    irreversible marker lives; treating the generation filename as a separate
    logical index could create plaintext after cutover.
    """
    path = Path(path)
    head, separator, tail = path.name.rpartition('.gen-')
    if separator and head and tail.isdigit():
        return path.with_name(head)
    return path


def read_pointer(base: str | Path) -> Pointer | None:
    """Return the installed generation or the pre-cutover ``None`` state.

    Once the activation marker exists, an unset, invalid, or dangling pointer
    raises :class:`GenerationActivationError`; legacy fallback is then
    permanently forbidden.
    """
    pp = pointer_path(base)
    try:
        raw = json.loads(pp.read_text(encoding='utf-8'))
    except FileNotFoundError:
        _invalid_pointer(base, 'missing')
        return None
    except (OSError, ValueError):
        _invalid_pointer(base, 'unreadable or malformed')
        return None
    if not isinstance(raw, dict):
        _invalid_pointer(base, 'malformed')
        return None
    try:
        generation = int(raw['generation'])
        name = str(raw['filename'])
    except (KeyError, TypeError, ValueError):
        _invalid_pointer(base, 'malformed')
        return None
    gen_file = Path(base).with_name(name)
    if not gen_file.exists():
        _invalid_pointer(base, f'dangling (missing {gen_file.name})')
        return None
    return Pointer(
        generation=generation,
        path=gen_file,
        created_at=float(raw.get('created_at', 0.0)),
    )


def resolve_index_path(base: str | Path) -> Path:
    """The file to OPEN for the index logically located at ``base``.

    Pointer present and valid → its generation file; otherwise the base path
    itself (legacy layout, or nothing built yet).
    """
    ptr = read_pointer(base)
    return ptr.path if ptr is not None else Path(base)


def index_exists(base: str | Path) -> bool:
    """Whether a readable index exists at ``base`` under either layout."""
    return resolve_index_path(base).exists()


def begin_generation(base: str | Path) -> Path:
    """Reserve the next generation's target path (cleared of any orphan).

    The returned path is a plain filename the builder writes into; nothing is
    visible to readers until :func:`commit_generation` flips the pointer.

    An activated but missing/corrupt pointer remains a hard read failure, but
    must not make a full rebuild impossible. In that recovery state every
    extant generation is unreadable dead weight (reads fail closed), so they
    are reclaimed here — otherwise repeated failed recovery attempts accrete
    one full-size copy each, starving the disk the recovery build needs.
    Allocation still advances past the highest number ever seen, reclaimed or
    not: a straggler that keeps an old file alive can never collide with the
    new build, and numbering stays monotonic. The caller's generation lease
    (which also excludes concurrent builders from this reclaim) then permits a
    verified pointer replacement to heal the installation without ever serving
    the legacy base file.
    """
    base = Path(base)
    try:
        ptr = read_pointer(base)
    except GenerationActivationError:
        extant = _numeric_generations(base)
        _unlink_generation_set(path for _, path in extant)
        n = max((g for g, _ in extant), default=0) + 1
    else:
        n = (ptr.generation if ptr is not None else 0) + 1
    target = generation_path(base, n)
    for stale in (target, _wal(target), _shm(target)):
        try:
            stale.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            raise RuntimeError(
                f'daecore: cannot clear orphan generation file {stale}: {e}'
            ) from e
    return target


class GenerationCandidateExistsError(RuntimeError):
    """A non-adopting producer would overwrite an unserved candidate."""


def next_generation_candidate(base: str | Path) -> Path | None:
    """Return the pointer-relative unserved candidate when one exists."""
    base_path = Path(base)
    try:
        pointer = read_pointer(base_path)
    except GenerationActivationError:
        return None
    generation = (pointer.generation if pointer is not None else 0) + 1
    candidate = generation_path(base_path, generation)
    return candidate if candidate.exists() else None


def refuse_next_generation_candidate(base: str | Path) -> None:
    """Preserve resumable work before a producer that cannot adopt it."""
    candidate = next_generation_candidate(base)
    if candidate is None:
        return
    raise GenerationCandidateExistsError(
        f"unserved index candidate {candidate.name} already exists; run a full "
        "`daecore refresh --all` to resume or quarantine it before this operation"
    )


def quarantine_next_generation_candidate(base: str | Path) -> tuple[Path, ...]:
    """Retire an older candidate before an authoritative replacement build."""
    candidate = next_generation_candidate(base)
    return () if candidate is None else _quarantine_generation(candidate)


def adopt_or_begin_generation(
    base: str | Path,
    *,
    adopt_probe: Callable[[Path], bool],
) -> CandidateAdoption:
    """Adopt a compatible next candidate or quarantine it and start fresh.

    The caller must hold :func:`generation_lease`. The probe owns build-schema
    interpretation and returns true only after proving that the candidate can
    safely resume. Probe exceptions are deliberately propagated: an unavailable
    key service or other environmental failure is not evidence that a candidate
    is corrupt and must never cause deletion or quarantine.
    """
    base_path = Path(base)
    try:
        pointer = read_pointer(base_path)
    except GenerationActivationError:
        # The recovery allocation policy in begin_generation is intentionally
        # unchanged. With an unusable served pointer there is no trustworthy
        # pointer-relative candidate to adopt.
        return CandidateAdoption(
            target=begin_generation(base_path),
            adopted=False,
            quarantined=(),
        )

    generation = (pointer.generation if pointer is not None else 0) + 1
    candidate = generation_path(base_path, generation)
    if not candidate.exists():
        return CandidateAdoption(
            target=begin_generation(base_path),
            adopted=False,
            quarantined=(),
        )
    if adopt_probe(candidate):
        return CandidateAdoption(
            target=candidate,
            adopted=True,
            quarantined=(),
        )

    quarantined = _quarantine_generation(candidate)
    return CandidateAdoption(
        target=begin_generation(base_path),
        adopted=False,
        quarantined=quarantined,
    )


def _quarantine_generation(target: Path) -> tuple[Path, ...]:
    """Move a rejected candidate out of the numeric generation namespace."""
    suffix = f'.quarantined-{time.time_ns()}'
    quarantine = target.with_name(target.name + suffix)
    moved: list[Path] = []
    pairs = (
        (_wal(target), _wal(quarantine)),
        (_shm(target), _shm(quarantine)),
        (target, quarantine),
    )
    for source, destination in pairs:
        if not source.exists():
            continue
        try:
            _replace_with_retry(source, destination)
        except OSError as exc:
            # A rejected candidate must not block a fresh recovery attempt.
            # If forensic preservation is impossible, delete only the rejected
            # unserved member; failing both operations remains a hard stop.
            try:
                source.unlink()
            except OSError as unlink_exc:
                raise RuntimeError(
                    f'daecore: cannot quarantine rejected generation file '
                    f'{source}: {exc}; cannot remove it: {unlink_exc}'
                ) from unlink_exc
        else:
            moved.append(destination)
    return tuple(moved)


def verify_index_file(path: str | Path) -> None:
    """PRAGMA quick_check gate — raise IndexIntegrityError unless 'ok'.

    Build success is claimed only after the artifact itself verifies: the
    2026-07-07 corruption shipped behind an exit-0 refresh, so the exit code
    of the build is explicitly not trusted as the success signal.
    """
    from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
    from daecore.storage.index_key import IndexKeyUnavailable

    try:
        from daecore import storage

        conn = storage.open_db_readonly(path)
        try:
            row = conn.execute('PRAGMA quick_check').fetchone()
        finally:
            conn.close()
    except (IndexKeyUnavailable, KeystoreUnavailableError):
        # Key resolution failing is an environmental condition, not evidence
        # about the artifact. Wrapping it as corruption would make callers
        # delete a legitimately-built generation over a transient keystore
        # hiccup; let it surface as the key-availability problem it is.
        raise
    except Exception as e:
        raise IndexIntegrityError(
            f'index verification could not run on {path}: {e}'
        ) from e
    verdict = str(row[0]) if row else '(no result)'
    if verdict != 'ok':
        raise IndexIntegrityError(
            f'index at {path} failed PRAGMA quick_check: {verdict}'
        )


def commit_generation(base: str | Path, built_path: Path) -> Pointer:
    """Verify the built file, then install it with one atomic pointer write.

    The pointer write is whole-file atomic replacement (write ``.tmp.<pid>``,
    fsync, ``os.replace``): a crash at any point leaves either the previous
    pointer or the new one, never a torn file. The previous generation stays
    intact on disk for in-flight readers and one-cycle rollback.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    base = Path(base)
    name = built_path.name
    prefix = base.name + '.gen-'
    if not name.startswith(prefix):
        raise ValueError(f'{built_path} is not a generation of {base}')
    generation = int(name[len(prefix):])
    verify_index_file(built_path)

    # Encryption posture becomes irreversible before the generation pointer is
    # visible. A crash after publishing an encrypted pointer but before writing
    # this marker could otherwise let the next rebuild allocate a plaintext
    # generation on a relocated home whose global ECS marker is elsewhere.
    # First cutover runs while the daemon is stopped; existing encrypted
    # rebuilds already serve an encrypted predecessor.
    from daecore.storage.index_key import mark_index_encrypted, plain_sqlite_can_read

    if not plain_sqlite_can_read(built_path):
        mark_index_encrypted(base, generation=generation)

    # Publish the irreversible generations marker BEFORE the pointer. A crash
    # in this narrow window fails closed on restart instead of reopening a
    # stale legacy index. A subsequent retry can finish the pointer commit.
    _write_activation_marker(base)

    pp = pointer_path(base)
    payload = json.dumps({
        'schema': _POINTER_SCHEMA,
        'generation': generation,
        'filename': name,
        'created_at': time.time(),
    })
    tmp = pp.with_name(pp.name + f'.tmp.{os.getpid()}')
    tmp.write_text(payload, encoding='utf-8')
    try:
        fd = os.open(tmp, os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass
    _replace_with_retry(tmp, pp)
    _fsync_directory(pp.parent)
    created_at = time.time()
    return Pointer(generation=generation, path=built_path, created_at=created_at)


def _write_activation_marker(base: Path) -> None:
    marker = generation_activation_marker(base)
    if marker.exists():
        return
    temp = marker.with_name(marker.name + f'.tmp.{os.getpid()}')
    payload = json.dumps({
        'schema': 1,
        'activated_at': time.time(),
    }, sort_keys=True)
    with temp.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    _replace_with_retry(temp, marker)
    _fsync_directory(marker.parent)


def _fsync_directory(path: Path) -> None:
    if os.name == 'nt':
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def prune_generations(base: str | Path, *, keep: int = DEFAULT_KEEP) -> int:
    """Reclaim superseded generation files; returns the count removed.

    Keeps the ``keep`` newest generations (the pointer's current one always
    survives regardless of numbering). Once a pointer exists the legacy bare
    ``index.db`` and orphaned ``.rebuild`` temps are retired too. Every unlink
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
    generation lease) and everything else, the forbidden legacy file included,
    is reclaimed.
    """
    base = Path(base)
    try:
        ptr = read_pointer(base)
    except GenerationActivationError:
        gens = sorted(_numeric_generations(base))
        doomed = [path for _, path in gens[:-1]]
        doomed.extend([base, base.with_name(base.name + '.rebuild')])
        return _unlink_generation_set(doomed) + _sweep_orphaned_sidecars(base)
    if ptr is None:
        return 0

    gens = _numeric_generations(base)
    survivors = {g for g, _ in sorted(gens, reverse=True)[:max(keep, 1)]}
    survivors.add(ptr.generation)

    doomed = [p for g, p in gens if g not in survivors]
    # The legacy layout's file + sidecars + any orphaned rename-era temp are
    # superseded the moment a pointer exists.
    doomed.extend([base, base.with_name(base.name + '.rebuild')])
    return _unlink_generation_set(doomed) + _sweep_orphaned_sidecars(base)


def _numeric_generations(base: Path) -> list[tuple[int, Path]]:
    prefix = base.name + '.gen-'
    out: list[tuple[int, Path]] = []
    for cand in base.parent.glob(base.name + '.gen-*'):
        tail = cand.name[len(prefix):]
        # Sidecars ('0007-wal') and temps fail isdigit — only bare generations pass.
        if tail.isdigit():
            out.append((int(tail), cand))
    return out


def _unlink_generation_set(victims) -> int:
    """Best-effort unlink of index files with their sidecars, sidecars first.

    A failing sidecar aborts its victim so the bare file survives: rediscovery
    recomputes sidecar paths only from bare filenames still on disk, so a bare
    file deleted while its sidecar lingered would orphan that sidecar
    permanently. With the bare name deleted last, every partial outcome — a
    held handle or a crash between unlinks — leaves the victim rediscoverable
    and the whole set is retried on the next pass.
    """
    removed = 0
    for victim in victims:
        for f in (_wal(victim), _shm(victim), victim):
            try:
                f.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            except OSError:
                break  # held open — the bare name survives; the next pass retries
    return removed


def _sweep_orphaned_sidecars(base: Path) -> int:
    """Reclaim ``gen-NNNN`` sidecars whose bare generation file is gone.

    Crash debris from between a victim's unlinks: rediscovery keys on bare
    filenames, so nothing else ever revisits these.
    """
    removed = 0
    prefix = base.name + '.gen-'
    for cand in base.parent.glob(base.name + '.gen-*'):
        tail = cand.name[len(prefix):]
        for suffix in ('-wal', '-shm'):
            if tail.endswith(suffix) and tail[:-len(suffix)].isdigit():
                if not cand.with_name(cand.name[:-len(suffix)]).exists():
                    try:
                        cand.unlink()
                        removed += 1
                    except OSError:
                        pass
                break
    return removed


def generation_token(base: str | Path) -> tuple[int, float, int]:
    """Cheap change token for reopen checks: (generation, pointer mtime, size).

    A served process compares this between requests to notice an out-of-process
    flip. The generation number is load-bearing: two distinct generations can
    yield pointer files with identical (mtime, size) — same-length filenames and
    created_at, or coarse-granularity mtimes — so stat alone can miss a flip and
    leave the daemon serving a generation a later prune then deletes. Reading the
    pointer is the same tiny file ``resolve_index_path`` already reads on this
    path. (-1, 0.0, -1) means "no pointer".
    """
    ptr = read_pointer(base)
    if ptr is None:
        return (-1, 0.0, -1)
    try:
        st = pointer_path(base).stat()
    except OSError:
        return (ptr.generation, 0.0, -1)
    return (ptr.generation, st.st_mtime, st.st_size)


def capture_generation_snapshot(
    base: str | Path,
    *,
    max_attempts: int = 3,
) -> GenerationSnapshot:
    """Capture a stable pointer binding under bounded concurrent flips."""
    if max_attempts < 1:
        raise ValueError('max_attempts must be at least 1')
    base_path = Path(base)
    for _attempt in range(max_attempts):
        before = generation_token(base_path)
        pointer = read_pointer(base_path)
        after = generation_token(base_path)
        expected_generation = pointer.generation if pointer is not None else -1
        if before != after or after[0] != expected_generation:
            continue
        return GenerationSnapshot(
            base=base_path,
            path=pointer.path if pointer is not None else base_path,
            generation=pointer.generation if pointer is not None else None,
            token=after,
        )
    raise GenerationSnapshotChangedError(
        f'active index changed repeatedly while capturing {base_path}'
    )


_POINTER_REPLACE_RETRIES = 10
_POINTER_REPLACE_BACKOFF_S = 0.05


def _replace_with_retry(src: Path, dst: Path) -> None:
    """``os.replace`` with a bounded retry on Windows sharing violations.

    A serving reader holding *dst* open without ``FILE_SHARE_DELETE`` (CPython's
    default on Windows) makes ``os.replace`` raise ``PermissionError``; that
    handle is short-lived, so a brief retry wins. On POSIX the first attempt
    succeeds (rename over an open file is allowed), so the loop is inert. The
    pre-generation in-place swap carried this retry; it was dropped in the
    rewrite and is restored here.
    """
    for attempt in range(_POINTER_REPLACE_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _POINTER_REPLACE_RETRIES - 1:
                raise
            time.sleep(_POINTER_REPLACE_BACKOFF_S)


def _wal(p: Path) -> Path:
    return p.with_name(p.name + '-wal')


def _shm(p: Path) -> Path:
    return p.with_name(p.name + '-shm')
