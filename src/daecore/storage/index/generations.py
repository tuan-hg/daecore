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
side-by-side + atomic-flip shape is already daecore's explicit update model for
runtime venvs.

The first committed generation publishes an irreversible activation marker
before the pointer; ``storage.index.pointer`` reads the pointer and applies the
fail-closed rule that marker sets.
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

from daecore import file_probe
from daecore._atomic_file import publication_area
from daecore._durable_file import durable_replace
from daecore.storage.index import pointer as _pointer
from daecore.storage.index.pointer import (
    _ACTIVATION_MARKER_SCHEMA,
    _POINTER_SCHEMA,
    GenerationActivationError,
    Pointer,
    _generation_activation_enabled,
    generation_activation_marker,
    pointer_path,
)

_BUILD_PRIORITY_SCHEMA = 1
# Current + one predecessor: the predecessor survives one build cycle as the
# instant-rollback artifact and to keep serving any process that opened it
# just before a flip. Everything older is reclaimable.
DEFAULT_KEEP = 2


def observe_generation_artifacts(base: Path, budget):
    """Inspect names and the current pointer, never open or modify databases."""
    import re

    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification

    base = base.absolute()
    selected = None
    try:
        pointer = _pointer.read_pointer(
            base, read_metadata=lambda path: budget.read_bytes(path, max_bytes=4096).decode('utf-8'),
        )
        selected = base if pointer is None else pointer.path.absolute()
    except (OSError, ValueError, RuntimeError) as exc:
        budget.note(f'{base}: {exc}')
    pattern = re.compile(re.escape(base.name) + r'(?:\.gen-\d+(?:\.quarantined-\d+)?|\.objects-[0-9a-f]{32}\.enc)?$',
                         re.IGNORECASE if os.name == 'nt' else 0)
    children = budget.children(base.parent)
    primaries = {os.path.normcase(path.name) for path in children if pattern.fullmatch(path.name)}
    controls = {os.path.normcase(base.name + suffix) for suffix in
                (_pointer.POINTER_SUFFIX, _pointer.ACTIVATION_SUFFIX, '.generation.lock')}
    for path in children:
        budget.check()
        if pattern.fullmatch(path.name) is None:
            name = os.path.normcase(path.name)
            suffix = next((tail for tail in ('-wal', '-shm', '.roots') if name.endswith(tail)), None)
            primary = name.removesuffix(suffix) if suffix is not None else None
            if suffix == '.roots' and '.objects-' not in primary:
                primary = None
            if name in controls or primary in primaries:
                continue
            if not name.startswith((os.path.normcase(base.name) + '.', os.path.normcase(base.name) + '-')):
                continue
            orphaned = primary is not None and pattern.fullmatch(primary) is not None
            reason = ('No primary file for this index sidecar was observed.' if orphaned else
                      'The current index owner does not recognize this artifact name.')
            yield ArtifactObservation(
                path=str(path), owner='indexes', purpose='Unclassified index artifact',
                role='orphaned_index_artifact' if orphaned else 'unknown_index_artifact', identity=str(path),
                compatibility_reason=reason, retention_reason='Recovery value and ownership remain unverified.',
                cleanup='protected', blockers=(reason,),
                next_action='Preserve for the index owner to inspect before repair or explicit retirement.',
            )
            continue
        shared = '.objects-' in path.name
        quarantined = '.quarantined-' in path.name
        active = path == selected
        role = ('active_index' if active else 'quarantined_index' if quarantined else
                'shared_payloads' if shared else 'retained_generation')
        yield ArtifactObservation(
            path=str(path), owner='indexes', purpose='Derived index database family', role=role,
            identity=str(path), compatibility_reason='Database schemas and payloads were not opened or verified.',
            verification=ArtifactVerification.metadata('Index family names and recorded generation selection only.'),
            retention_reason='Selected generation and its readers require these files.' if active else
            'Rejected generation retained as diagnostic evidence.' if quarantined else
            'Retained generations, readers and rollback snapshots may require these files.',
            cleanup='protected' if active else 'retained',
            next_action='The index owner checks publication, readers and shared roots before retirement.',
            members=tuple(str(path) + suffix for suffix in ('-wal', '-shm', *(('.roots',) if shared else ()))),
        )


class IndexIntegrityError(RuntimeError):
    """A built index file failed SQLite's integrity verification."""


class GenerationLeaseHeldError(RuntimeError):
    """Another process or thread owns the full generation lifecycle."""


class GenerationSnapshotChangedError(RuntimeError):
    """The active generation did not stay stable long enough to capture."""


class BuildPriorityFenceError(RuntimeError):
    """The operator-priority fence cannot be interpreted safely."""


class PointerDurabilityError(RuntimeError):
    """The generation pointer could not be durably committed to storage.

    ``committed`` locates the failure against the pointer replacement — the
    commit point. ``False`` means the replacement was never attempted: the
    previously served pointer is intact and the built target is unreferenced,
    so a caller may discard it. ``True`` means the failure happened at or after
    the replacement attempt: the installed pointer may already name the target
    (a failed replace is ambiguous on filesystems that can apply the rename
    before reporting the failure, and a readback failure follows a replace
    that ran), so deleting the target could strand every reader on a dangling
    pointer that forbids base-file fallback. Callers gate cleanup on
    :func:`generation_may_be_referenced` rather than reading this directly.
    """

    def __init__(self, message: str, *, committed: bool = False) -> None:
        super().__init__(message)
        self.committed = committed


def generation_may_be_referenced(exc: BaseException) -> bool:
    """Whether a failed commit may have installed the pointer over its target.

    The discard gate for every builder that cleans up after a failed
    :func:`commit_generation`: when this returns ``True`` the activation
    pointer may (or does) already name the generation the builder produced, and
    unlinking that file would leave a dangling pointer whose every read fails
    closed — the built index would be destroyed AFTER becoming the served one.
    Any other exception is pre-commit by construction, so discarding the
    target is safe.
    """
    return isinstance(exc, PointerDurabilityError) and exc.committed


_lease_registry_lock = threading.Lock()
_lease_registry: dict[str, threading.Lock] = {}


@dataclass(frozen=True)
class GenerationSnapshot:
    """One stable logical-base to serving-generation binding."""

    base: Path
    path: Path
    generation: int | None
    token: tuple[int, float, int]
    pointer_created_at: float | None


@dataclass(frozen=True)
class CandidateAdoption:
    """Result of acquiring the next unserved generation target."""

    target: Path
    adopted: bool
    quarantined: tuple[Path, ...]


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
    from daecore.daemon_lock import LockHeldError, acquire_exclusive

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


# --------------------------------------------------------------------------- #
# Manual build priority.
#
# The generation lease is deliberately fail-fast: a second builder gets
# `GenerationLeaseHeldError` instead of queueing. That is right for two
# AUTOMATIC builders (the loser's work re-runs on its own retry policy), but
# wrong when the loser is an OPERATOR: a manual `daecore refresh` racing the
# daemon's automatic synchronization must win, not error. The fence below is
# the operator's cross-process priority signal: automatic builds observe it at
# their cooperative cancellation boundaries (yielding the lease with candidate
# work preserved), the daemon defers NEW automatic index mutation while it is
# up, and its removal is the resume signal — nothing needs to be turned back
# on. Owner-liveness gated like `update.lock`: a crashed holder's fence reads
# inactive, so automatic synchronization can never be wedged off.
# --------------------------------------------------------------------------- #

BUILD_PRIORITY_FILENAME = 'build-priority.json'


def build_priority_path() -> Path:
    from daecore.paths import home

    return home() / BUILD_PRIORITY_FILENAME


def _read_build_priority_owner() -> int | None:
    """The fence owner's pid, or ``None`` when no fence exists.

    A present fence that this runtime cannot interpret is a hard refusal. It
    may belong to a live side-by-side runtime, so treating it as absent would
    allow two builders to mutate the index concurrently.
    """
    path = build_priority_path()
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise BuildPriorityFenceError(
            f'cannot read manual build-priority fence at {path}'
        ) from exc
    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise BuildPriorityFenceError(
            f'manual build-priority fence at {path} is malformed'
        ) from exc
    if (
        not isinstance(payload, dict)
        or type(payload.get('schema')) is not int
        or payload['schema'] != _BUILD_PRIORITY_SCHEMA
    ):
        raise BuildPriorityFenceError(
            f'manual build-priority fence at {path} uses an unsupported schema'
        )
    if type(payload.get('pid')) is not int or payload['pid'] <= 0:
        raise BuildPriorityFenceError(
            f'manual build-priority fence at {path} has no valid owner pid'
        )
    return payload['pid']


def manual_build_priority_requested_by_other() -> bool:
    """True while a LIVE process other than this one holds the fence.

    The probe every automatic builder consults — at cooperative cancellation
    boundaries and at daemon admission. A dead owner's fence is inactive (the
    stale file is reclaimed by the next fence writer), and a process never
    observes its own fence, so the prioritized build runs the same pipeline
    without self-cancelling.
    """
    owner = _read_build_priority_owner()
    if owner is None or owner == os.getpid():
        return False
    from daecore.held_lock import pid_is_alive

    return pid_is_alive(owner)


@contextmanager
def manual_build_priority(reason: str = 'manual refresh'):
    """Hold the operator-priority fence for the duration of a manual build.

    Refuses when another LIVE process already holds it (two simultaneous
    manual refreshes still serialize on the generation lease; the second one
    keeping its own fence up would deadlock both against the daemon).
    A stale fence (dead owner) is silently reclaimed.
    """
    if manual_build_priority_requested_by_other():
        raise GenerationLeaseHeldError(
            'another process already holds manual build priority '
            f'({build_priority_path()})'
        )
    path = build_priority_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    from daecore._atomic_file import atomic_write_bytes

    payload = json.dumps({
            'schema': _BUILD_PRIORITY_SCHEMA,
            'pid': os.getpid(),
            'reason': str(reason),
            'created_at': time.time(),
    }, sort_keys=True).encode('utf-8') + b'\n'
    if not atomic_write_bytes(path, payload):
        raise BuildPriorityFenceError(
            f'could not publish manual build-priority fence at {path}'
        )
    try:
        yield
    finally:
        try:
            path.unlink()
        except OSError:
            pass


def index_exists(base: str | Path) -> bool:
    """Whether a readable index exists at ``base``."""
    return file_probe.path_exists(_pointer.resolve_index_path(base))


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
    the direct base file.
    """
    base = Path(base)
    try:
        ptr = _pointer.read_pointer(base)
    except GenerationActivationError:
        extant = numeric_generations(base)
        _unlink_generation_set(path for _, path in extant)
        n = max((g for g, _ in extant), default=0) + 1
    else:
        n = (ptr.generation if ptr is not None else 0) + 1
    target = _pointer.generation_path(base, n)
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
        pointer = _pointer.read_pointer(base_path)
    except GenerationActivationError:
        return None
    generation = (pointer.generation if pointer is not None else 0) + 1
    candidate = _pointer.generation_path(base_path, generation)
    return candidate if file_probe.path_exists(candidate) else None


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
        pointer = _pointer.read_pointer(base_path)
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
    candidate = _pointer.generation_path(base_path, generation)
    if not file_probe.path_exists(candidate):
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
    from daecore.storage.index.shared_generations import protect_index_move

    with protect_index_move(target, quarantine, rejected=True):
        for source, destination in pairs:
            if not file_probe.path_exists(source):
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


def verify_index_file(
    path: str | Path,
    *,
    encryption_key: bytes | None = None,
    allow_wal: bool = False,
) -> None:
    """PRAGMA quick_check gate — raise IndexIntegrityError unless 'ok'.

    Build success is claimed only after the artifact itself verifies: the
    2026-07-07 corruption shipped behind an exit-0 refresh, so the exit code
    of the build is explicitly not trusted as the success signal.

    The default refuses uncheckpointed WAL data, which is right for a freshly
    built candidate no writer holds. Checking a generation that may be served
    needs ``allow_wal=True``: a running daemon keeps its WAL non-empty, so the
    default would answer "not verifiable" for its whole uptime.
    """
    from daecore.security.key_material import KeyMaterialUnavailableError
    from daecore.storage.index.key import IndexKeyUnavailable

    try:
        from daecore.storage.index import connections, metadata, schema

        conn = connections.open_db_readonly(
            path, encryption_key=encryption_key, allow_wal=allow_wal,
        )
        try:
            row = conn.execute('PRAGMA quick_check').fetchone()
            if metadata.get_meta(conn, 'schema_version') == str(schema.SCHEMA_VERSION):
                from daecore.storage.index.payloads import verify_payloads

                verify_payloads(conn)
        finally:
            conn.close()
    except (IndexKeyUnavailable, KeyMaterialUnavailableError):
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


def commit_generation(
    base: str | Path,
    built_path: Path,
    *,
    encryption_key: bytes | None = None,
) -> Pointer:
    """Verify the built file, then install it with one durable pointer write.

    The pointer is staged in private owned work, flushed to stable
    storage, atomically renamed over the live pointer, and read back to confirm
    the committed bytes reached disk. On NTFS the rename is issued write-through,
    so a crash leaves the pointer either wholly the previous one or wholly the
    new one, never torn; filesystems that cannot honor a write-through rename
    get that ordering only to the extent they support it. A failure to durably
    stage the pointer aborts before the rename; a crash after the activation
    marker but before the pointer fails closed by design. The previous
    generation stays intact on disk for in-flight readers and one-cycle
    rollback.

    The rename is the commit point, and the exception contract encodes it:
    failures before the replacement attempt raise with ``committed=False``,
    failures at or after it with ``committed=True``. A post-replacement
    verification failure still raises — the operator must learn the pointer is
    suspect — but the pointer may already name ``built_path``, so callers
    consult :func:`generation_may_be_referenced` before discarding anything.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    # Function-scoped like every other import in this module: the crashpoint
    # boundaries below are inert instrumentation, and binding them lazily keeps
    # a test-only package off this module's import graph.
    from daecore.testing.crashpoints import crashpoint

    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    base = Path(base)
    name = built_path.name
    prefix = base.name + '.gen-'
    if not name.startswith(prefix):
        raise ValueError(f'{built_path} is not a generation of {base}')
    generation = int(name[len(prefix):])
    verify_index_file(built_path, encryption_key=encryption_key)
    crashpoint('generation-verified-pre-marker')

    from daecore.storage.index.key import plain_sqlite_can_read

    if plain_sqlite_can_read(built_path):
        raise GenerationActivationError(
            f'generation {built_path} is plaintext; encrypted generations are mandatory'
        )

    # Publish the irreversible generations marker BEFORE the pointer. A crash
    # in this narrow window fails closed on restart instead of reopening a
    # stale base-file index. A subsequent retry can finish the pointer commit.
    _write_activation_marker(base)
    crashpoint('activation-marker-published')

    pp = pointer_path(base)
    payload = json.dumps({
        'schema': _POINTER_SCHEMA,
        'generation': generation,
        'filename': name,
        'created_at': time.time(),
    })
    data = payload.encode('utf-8')
    # Stage the pointer durably BEFORE the rename. A flush failure here (a full
    # or failing device) aborts publication rather than renaming a pointer whose
    # bytes may never reach disk: the activation marker already forbids base-file
    # fallback, so a half-published pointer must fail closed, not silently
    # install. The tmp is cleaned up so a retry starts from a clean slate.
    replacement_attempted = False
    try:
        with publication_area(pp).atomic_file() as staged:
            crashpoint('pointer-stage-open')
            staged.write(data)
            crashpoint('pointer-tmp-fsynced')
            # A filesystem may apply the rename before its flush fails. From
            # that attempt onward, callers must preserve the named generation.
            with staged.publication() as tmp:
                replacement_attempted = True
                durable_replace(tmp, pp)
    except OSError as exc:
        raise PointerDurabilityError(
            f'could not durably publish the generation pointer for {base}: {exc}',
            committed=replacement_attempted,
        ) from exc
    crashpoint('pointer-replace-mid')

    # Read the installed pointer back and confirm it holds the exact committed
    # bytes. On a filesystem that cannot honor the write-through rename this is
    # the last chance to catch a torn or unflushed pointer before it is trusted.
    # The replacement already ran, so from here every failure is committed:
    # loud, but forbidding the caller to destroy what the pointer may serve.
    try:
        installed = pp.read_bytes()
    except OSError as exc:
        raise PointerDurabilityError(
            f'could not read back the generation pointer at {pp}: {exc}',
            committed=True,
        ) from exc
    if installed != data:
        raise PointerDurabilityError(
            f'generation pointer at {pp} did not read back the committed bytes',
            committed=True,
        )
    created_at = time.time()
    return Pointer(generation=generation, path=built_path, created_at=created_at)


def _write_activation_marker(base: Path) -> None:
    marker = generation_activation_marker(base)
    if _generation_activation_enabled(base):
        return
    payload = json.dumps({
        'schema': _ACTIVATION_MARKER_SCHEMA,
        'activated_at': time.time(),
    }, sort_keys=True)
    with publication_area(marker).atomic_file() as staged:
        staged.write(payload.encode('utf-8'))
        with staged.publication() as temp:
            durable_replace(temp, marker)


def prune_generations(base: str | Path, *, keep: int = DEFAULT_KEEP) -> int:
    """Reclaim superseded generation files; returns the count removed.

    Keeps the ``keep`` newest generations (the pointer's current one always
    survives regardless of numbering). Once a pointer exists the direct bare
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
    base = Path(base)
    try:
        ptr = _pointer.read_pointer(base)
    except GenerationActivationError:
        gens = sorted(numeric_generations(base))
        doomed = [path for _, path in gens[:-1]]
        doomed.append(base)
        return _unlink_generation_set(doomed) + _sweep_orphaned_sidecars(base)
    if ptr is None:
        return 0

    gens = numeric_generations(base)
    survivors = {g for g, _ in sorted(gens, reverse=True)[:max(keep, 1)]}
    survivors.add(ptr.generation)

    doomed = [p for g, p in gens if g not in survivors]
    # The direct base file and its sidecars are superseded the moment a
    # pointer exists.
    doomed.append(base)
    return _unlink_generation_set(doomed) + _sweep_orphaned_sidecars(base)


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


def _sweep_orphaned_sidecars(base: Path) -> int:
    """Reclaim ``gen-NNNN`` sidecars whose bare generation file is gone.

    Crash debris from between a victim's unlinks: rediscovery keys on bare
    filenames, so nothing else ever revisits these.
    """
    removed = 0
    for cand in orphaned_generation_sidecars(base):
        try:
            cand.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def observed_index_base(config=None) -> Path:
    """Resolve the index base used by config-free status/health surfaces."""
    if config is not None and getattr(config, 'index_path', None) is not None:
        return Path(config.index_path)
    from daecore.paths import home

    return home() / 'index.db'


def served_generation_state(base: str | Path) -> tuple[int | None, float | None]:
    """Tolerantly read the served generation number and pointer flip time."""
    try:
        pointer = _pointer.read_pointer(base)
    except Exception:  # noqa: BLE001 - observability must remain available
        return (None, None)
    if pointer is None:
        return (None, None)
    return (pointer.generation, pointer.created_at)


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
    ptr = _pointer.read_pointer(base)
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
        pointer = _pointer.read_pointer(base_path)
        after = generation_token(base_path)
        expected_generation = pointer.generation if pointer is not None else -1
        if before != after or after[0] != expected_generation:
            continue
        return GenerationSnapshot(
            base=base_path,
            path=pointer.path if pointer is not None else base_path,
            generation=pointer.generation if pointer is not None else None,
            token=after,
            pointer_created_at=pointer.created_at if pointer is not None else None,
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
