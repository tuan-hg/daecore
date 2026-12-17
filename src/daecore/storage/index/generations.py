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
import stat
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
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
# Current + one predecessor, which lets a process that opened it just before a
# flip finish. A pointer-relative unserved candidate is also protected.
DEFAULT_KEEP = 2
# How long the predecessor outlives the flip that replaced it. Nothing serves it
# again: an update restores from its own copy, and recovery finishes the selected
# generation. The day leaves room to look into a build that published badly.
PREDECESSOR_GRACE_SECONDS = 24 * 60 * 60


def observe_generation_artifacts(base: Path, budget):
    """Inspect names and the current pointer, never open or modify databases."""
    import re

    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification
    from daecore.storage.index.diagnostics import observe, record_directory, source_blocker

    base = base.absolute()
    diagnostic_paths = set()
    for observation in observe(base, budget):
        diagnostic_paths.update((observation.path, *observation.members))
        yield observation
    selected = None
    try:
        pointer = _pointer.read_pointer(
            base, read_metadata=lambda path: budget.read_bytes(path, max_bytes=4096).decode('utf-8'),
        )
        selected = base if pointer is None else pointer.path.absolute()
    except (OSError, ValueError, RuntimeError) as exc:
        budget.note(f'{base}: {exc}')
    pattern = re.compile(re.escape(base.name) + r'(?:\.gen-\d+(?:\.quarantined-[0-9a-f]+)?|\.objects-[0-9a-f]{32}\.enc)?$',
                         re.IGNORECASE if os.name == 'nt' else 0)
    children = budget.children(base.parent)
    primaries = {os.path.normcase(path.name) for path in children if pattern.fullmatch(path.name)}
    controls = {os.path.normcase(base.name + suffix) for suffix in
                (_pointer.POINTER_SUFFIX, _pointer.ACTIVATION_SUFFIX, '.generation.lock',
                 _MEMORY_TURN, _MEMORY_WINDOW)}
    for path in children:
        budget.check()
        if str(path) in diagnostic_paths or path == record_directory(base):
            continue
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
        pending_move = source_blocker(base, path) if path != base and _pointer.logical_index_base(path) == base else None
        role = ('quarantined_index' if quarantined or pending_move else 'active_index' if active else
                'shared_payloads' if shared else 'retained_generation')
        yield ArtifactObservation(
            path=str(path), owner='indexes', purpose='Derived index database family', role=role,
            identity=str(path), compatibility_reason='Database schemas and payloads were not opened or verified.',
            verification=ArtifactVerification.metadata('Index family names and recorded generation selection only.'),
            retention_reason=pending_move or ('Selected generation and its readers require these files.' if active else
            'Unowned rejected generation requires local review; filename age does not authorize deletion.' if quarantined else
            'Retained generations, readers and rollback snapshots may require these files.'),
            cleanup='protected' if active or quarantined or pending_move else 'retained',
            blockers=('No current diagnostic ownership and verified replacement evidence.',) if quarantined else (),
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


@dataclass(frozen=True)
class IndexVerification:
    """The exact scope established by an index integrity check."""

    schema_version: str | None
    payloads_verified: bool


def generation_lease_path(base: str | Path) -> Path:
    base = Path(base)
    return base.with_name(base.name + '.generation.lock')


_LEASE_RETRY_SECONDS = 0.02
_MEMORY_TURN = '.projection.lock'
_MEMORY_WINDOW = '.projection-window.lock'
_owners = threading.local()


def _control(base: Path, suffix: str) -> Path:
    return base.with_name(base.name + suffix)


@contextmanager
def _projection_turn(base: Path, *, wait: float = 0):
    """Exclude a single served write. Never hold this across a model call."""
    from daecore._exclusive_lock import LockHeldError, acquire_lease

    deadline = time.monotonic() + wait
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(acquire_lease(_control(base, _MEMORY_TURN), exclusive=True))
                break
            except LockHeldError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise GenerationLeaseHeldError(f'memory projection active for {base}') from exc
                time.sleep(min(_LEASE_RETRY_SECONDS, remaining))
        yield


@contextmanager
def projection_window(base: str | Path):
    """Let the drainer update memory during an unsealed, whole-index rebuild.

    Only a thread owning the generation lease can open the window. Revocation
    precedes draining the last writer, so a busy queue cannot starve cutover.
    A standalone candidate constructor has no publication authority.
    """
    from uuid import uuid4

    from daecore._exclusive_lock import acquire_lease
    from daecore.storage.index.memory_journal import ProjectionJournal

    path = Path(base).resolve(strict=False)
    if path not in getattr(_owners, 'held', ()):
        yield None
        return
    token = uuid4().hex
    with ExitStack() as grant:
        with _projection_turn(path, wait=5):
            f = grant.enter_context(acquire_lease(_control(path, _MEMORY_WINDOW), exclusive=True))
            f.write(token.encode('ascii'))
            f.truncate()
            f.flush()
        try:
            yield ProjectionJournal(token)
        finally:
            grant.close()
            with _projection_turn(path, wait=5):
                pass


@contextmanager
def memory_projection_lease(base: str | Path):
    """Take the ordinary lease, or one journalled write approved by its owner."""
    from daecore._exclusive_lock import LockHeldError, acquire_lease
    from daecore.private_files import control_descriptor
    from daecore.storage.index.memory_journal import ProjectionJournal

    path = Path(base).resolve(strict=False)
    with ExitStack() as stack:
        try:
            stack.enter_context(generation_lease(path))
        except GenerationLeaseHeldError as busy:
            stack.enter_context(_projection_turn(path))
            window = _control(path, _MEMORY_WINDOW)
            # A leftover file (including after a crash) is never a grant.
            try:
                with acquire_lease(window, exclusive=True, create=False):
                    raise busy
            except FileNotFoundError:
                raise busy from None
            except LockHeldError:
                with control_descriptor(window) as fd:
                    value = os.read(fd, 33)
                if len(value) != 32 or any(c not in b'0123456789abcdef' for c in value):
                    raise busy from None
            token = value.decode('ascii')
        else:
            token = None
        yield ProjectionJournal(token)


def _try_generation_lease(local: threading.Lock, lock_path: Path) -> ExitStack | None:
    """The lease held in an open stack, or ``None`` while another thread or process holds it."""
    from daecore.daemon_lock import LockHeldError, acquire_exclusive

    if not local.acquire(blocking=False):
        return None
    held = ExitStack()
    held.callback(local.release)
    try:
        held.enter_context(acquire_exclusive(lock_path))
    except LockHeldError:
        held.close()
        return None
    except BaseException:
        held.close()
        raise
    return held


@contextmanager
def generation_lease(base: str | Path, *, wait_seconds: float = 0.0):
    """Own allocation through verification, pointer commit, and replay.

    A filename-only ``O_EXCL`` reservation does not serialize two builders:
    both can allocate from the same pointer generation before either commits.
    This lease combines an in-process mutex with the same OS-released file lock
    used by the daemon lifecycle, and callers hold it around the entire build.

    Builders take it failing fast. A caller that only needs the index to stay
    still, such as a correction's dependency check, passes ``wait_seconds`` to
    outlast a short holder like the search updater; a build outlasts the wait.
    """
    base_path = Path(base).resolve(strict=False)
    lock_path = generation_lease_path(base_path)
    with _lease_registry_lock:
        local = _lease_registry.setdefault(str(lock_path), threading.Lock())
    deadline = time.monotonic() + max(0.0, wait_seconds)
    while (held := _try_generation_lease(local, lock_path)) is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise GenerationLeaseHeldError(f'generation lifecycle already active for {base_path}')
        time.sleep(min(_LEASE_RETRY_SECONDS, remaining))
    with held:
        # If the builder died inside a projection window, its last writer may
        # still be committing. No successor can start until that turn ends.
        if file_probe.path_exists(_control(base_path, _MEMORY_TURN)):
            with _projection_turn(base_path, wait=max(0, deadline - time.monotonic())):
                pass
        previous = getattr(_owners, 'held', ())
        _owners.held = (*previous, base_path)
        try:
            yield
        finally:
            _owners.held = previous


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
    except (OSError, UnicodeDecodeError) as exc:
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
    from daecore.relay_support.processes import pid_is_alive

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
    for result in remove_generation_family(base, target):
        if result.status not in {'removed', 'absent'}:
            raise RuntimeError(f'daecore: cannot clear orphan generation file {result.path}: {result.reason}')
    return target


class GenerationCandidateExistsError(RuntimeError):
    """A non-adopting producer would overwrite an unserved candidate."""


def next_generation_candidate(base: str | Path) -> Path | None:
    """Return the pointer-relative unserved candidate when one exists."""
    candidate = _next_generation_target(Path(base))
    return candidate if candidate is not None and file_probe.path_exists(candidate) else None


def _next_generation_target(base_path: Path) -> Path | None:
    try:
        pointer = _pointer.read_pointer(base_path)
    except GenerationActivationError:
        return None
    generation = (pointer.generation if pointer is not None else 0) + 1
    return _pointer.generation_path(base_path, generation)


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
    candidate = _next_generation_target(Path(base))
    return () if candidate is None else _quarantine_generation(
        candidate, reason='Unserved candidate retired before an authoritative replacement build.',
    )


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
    candidate = _next_generation_target(base_path)
    if candidate is None:
        # The recovery allocation policy in begin_generation is intentionally
        # unchanged. With an unusable served pointer there is no trustworthy
        # pointer-relative candidate to adopt.
        return CandidateAdoption(
            target=begin_generation(base_path),
            adopted=False,
            quarantined=(),
        )

    from daecore.storage.index.diagnostics import resume_source

    resumed = resume_source(base_path, candidate)
    if not file_probe.path_exists(candidate):
        return CandidateAdoption(
            target=begin_generation(base_path),
            adopted=False,
            quarantined=resumed,
        )
    if adopt_probe(candidate):
        return CandidateAdoption(
            target=candidate,
            adopted=True,
            quarantined=resumed,
        )

    quarantined = _quarantine_generation(candidate)
    return CandidateAdoption(
        target=begin_generation(base_path),
        adopted=False,
        quarantined=(*resumed, *quarantined),
    )


def _quarantine_generation(target: Path, *, reason: str = 'Candidate did not pass the current build adoption check.') -> tuple[Path, ...]:
    """Move a rejected candidate out of the numeric generation namespace."""
    from daecore.storage.index.diagnostics import quarantine

    return quarantine(_pointer.logical_index_base(target), target, reason=reason)


def verify_index_file(
    path: str | Path,
    *,
    encryption_key: bytes | None = None,
    allow_wal: bool = False,
) -> IndexVerification:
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
            version = metadata.get_meta(conn, 'schema_version')
            payloads_verified = version == str(schema.SCHEMA_VERSION)
            if payloads_verified:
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
    return IndexVerification(version, payloads_verified)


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
    verification = verify_index_file(built_path, encryption_key=encryption_key)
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
    if verification.payloads_verified:
        import logging

        from daecore.storage.index.diagnostics import mark_replacement

        try:
            for outcome in mark_replacement(base, generation=generation, schema_version=int(verification.schema_version)):
                logging.getLogger(__name__).warning('Index diagnostics retained: %s', outcome.reason)
        except Exception as exc:  # noqa: BLE001 - receipt failure cannot undo an already verified publication
            logging.getLogger(__name__).warning('Index diagnostic replacement evidence was not saved; data retained: %s', exc)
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


def _unlink_generation_set(victims) -> int:
    return sum(result.status == 'removed' for victim in victims for result in remove_generation_family(_pointer.logical_index_base(victim), victim))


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
