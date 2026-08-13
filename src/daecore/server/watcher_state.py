"""Durable operator-visible state for automatic corpus synchronization."""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from daecore._atomic_file import atomic_write_bytes
from daecore.paths import home

SCHEMA_VERSION = 2
_LOCK = threading.Lock()
# Parsed pause map memo keyed by the file's stat identity: readers sit on hot
# paths (every queued corpus event, every recovery-loop path, every /health
# request), and the file changes at most a handful of times per day. The stat
# is the cheap cross-process freshness check; a mutated file re-parses.
_CACHE_IDENTITY: tuple[int, int] | None = None
_CACHE_MAP: dict[str, CorpusWatcherPause] = {}
_CROSS_PROCESS_LOCK_ATTEMPTS = 20
_CROSS_PROCESS_LOCK_RETRY_SECONDS = 0.05


@dataclass(frozen=True)
class CorpusWatcherPause:
    scope: str
    reason: str
    detail: str
    required_action: str
    latched_at: str


# Durable per-scope record of failed automatic policy-replay rebuilds. The
# boot-time replay re-attempts a latched scope's rebuild on every daemon
# start; without cross-boot memory, a rebuild that fails for a persistent
# reason (observed: a provider-level embed crash) re-burns a full build per
# daemon replacement, forever. Throttle state, not safety state: junk here
# degrades to "retry as before", never to a dropped pause.
_REPLAY_FAILURE_KEY = 'policy_replay_failures'


@dataclass(frozen=True)
class PolicyReplayFailure:
    scope: str
    count: int
    detail: str
    last_at: str


def watcher_state_path() -> Path:
    return home() / 'watcher-state.json'


def _unreadable_pause(detail: str) -> CorpusWatcherPause:
    # A wildcard pause is cleared only by a completed global publication
    # (`clear_corpus_pause(scope=None)`), so the remedy must be the command
    # that reaches it. Doctor can diagnose this state but cannot repair it.
    return CorpusWatcherPause(
        scope='*',
        reason='watcher_state_unreadable',
        detail=detail,
        required_action='daecore refresh --all',
        latched_at='',
    )


def _read_pause_map(*, strict: bool = False) -> dict[str, CorpusWatcherPause]:
    """Read all scoped pauses; optionally raise when state is unreadable.

    Non-strict reads memoize the parsed map behind the file's
    ``(mtime_ns, size)`` identity, so hot-path callers pay one ``stat`` per
    read instead of a full read+parse. Strict readers (the read-modify-write
    path under the cross-process lock) always parse fresh.
    """
    global _CACHE_IDENTITY, _CACHE_MAP
    path = watcher_state_path()
    identity: tuple[int, int] | None = None
    if not strict:
        try:
            stat = path.stat()
            identity = (stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            with _LOCK:
                _CACHE_IDENTITY = None
                _CACHE_MAP = {}
            return {}
        except OSError:
            identity = None
        if identity is not None:
            with _LOCK:
                if identity == _CACHE_IDENTITY:
                    return dict(_CACHE_MAP)
    try:
        raw = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return {}
    except OSError as exc:
        if strict:
            raise
        pause = _unreadable_pause(f'{type(exc).__name__}: {exc}')
        return {pause.scope: pause}
    try:
        payload = json.loads(raw)
        if payload.get('schema_version') != SCHEMA_VERSION:
            # Any other version fails closed through the unreadable wildcard
            # below; `daecore refresh --all` clears the file either way.
            raise ValueError('unsupported schema version')
        pauses = payload.get('corpus_pauses') or {}
        if not isinstance(pauses, dict):
            raise TypeError('corpus_pauses must be an object')
        out: dict[str, CorpusWatcherPause] = {}
        for key, raw_pause in pauses.items():
            if not isinstance(raw_pause, dict):
                raise TypeError('corpus pause must be an object')
            scope = str(raw_pause.get('scope') or key).strip()
            if not scope:
                raise ValueError('corpus pause scope must be non-empty')
            out[scope] = CorpusWatcherPause(
                scope=scope,
                reason=str(raw_pause['reason']),
                detail=str(raw_pause['detail']),
                required_action=str(raw_pause['required_action']),
                latched_at=str(raw_pause['latched_at']),
            )
        if not strict and identity is not None:
            # Stamp with the PRE-read identity: if the file mutated between
            # the stat and the read, the stale identity forces a re-parse on
            # the next call instead of pinning newer content to an older key.
            with _LOCK:
                _CACHE_IDENTITY = identity
                _CACHE_MAP = dict(out)
        return out
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        if strict:
            raise OSError(f'watcher state is unreadable: {exc}') from exc
        pause = _unreadable_pause(f'{type(exc).__name__}: {exc}')
        return {pause.scope: pause}


def read_corpus_pauses() -> tuple[CorpusWatcherPause, ...]:
    """Return every durable pause in stable scope order."""
    pauses = _read_pause_map()
    return tuple(pauses[key] for key in sorted(pauses))


def read_corpus_pause(*, scope: str | None = None) -> CorpusWatcherPause | None:
    """Read one scope's pause; unreadable state fails closed via the wildcard."""
    pauses = _read_pause_map()
    if not pauses:
        return None
    if scope is not None:
        normalized = str(scope).strip()
        return pauses.get(normalized) or pauses.get('*')
    return pauses[sorted(pauses)[0]]


@contextmanager
def _cross_process_state_lock():
    """OS-level exclusion for the read-modify-write on the state file.

    The daemon latches pauses while a CLI refresh clears them — different
    processes, so the in-process ``_LOCK`` cannot serialize the RMW and
    atomic writes alone would let one side drop or resurrect the other's
    just-written pause. Holders keep the lock for microseconds; contention
    resolves in a few short retries, and a persistently held lock raises the
    same ``OSError`` contract the writers already carry.
    """
    from daecore.daemon.filelock import acquire_held_lock

    lock_path = watcher_state_path().with_suffix('.lock')
    for _attempt in range(_CROSS_PROCESS_LOCK_ATTEMPTS):
        lock = acquire_held_lock(lock_path)
        if lock is not None:
            with lock:
                yield
            return
        time.sleep(_CROSS_PROCESS_LOCK_RETRY_SECONDS)
    raise OSError(f'watcher state is locked by another process at {lock_path}')


def _read_replay_failures() -> dict[str, PolicyReplayFailure]:
    """Parse the replay-failure map; ALWAYS tolerant.

    Junk throttle state must never block latching or clearing a pause (the
    safety ops read pauses strictly), so a malformed key or record degrades
    to an empty/partial map — the pre-throttle retry behavior — instead of
    raising.
    """
    path = watcher_state_path()
    try:
        raw = path.read_text(encoding='utf-8')
    except OSError:
        return {}
    try:
        payload = json.loads(raw)
        entries = payload.get(_REPLAY_FAILURE_KEY) or {}
        if not isinstance(entries, dict):
            return {}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    out: dict[str, PolicyReplayFailure] = {}
    for key, rec in entries.items():
        if not isinstance(rec, dict):
            continue
        scope = str(rec.get('scope') or key).strip()
        if not scope:
            continue
        try:
            count = max(0, int(rec.get('count') or 0))
        except (TypeError, ValueError):
            count = 0
        out[scope] = PolicyReplayFailure(
            scope=scope,
            count=count,
            detail=str(rec.get('detail') or ''),
            last_at=str(rec.get('last_at') or ''),
        )
    return out


def read_policy_replay_failures() -> dict[str, PolicyReplayFailure]:
    """Every scope's durable policy-replay failure record (tolerant read)."""
    return _read_replay_failures()


def _write_state(
    pauses: dict[str, CorpusWatcherPause],
    replay_failures: dict[str, PolicyReplayFailure] | None = None,
) -> None:
    global _CACHE_IDENTITY
    path = watcher_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        'schema_version': SCHEMA_VERSION,
        'corpus_pauses': {
            scope: asdict(pause) for scope, pause in sorted(pauses.items())
        },
    }
    # Additive under the same schema version: older readers only touch
    # `corpus_pauses` and ignore this key; an older WRITER drops it, which
    # merely resets the throttle to the retry-every-boot behavior.
    if replay_failures:
        payload[_REPLAY_FAILURE_KEY] = {
            scope: asdict(record)
            for scope, record in sorted(replay_failures.items())
        }
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(',', ':')) + '\n'
    ).encode('utf-8')
    if not atomic_write_bytes(path, encoded):
        raise OSError(f'could not persist corpus watcher pauses at {path}')
    # Callers hold _LOCK; a None identity simply forces the next read to
    # re-stat and re-parse the freshly written file.
    _CACHE_IDENTITY = None


def _write_pause_map(pauses: dict[str, CorpusWatcherPause]) -> None:
    """Write pauses while PRESERVING the co-resident replay-failure records."""
    _write_state(pauses, _read_replay_failures())


def latch_corpus_pause(
    *,
    scope: str,
    reason: str,
    detail: str,
    required_action: str,
) -> bool:
    """Persist the first pause cause for one workspace scope."""
    normalized_scope = str(scope).strip()
    if not normalized_scope:
        raise ValueError('corpus watcher pause scope must be non-empty')
    with _LOCK, _cross_process_state_lock():
        pauses = _read_pause_map(strict=True)
        if normalized_scope in pauses or '*' in pauses:
            return False
        pause = CorpusWatcherPause(
            scope=normalized_scope,
            reason=str(reason),
            detail=str(detail),
            required_action=str(required_action),
            latched_at=datetime.now(UTC).isoformat(),
        )
        pauses[normalized_scope] = pause
        _write_pause_map(pauses)
        return True


def clear_corpus_pause(*, scope: str | None = None) -> bool:
    """Clear one repaired workspace pause, or every pause after a full refresh.

    A scoped clear also drops the scope's policy-replay failure record: the
    completed publication is exactly the proof the throttle was waiting for.
    The unscoped clear removes the whole file, failure records included.
    """
    global _CACHE_IDENTITY
    with _LOCK, _cross_process_state_lock():
        path = watcher_state_path()
        if scope is not None:
            pauses = _read_pause_map(strict=True)
            failures = _read_replay_failures()
            normalized = str(scope).strip()
            had_pause = normalized in pauses
            had_failure = normalized in failures
            if not had_pause and not had_failure:
                return False
            pauses.pop(normalized, None)
            failures.pop(normalized, None)
            if pauses or failures:
                _write_state(pauses, failures)
                return had_pause
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        _CACHE_IDENTITY = None
        return True if scope is None else had_pause


def record_policy_replay_failure(scope: str, detail: str) -> int:
    """Durably count one failed automatic policy-replay rebuild for ``scope``.

    Returns the new consecutive-failure count. The count feeds the boot-time
    replay throttle; a successful scoped or global publication clears it via
    :func:`clear_corpus_pause`.
    """
    normalized = str(scope).strip()
    if not normalized:
        raise ValueError('replay failure scope must be non-empty')
    with _LOCK, _cross_process_state_lock():
        pauses = _read_pause_map(strict=True)
        failures = _read_replay_failures()
        previous = failures.get(normalized)
        count = (previous.count if previous is not None else 0) + 1
        failures[normalized] = PolicyReplayFailure(
            scope=normalized,
            count=count,
            detail=str(detail)[:500],
            last_at=datetime.now(UTC).isoformat(),
        )
        _write_state(pauses, failures)
        return count


__all__ = [
    'CorpusWatcherPause',
    'PolicyReplayFailure',
    'clear_corpus_pause',
    'latch_corpus_pause',
    'read_corpus_pause',
    'read_corpus_pauses',
    'read_policy_replay_failures',
    'record_policy_replay_failure',
    'watcher_state_path',
]
