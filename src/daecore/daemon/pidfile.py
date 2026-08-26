"""Versioned daemon pidfile contract — one writer, one parser, explicit trust.

``daemon.pid`` is the daemon's published identity record. Exactly one schema
is written (``PIDFILE_SCHEMA``); every lifecycle transition rewrites the same
complete document with only ``state`` (and transition metadata) changed, so a
reader never loses the host/port/identity fields to a state change.

Trust is caller-specific. The parser classifies and surfaces fields; it never
decides trust. Each consumer may rely only on its row:

======================  =====================================================
Caller                  May trust (after its own liveness/health validation)
======================  =====================================================
Singleton check         ``pid``, ``host``, ``port``, ``python_executable``,
(``serve``)             ``config``
Launcher adoption       ``pid``, ``host``, ``port``, ``python_executable``,
                        ``config``, ``runtime_fingerprint``, ``version``
Stable relay (mirror)   ``host``, ``port``, ``tool_timeout_sec``,
                        ``attach_token``, ``python_executable``, and the
                        generation tuple (``pid``, ``started_at``,
                        ``runtime_fingerprint``)
Attachment clients      ``attach_token`` — only alongside ``host``/``port``
                        from the same read, never from a cached value
Update replacement      ``version``, ``runtime_fingerprint`` (as evidence to
                        validate, never authority to select a runtime)
Runtime state           ``state``, ``pid``
``status`` rendering    display-only: any field, no decision authority
Assurance probes        ``pid`` (liveness input only)
======================  =====================================================

A document without a ``schema`` field is a legacy shape (rich dict, draining
dict, or bare integer PID) from a pre-schema daemon; it is classified
``legacy`` and is trusted only far enough to validate liveness and drive
replacement of that daemon. A document with a newer schema than this runtime
understands is ``unsupported`` and receives the same replacement-only trust.

The stable stdio relay may not import this package; it carries a mirrored
parser (``scripts/mcp_relay.py``) pinned to this one by an exact
compatibility test over every written and legacy shape.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore._atomic_file import atomic_write_bytes
from daecore._exclusive_lock import LockHeldError, acquire_exclusive

PIDFILE_SCHEMA = 2

STATE_RUNNING = 'running'
STATE_DRAINING = 'draining'
STATE_SHUTDOWN_INCOMPLETE = 'shutdown-incomplete'

_KNOWN_STATES = frozenset({
    STATE_RUNNING,
    STATE_DRAINING,
    STATE_SHUTDOWN_INCOMPLETE,
})

_PIDFILE_WRITE_LOCK = threading.RLock()
_PIDFILE_WRITE_RETRY_DELAYS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)


@contextmanager
def _publication_lock(path: Path) -> Iterator[None]:
    """Serialize every cooperating pidfile writer across processes."""
    lock_path = path.with_name(f'.{path.name}.publish.lock')
    manager = None
    for delay in _PIDFILE_WRITE_RETRY_DELAYS:
        if delay:
            time.sleep(delay)
        candidate = acquire_exclusive(
            lock_path,
            contention_message=f'another process is publishing {path}',
        )
        try:
            candidate.__enter__()
        except LockHeldError:
            continue
        manager = candidate
        break
    if manager is None:
        raise OSError(f'timed out waiting to publish daemon pidfile: {path}')
    try:
        yield
    finally:
        manager.__exit__(None, None, None)


def _publish_payload(path: Path, payload: bytes) -> None:
    for delay in _PIDFILE_WRITE_RETRY_DELAYS:
        if delay:
            time.sleep(delay)
        if atomic_write_bytes(path, payload):
            return
    raise OSError(f'cannot atomically publish daemon pidfile: {path}')


@dataclass(frozen=True)
class PidfileRead:
    """One classified parse of a pidfile document.

    ``kind`` is ``'current'`` (this schema), ``'legacy'`` (pre-schema shapes,
    including a bare integer PID), or ``'unsupported'`` (newer schema).
    ``fields`` carries the raw surviving key/value pairs for display and for
    the caller-specific trust rows above.
    """

    kind: str
    schema: int | None
    state: str
    pid: int | None
    fields: dict

    @property
    def trusted_schema(self) -> bool:
        return self.kind == 'current'

    @property
    def complete_current_identity(self) -> bool:
        """Whether this schema-2 record carries its state-required identity."""
        if self.kind != 'current' or self.pid is None or self.pid <= 0:
            return False
        host = self.fields.get('host')
        raw_port = self.fields.get('port')
        if (
            not isinstance(host, str)
            or not host.strip()
            or isinstance(raw_port, bool)
            or not isinstance(raw_port, int)
        ):
            return False
        port = raw_port
        if not 1 <= port <= 65535 or self.state not in _KNOWN_STATES:
            return False
        if self.state in {STATE_RUNNING, STATE_DRAINING}:
            token = self.fields.get('attach_token')
            return isinstance(token, str) and bool(token)
        return True


def mint_attach_token() -> str:
    """Per-daemon-run attachment secret published in the pidfile.

    Possession proves the caller can read the installation's pidfile — the
    same user-scoped trust plane as the store itself. Loopback origin, PID,
    or MCP client metadata are never identity.
    """
    return secrets.token_urlsafe(32)


def running_record(
    *,
    pid: int,
    host: str,
    port: int,
    started_at: float,
    tool_timeout_sec: float | None,
    version: str,
    runtime_fingerprint: str,
    python_executable: str,
    config: str | None,
    attach_token: str,
    process_executable: str | None = None,
) -> dict:
    record = {
        'schema': PIDFILE_SCHEMA,
        'state': STATE_RUNNING,
        'pid': pid,
        'host': host,
        'port': port,
        'started_at': started_at,
        'tool_timeout_sec': tool_timeout_sec,
        'version': version,
        'runtime_fingerprint': runtime_fingerprint,
        'python_executable': python_executable,
        'config': config,
        'attach_token': attach_token,
    }
    if process_executable is not None:
        record['process_executable'] = process_executable
    return record


def write_pidfile(path: Path, record: dict) -> None:
    """Durably publish one complete pidfile through a unique staging file."""
    with _PIDFILE_WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(record, indent=2).encode('utf-8')
        with _publication_lock(path):
            _publish_payload(path, payload)


def remove_pidfile(path: Path, *, expected_pid: int) -> bool:
    """Remove only the record still owned by ``expected_pid``.

    Uses the same cross-process publication lock as writers and state
    transitions. This closes the port-down race where one launcher terminates
    an old daemon, a peer starts the successor, and the first launcher then
    unlinks the successor's newly published record. ``False`` means the file
    was unreadable or now belongs to another process and was left untouched.
    """
    with _PIDFILE_WRITE_LOCK:
        with _publication_lock(path):
            record = read_pidfile(path)
            if record is None:
                return not path.exists()
            if record.pid != expected_pid:
                return False
            try:
                path.unlink()
            except FileNotFoundError:
                return True
            return True


def transition_state(path: Path, state: str, *, pid: int) -> None:
    """Rewrite the pidfile with ``state`` changed and identity preserved.

    Only the process named by an existing current-schema record may change
    it. A missing, unreadable, legacy, unsupported, or foreign-process record
    is never replaced: doing so could either discard the endpoint/token or
    let a retiring process overwrite a successor daemon's identity.
    """
    if state not in _KNOWN_STATES:
        raise ValueError(f'unknown pidfile state: {state!r}')
    with _PIDFILE_WRITE_LOCK:
        with _publication_lock(path):
            existing = None
            for delay in _PIDFILE_WRITE_RETRY_DELAYS:
                if delay:
                    time.sleep(delay)
                existing = read_pidfile(path)
                if existing is not None or not path.exists():
                    break
            if existing is None:
                raise OSError(
                    f'cannot transition absent or unreadable daemon pidfile: '
                    f'{path}'
                )
            if existing.kind != 'current':
                raise OSError(
                    f'cannot transition {existing.kind} daemon pidfile: {path}'
                )
            if existing.pid != pid:
                raise OSError(
                    'daemon pidfile belongs to another process; refusing state '
                    f'transition ({existing.pid!r} != {pid!r}): {path}'
                )
            record = dict(existing.fields)
            record['schema'] = PIDFILE_SCHEMA
            record['state'] = state
            record['pid'] = pid
            payload = json.dumps(record, indent=2).encode('utf-8')
            _publish_payload(path, payload)


def read_pidfile(path: Path) -> PidfileRead | None:
    """Parse and classify ``daemon.pid``; None when absent or malformed."""
    try:
        raw = path.read_text(encoding='utf-8')
    except (OSError, UnicodeError):
        return None
    return parse_pidfile_document(raw)


def parse_pidfile_document(raw: str) -> PidfileRead | None:
    """Classify one pidfile document (mirrored verbatim in the stable relay)."""
    text = raw.strip()
    if not text:
        return None
    try:
        pid = int(text)
    except ValueError:
        pid = None
    if pid is not None and pid > 0:
        return PidfileRead(
            kind='legacy', schema=None, state=STATE_RUNNING, pid=pid, fields={'pid': pid},
        )
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    raw_pid = data.get('pid')
    if isinstance(raw_pid, bool):
        parsed_pid = None
    else:
        try:
            parsed_pid = int(raw_pid) if raw_pid is not None else None
        except (TypeError, ValueError):
            parsed_pid = None
    if parsed_pid is not None and parsed_pid <= 0:
        parsed_pid = None
    state = data.get('state')
    if not isinstance(state, str) or not state:
        state = STATE_RUNNING
    schema = data.get('schema')
    if schema is None:
        kind = 'legacy'
        schema_value = None
    elif not isinstance(schema, bool) and isinstance(schema, int) and schema == PIDFILE_SCHEMA:
        kind = 'current'
        schema_value = schema
    elif not isinstance(schema, bool) and isinstance(schema, int) and schema > PIDFILE_SCHEMA:
        kind = 'unsupported'
        schema_value = schema
    else:
        # An older or non-integer schema value was never written by any
        # release; refuse to classify rather than guess.
        return None
    fields = dict(data)
    fields['pid'] = parsed_pid
    return PidfileRead(
        kind=kind, schema=schema_value, state=state, pid=parsed_pid, fields=fields,
    )
