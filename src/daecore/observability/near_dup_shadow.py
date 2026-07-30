"""Append-only NDJSON shadow capture for the write-time near-duplicate gate.

The gate suppresses a fresh INSERT and reinforces an already-stored sibling
whenever the injected probe reports a cosine at or above the configured bar.
Nothing else records those suppressed writes, so the bar cannot be audited
after the fact: a suppressed write leaves only a reinforced target behind, and
the candidate wording that lost is recoverable only as an alternate phrasing
capped and FIFO-trimmed on that target.

This module records both sides of the decision so a rejection rate and a
labelable false-positive sample are computable without re-running retrieval:

  * ``suppressed`` — one row per gate-suppressed insert, carrying both content
    hashes, the matched record id, the cosine, and the threshold in force. In
    ``full`` capture mode the row additionally holds the candidate content
    VERBATIM plus a bounded excerpt of the matched content (a labeler must
    read the exact losing text to call it a true duplicate or a harmful false
    positive); the default ``metadata`` mode records only the content-free
    fields.
  * ``accepted``  — one CONTENT-FREE row per insert that the same armed gate
    evaluated and let through. This is the denominator; without it a count of
    suppressions is not a rate.

Only writes the gate actually EVALUATED are recorded. A disabled gate and the
``near_duplicate_probe_unavailable`` paths (no probe wired, or the probe
raised) produce no row at all: those writes were never eligible, and counting
them would inflate the accepted denominator with traffic the bar never judged.

Content posture. The sink is an ordinary plaintext file OUTSIDE the encrypted
store, so verbatim capture is an explicit operator decision, never a default:
``metadata`` mode (the default) keeps the rejection rate accruing without a
single stored body leaving the store, and ``full`` mode exists for a bounded
labeling campaign. Two lifecycle guards keep even ``full`` capture from
outliving the store's own governance: appends stop at a byte cap
(``DAECORE_NEAR_DUP_SHADOW_MAX_BYTES``, saturation surfaced on stderr and in
the report), and :func:`redact_records` strips captured bodies from rows that
reference a record id the memory lifecycle has forgotten or superseded —
hashes and byte counts survive so the rows still join, but the wording is
gone.

Durability. Query telemetry is prunable and rotates FIFO, which is correct for
call telemetry and wrong for evidence: a labeling pass must be able to re-read
the same rows weeks later. Each append here is fsync'd under the shared
cross-process path lock and the file never rotates, mirroring the durable
append used for the forget journal. The artifact janitor's never-touch list
names the file so a sweep cannot reclaim it. The byte cap therefore SATURATES
(new appends drop) rather than rotating: losing the newest evidence is
recoverable by raising the cap, losing the oldest silently is not.

Default path: ``<home>/near_dup_shadow.jsonl`` (auto-created on first write).
Override: ``DAECORE_NEAR_DUP_SHADOW_PATH=/some/path.jsonl``.
Modes:    ``DAECORE_NEAR_DUP_SHADOW=off`` (or ``0``) — capture is a no-op;
          unset / any other value — ``metadata`` (content-free, the default);
          ``DAECORE_NEAR_DUP_SHADOW=full`` — verbatim candidate capture.
Unrecognized values fall back to ``metadata``, never to ``full``: verbatim
capture must not be reachable through a typo.

Schema (one JSON object per line):
    {
      "schema_version": 1,
      "id":        "nds-<ISO_compact>-<micro>",   // sortable
      "ts":        "2026-07-29T14:32:18.443Z",
      "event":     "suppressed" | "accepted",
      "disposition": "reinforced_near" | "created",
      "threshold": 0.94,               // bar in force for THIS decision
      "cosine":    0.9612,             // suppressed: the matching cosine
      "nearest_cosine": 0.71,          // accepted: nearest projected cosine the
                                       //   probe reported, null when it found
                                       //   none. A value >= threshold marks an
                                       //   insert that cleared the bar but was
                                       //   released by a later guard (matched
                                       //   record gone or not activatable).
      "candidate_record_id":     "mem_...",   // content-addressed id
      "candidate_content_sha256": "<hex>",
      "candidate_content_bytes":  123,
      "content_captured":        false,        // suppressed rows: verbatim body
                                               //   present (full mode only)
      "candidate_content":       "...",        // suppressed rows, FULL MODE only
      "matched_record_id":       "mem_...",   // suppressed rows only
      "matched_content_sha256":  "<hex>",     // suppressed rows only
      "matched_content_bytes":   456,         // suppressed rows only
      "matched_content_excerpt": "...",       // suppressed rows, FULL MODE only
      "content_redacted":        true,         // present after lifecycle redaction
      "producer_kind": "agent_write",
      "producer_id":   "agent",
      "workspace_id":  "ws-..." | null
    }

Best-effort by contract: capture never blocks, delays, or alters a write. IO
errors are swallowed and surfaced on stderr so a read-only home or a full disk
stays visible without breaking the write path. Redaction shares that contract
toward its callers (a forget must never fail because its shadow could not be
rewritten) but reports its outcome so the caller can surface an unredacted
sink.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import envconf
from daecore.observability.rotate import serialized_path

DEFAULT_LOG_FILENAME: str = 'near_dup_shadow.jsonl'
SHADOW_SCHEMA_VERSION: int = 1

# Capture modes, least- to most-revealing. `metadata` is the default: the
# rejection rate accrues content-free. `full` is the labeling-campaign mode
# that captures the losing wording verbatim — an explicit operator opt-in
# because the sink is plaintext outside the encrypted store.
CAPTURE_MODE_OFF: str = 'off'
CAPTURE_MODE_METADATA: str = 'metadata'
CAPTURE_MODE_FULL: str = 'full'

_OFF_VALUES: frozenset[str] = frozenset({'0', 'off', 'false', 'no'})

# The matched record stays in the store and can be re-read by id, so its full
# body is not duplicated here. The excerpt is what survives if that record is
# later superseded or forgotten; the paired hash and byte count keep truncation
# detectable and exact joins possible.
MATCHED_EXCERPT_CHARS: int = 2000

# Every row field a display surface may carry. Read by
# :func:`read_content_free_events`; see that function for why this is an
# allowlist and not a list of the content keys written today.
CONTENT_FREE_FIELDS: tuple[str, ...] = (
    'schema_version',
    'id',
    'ts',
    'event',
    'disposition',
    'threshold',
    'cosine',
    'nearest_cosine',
    'candidate_record_id',
    'candidate_content_sha256',
    'candidate_content_bytes',
    'content_captured',
    'content_redacted',
    'matched_record_id',
    'matched_content_sha256',
    'matched_content_bytes',
    'producer_kind',
    'producer_id',
    'workspace_id',
)

# The row fields that hold stored wording. Redaction strips exactly these;
# everything else (hashes, byte counts, ids) survives so rows still join.
_CONTENT_FIELDS: tuple[str, ...] = ('candidate_content', 'matched_content_excerpt')

# Bound the lock wait so a contended sidecar can never become a write-path
# stall. Capture runs after the store lock is released, but an unbounded wait
# would still delay the caller; a timeout here drops the row instead.
_LOCK_TIMEOUT_SECONDS: float = 2.0


def log_path() -> Path:
    """Resolve the active shadow-capture path, honoring the path override."""
    override = envconf.get('DAECORE_NEAR_DUP_SHADOW_PATH')
    if override:
        return Path(override).expanduser()
    from daecore.paths import home
    return home() / DEFAULT_LOG_FILENAME


def capture_mode() -> str:
    """Resolve the active capture mode from ``DAECORE_NEAR_DUP_SHADOW``.

    Unset defaults to ``metadata``. Unrecognized values also resolve to
    ``metadata``, never ``full``: capturing stored wording in plaintext must
    require the exact opt-in spelling, not survive a typo of it.
    """
    raw = str(envconf.get('DAECORE_NEAR_DUP_SHADOW') or '').strip().lower()
    if raw in _OFF_VALUES:
        return CAPTURE_MODE_OFF
    if raw == CAPTURE_MODE_FULL:
        return CAPTURE_MODE_FULL
    return CAPTURE_MODE_METADATA


def is_enabled() -> bool:
    """Whether any capture (metadata or full) is active."""
    return capture_mode() != CAPTURE_MODE_OFF


def max_capture_bytes() -> int | None:
    """Byte cap for the sink file; None means unbounded (explicit <= 0).

    A non-numeric override (``64MB``) raises inside envconf's int coercion;
    it falls back to the registered default here so a typo'd cap can never
    crash the report verb through ``is_saturated`` or silently stop capture
    through ``record_event``'s broad guard.
    """
    try:
        value = int(envconf.get('DAECORE_NEAR_DUP_SHADOW_MAX_BYTES'))
    except (TypeError, ValueError):
        value = int(envconf.REGISTRY['DAECORE_NEAR_DUP_SHADOW_MAX_BYTES'].default)
    return value if value > 0 else None


def is_saturated() -> bool:
    """Whether the sink has reached its byte cap (new appends are dropping)."""
    cap = max_capture_bytes()
    if cap is None:
        return False
    try:
        return log_path().stat().st_size >= cap
    except OSError:
        return False


def content_sha256(content: str) -> str:
    """Stable content digest shared by both row kinds so they join exactly."""
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def suppressed_event(
    *,
    candidate_content: str,
    candidate_record_id: str,
    matched_record_id: str,
    matched_content: str,
    cosine: float | None,
    threshold: float,
    producer_kind: str,
    producer_id: str,
    workspace_id: str | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build the evidence row for one gate-suppressed insert.

    Hashes, byte counts, ids, and the cosine are always recorded — enough to
    count, join, and re-fetch whatever the store still holds. The candidate
    body itself rides only in ``full`` capture mode: labeling "true duplicate
    or reinforcement" against "harmful false positive" is a judgement about
    the two texts and a hash cannot be read, but verbatim wording in a
    plaintext sink outside the encrypted store is a labeling-campaign posture
    an operator opts into, not a default. ``content_captured`` records which
    posture produced the row so a labeling pass knows whether a readable
    sample exists without scanning for bodies.
    """
    encoded = candidate_content.encode('utf-8')
    matched_encoded = matched_content.encode('utf-8')
    full_capture = capture_mode() == CAPTURE_MODE_FULL
    event = _base_event('suppressed', now)
    event.update({
        'disposition': 'reinforced_near',
        'threshold': _as_float(threshold),
        'cosine': _as_float(cosine),
        'candidate_record_id': candidate_record_id,
        'candidate_content_sha256': content_sha256(candidate_content),
        'candidate_content_bytes': len(encoded),
        'content_captured': full_capture,
        'matched_record_id': matched_record_id,
        'matched_content_sha256': content_sha256(matched_content),
        'matched_content_bytes': len(matched_encoded),
        'producer_kind': producer_kind,
        'producer_id': producer_id,
        'workspace_id': workspace_id,
    })
    if full_capture:
        event['candidate_content'] = candidate_content
        event['matched_content_excerpt'] = matched_content[:MATCHED_EXCERPT_CHARS]
    return event


def accepted_event(
    *,
    content: str,
    record_id: str,
    nearest_cosine: float | None,
    threshold: float,
    producer_kind: str,
    producer_id: str,
    workspace_id: str | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build the content-free row for one insert the armed gate let through.

    ``content`` is hashed and measured here and is never written to the row —
    the accepted population is a denominator, not a labeling set. Producer
    fields are retained because the gate is armed only on the daemon-served
    path, whose traffic includes internal re-stamp and drain writes alongside
    agent writes; without them the denominator cannot be stratified.
    """
    event = _base_event('accepted', now)
    event.update({
        'disposition': 'created',
        'threshold': _as_float(threshold),
        'nearest_cosine': _as_float(nearest_cosine),
        'candidate_record_id': record_id,
        'candidate_content_sha256': content_sha256(content),
        'candidate_content_bytes': len(content.encode('utf-8')),
        'producer_kind': producer_kind,
        'producer_id': producer_id,
        'workspace_id': workspace_id,
    })
    return event


@contextmanager
def capture_scope() -> Iterator[dict[str, Any]]:
    """Defer one shadow row until the caller's critical section has ended.

    Yields a dict the caller assigns an ``event`` into. The row is emitted when
    this context exits, so callers enter it FIRST and the lock they hold LAST
    (``with capture_scope() as shadow, store_lock():``): context managers exit
    in reverse order, so the fsync'd append always runs with that lock already
    released. Reordering the two would move a disk write into the critical
    section.
    """
    pending: dict[str, Any] = {}
    try:
        yield pending
    finally:
        event = pending.pop('event', None)
        if event is not None:
            record_event(event)


def record_event(event: dict[str, Any]) -> bool:
    """Durably append one row. Returns True when written.

    Never raises: a capture failure must not alter the write it observes. A
    serialization bug would otherwise escape an IO-only guard and break every
    write, so the guard is deliberately broad.
    """
    if not is_enabled():
        return False
    try:
        line = json.dumps(event, ensure_ascii=False, separators=(',', ':')) + '\n'
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        cap = max_capture_bytes()
        with serialized_path(path, timeout_seconds=_LOCK_TIMEOUT_SECONDS):
            if cap is not None:
                # Saturate rather than rotate: the file is evidence, and
                # silently dropping the OLDEST rows would corrupt every rate
                # computed over it. Dropping the newest is visible (stderr +
                # report) and recoverable by raising the cap.
                try:
                    size = path.stat().st_size
                except FileNotFoundError:
                    size = 0
                if size >= cap:
                    print(
                        f'daecore near_dup_shadow: capture saturated at '
                        f'{size} bytes (cap {cap}); dropping new rows — raise '
                        f'DAECORE_NEAR_DUP_SHADOW_MAX_BYTES or archive the file',
                        file=sys.stderr,
                    )
                    return False
            # fsync per append: these rows are the only surviving evidence of a
            # write the gate refused, so a crash must not lose them the way
            # prunable call telemetry may be lost.
            with path.open('a', encoding='utf-8', newline='\n') as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        return True
    except Exception as exc:  # noqa: BLE001 — capture must never break a write
        print(
            f'daecore near_dup_shadow: append failed '
            f'({type(exc).__name__}: {exc})',
            file=sys.stderr,
        )
        return False


def redact_records(record_ids) -> int | None:
    """Strip captured bodies from rows referencing any of ``record_ids``.

    The memory lifecycle calls this when a record is forgotten or superseded:
    a plaintext sink must not keep wording the store's own governance has
    removed or corrected. Rows whose ``candidate_record_id`` OR
    ``matched_record_id`` is in the set lose exactly the content fields;
    hashes, byte counts, and ids survive so the rows still count and join.
    ``content_redacted`` marks what happened, and ``content_captured`` flips
    False so a labeling pass does not go looking for a body that is gone.

    Rewrites atomically (temp file + replace) under the shared path lock —
    the same lock every append and read takes, so no row is lost mid-rewrite.
    Lines that do not parse are preserved byte-for-byte: redaction must never
    destroy evidence it cannot read.

    Returns the number of rows redacted, or None when the rewrite failed —
    the caller's lifecycle operation must proceed either way (its own
    deletion is the priority), but it can surface an unredacted sink.
    """
    ids = {str(record_id) for record_id in record_ids if record_id}
    if not ids:
        return 0
    path = log_path()
    if not path.exists():
        return 0
    try:
        redacted = 0
        with serialized_path(path, timeout_seconds=_LOCK_TIMEOUT_SECONDS):
            raw_lines = path.read_bytes().split(b'\n')
            out_lines: list[bytes] = []
            for raw in raw_lines:
                stripped = raw.strip()
                if not stripped:
                    out_lines.append(raw)
                    continue
                try:
                    row = json.loads(stripped.decode('utf-8'))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    out_lines.append(raw)
                    continue
                if (
                    not isinstance(row, dict)
                    or not any(field in row for field in _CONTENT_FIELDS)
                    or not (
                        row.get('candidate_record_id') in ids
                        or row.get('matched_record_id') in ids
                    )
                ):
                    out_lines.append(raw)
                    continue
                for field in _CONTENT_FIELDS:
                    row.pop(field, None)
                row['content_captured'] = False
                row['content_redacted'] = True
                out_lines.append(
                    json.dumps(
                        row, ensure_ascii=False, separators=(',', ':'),
                    ).encode('utf-8')
                )
                redacted += 1
            if redacted:
                tmp = path.with_name(path.name + '.redact-tmp')
                with tmp.open('wb') as handle:
                    handle.write(b'\n'.join(out_lines))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
        return redacted
    except Exception as exc:  # noqa: BLE001 — a lifecycle op must not fail on its shadow
        print(
            f'daecore near_dup_shadow: redaction failed '
            f'({type(exc).__name__}: {exc}) — captured content for forgotten '
            f'or superseded records may remain at {path}',
            file=sys.stderr,
        )
        return None


# --------------------------------------------------------------------------
# Redaction obligations — durability for the lifecycle redaction hook.
# `redact_records` alone runs after the caller's commit, so a crash between
# the commit and the rewrite — or a rewrite failure whose stderr line nobody
# reads — left captured plaintext outliving its record forever, with nothing
# on disk saying redaction was still owed. The obligation sidecar is the
# durable statement of that debt: written before the deletion commits,
# retired only after a successful rewrite, retried by every later sweep.
# --------------------------------------------------------------------------

_PENDING_REDACTIONS_SUFFIX = '.pending-redactions.jsonl'


def pending_redactions_path() -> Path:
    """Sidecar holding record ids whose redaction has not yet succeeded.

    Lives beside the sink it governs — and follows the path override with
    it, because an obligation is meaningless apart from the file it must
    rewrite.
    """
    path = log_path()
    return path.with_name(path.name + _PENDING_REDACTIONS_SUFFIX)


def record_pending_redactions(record_ids) -> bool:
    """Durably persist a redaction obligation. Returns True when on disk.

    Lifecycle callers write this BEFORE their deletion or correction becomes
    durable, using the operation's ORIGINAL record ids: a crash-resumed
    forget has already lost its records, so any set derived from what is
    still present would silently exclude exactly the rows that most need
    redacting. An id that turns out to own no captured rows costs one no-op
    membership test at flush time.

    Never raises — the caller's lifecycle operation has priority. A failed
    append is announced on stderr and reported False; the caller then falls
    back to an immediate best-effort rewrite.
    """
    ids = sorted({str(record_id) for record_id in record_ids if record_id})
    if not ids:
        return True
    try:
        path = pending_redactions_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({'record_ids': ids}, separators=(',', ':')) + '\n'
        with serialized_path(path, timeout_seconds=_LOCK_TIMEOUT_SECONDS):
            # fsync per append, same discipline as the sink itself: the
            # obligation exists to survive exactly the crash windows an
            # OS-buffered write does not.
            with path.open('a', encoding='utf-8', newline='\n') as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        return True
    except Exception as exc:  # noqa: BLE001 — a lifecycle op must not fail on its shadow
        print(
            f'daecore near_dup_shadow: could not persist a redaction '
            f'obligation ({type(exc).__name__}: {exc}) — captured content '
            f'for the affected records may outlive them at {log_path()}',
            file=sys.stderr,
        )
        return False


def pending_redaction_ids() -> set[str]:
    """The outstanding obligation set.

    A torn tail line reads as never recorded (its fsync cannot have
    completed); an unreadable FILE reads as empty here but is left on disk
    untouched, so the debt it holds is deferred, not destroyed — a flush
    over an empty set retires nothing.
    """
    path = pending_redactions_path()
    if not path.exists():
        return set()
    ids: set[str] = set()
    try:
        with serialized_path(path, timeout_seconds=_LOCK_TIMEOUT_SECONDS):
            lines = path.read_text(encoding='utf-8').splitlines()
    except (OSError, UnicodeDecodeError):
        return set()
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            ids.update(
                str(record_id)
                for record_id in row.get('record_ids') or ()
                if record_id
            )
    return ids


def flush_pending_redactions() -> int | None:
    """Execute every outstanding obligation; retire only what succeeded.

    Returns the number of rows redacted, or None when the sink rewrite
    failed — the obligations then stay on disk for the next sweep. Ids whose
    rewrite succeeded are retired even when they matched no rows: an id with
    nothing captured owes nothing. Redaction is idempotent (an already
    redacted row has no content fields left), so a crash between the rewrite
    and the retire merely repeats a no-op.
    """
    pending = pending_redaction_ids()
    if not pending:
        return 0
    redacted = redact_records(pending)
    if redacted is None:
        return None
    _retire_pending_redactions(pending)
    return redacted


def _retire_pending_redactions(done: set[str]) -> None:
    """Rewrite the obligation file without ``done`` ids, atomically.

    The remainder is recomputed from the CURRENT file under the lock, not
    from the snapshot the flush started with, so an obligation recorded by a
    concurrent writer between the flush's read and this rewrite survives.
    """
    path = pending_redactions_path()
    try:
        with serialized_path(path, timeout_seconds=_LOCK_TIMEOUT_SECONDS):
            try:
                lines = path.read_text(encoding='utf-8').splitlines()
            except FileNotFoundError:
                return
            remaining: set[str] = set()
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    remaining.update(
                        str(record_id)
                        for record_id in row.get('record_ids') or ()
                        if record_id and str(record_id) not in done
                    )
            if not remaining:
                path.unlink(missing_ok=True)
                return
            tmp = path.with_name(path.name + '.tmp')
            payload = json.dumps(
                {'record_ids': sorted(remaining)}, separators=(',', ':'),
            ) + '\n'
            with tmp.open('w', encoding='utf-8', newline='\n') as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001 — retiring is bookkeeping, never a failure
        # The debt lingers; the worst outcome is a repeated idempotent redact.
        print(
            f'daecore near_dup_shadow: could not retire completed redaction '
            f'obligations ({type(exc).__name__}: {exc})',
            file=sys.stderr,
        )


def redact_records_durably(record_ids) -> int | None:
    """Obligation-first redaction for lifecycle callers.

    Persists the debt, then attempts it — and retires any OLDER outstanding
    debt in the same pass, so every correction and forget doubles as a retry
    point for the sink. When the obligation itself cannot be made durable,
    falls back to the immediate best-effort rewrite so a healthy sink on a
    failing obligation disk keeps its hygiene.
    """
    ids = {str(record_id) for record_id in record_ids if record_id}
    if not ids:
        return 0
    if record_pending_redactions(ids):
        return flush_pending_redactions()
    return redact_records(ids)


def read_events(*, event: str | None = None) -> list[dict[str, Any]]:
    """Read captured rows in append order. Malformed lines are skipped."""
    out: list[dict[str, Any]] = []
    for row in _parsed_rows():
        if event is not None and row.get('event') != event:
            continue
        out.append(row)
    return out


def read_content_free_events() -> tuple[list[dict[str, Any]], int]:
    """Read every captured row without content bodies, plus the unreadable count.

    Two things a display surface needs that :func:`read_events` cannot give it.
    A torn tail is invisible there — an interrupted append is skipped in
    silence, so a reader cannot report the file's integrity — and every row it
    returns carries the verbatim candidate body, which an operator report must
    never hold, let alone print.

    The projection is an ALLOWLIST rather than a drop-list of the content keys
    known today: a content field added to the row later would otherwise reach a
    caller that never asked for one. A line that parses to something other than
    an object counts as unreadable alongside a decode failure — both mean a row
    that cannot be accounted for. Undecodable bytes are substituted rather than
    raised, so a tear inside a multi-byte character costs that one row instead
    of the whole report.
    """
    rows: list[dict[str, Any]] = []
    unreadable = 0
    for raw in _snapshot_lines(tolerant=True):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            unreadable += 1
            continue
        if not isinstance(row, dict):
            unreadable += 1
            continue
        rows.append({key: row[key] for key in CONTENT_FREE_FIELDS if key in row})
    return rows, unreadable


def summarize() -> dict[str, Any]:
    """Rejection accounting over the captured population.

    ``rejection_rate`` is over EVALUATED writes only — both counts come from the
    armed gate, so the ratio is not diluted by writes it never judged. It is
    None when nothing has been captured yet rather than 0.0, which would read as
    a measured zero.

    Rows are counted as they are parsed rather than materialized: suppressed
    rows carry full candidate bodies, so an accumulated evidence file is not
    something a count should have to hold in memory.
    """
    suppressed = 0
    accepted = 0
    for row in _parsed_rows():
        if row.get('event') == 'suppressed':
            suppressed += 1
        elif row.get('event') == 'accepted':
            accepted += 1
    evaluated = suppressed + accepted
    return {
        'collection_enabled': is_enabled(),
        'capture_mode': capture_mode(),
        'saturated': is_saturated(),
        'path': str(log_path()),
        'evaluated_writes': evaluated,
        'suppressed_writes': suppressed,
        'accepted_writes': accepted,
        'rejection_rate': (suppressed / evaluated) if evaluated else None,
        # Redactions owed but not yet completed — nonzero means captured
        # content may still be on disk for records the store has already
        # forgotten or corrected; any forget sweep or correction retries.
        'pending_redactions': len(pending_redaction_ids()),
    }


def _snapshot_lines(*, tolerant: bool = False) -> list[str]:
    """Read the raw lines under the shared path lock, released before parsing.

    A reader never holds the append lock while a consumer works, and an absent
    or unreadable file reads as empty rather than raising — a report over
    evidence must not fail because no evidence exists yet.

    ``tolerant`` substitutes undecodable bytes instead of raising. An append
    torn mid-codepoint would otherwise make the WHOLE file undecodable, and a
    display path must survive that; the evidence path stays strict, because a
    labeler reading a substituted character as if it were the candidate's own
    wording is worse than being told the file cannot be read.
    """
    path = log_path()
    if not path.exists():
        return []
    try:
        with serialized_path(path, timeout_seconds=_LOCK_TIMEOUT_SECONDS):
            with path.open(
                'r', encoding='utf-8', errors='replace' if tolerant else 'strict',
            ) as handle:
                return handle.readlines()
    except OSError:
        return []


def _parsed_rows() -> Iterator[dict[str, Any]]:
    """Yield each well-formed row in append order.

    Malformed lines are skipped: a torn tail must not hide the rows before it.
    """
    for raw in _snapshot_lines():
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            yield row


def _base_event(event: str, now: datetime | None) -> dict[str, Any]:
    at = now or datetime.now(UTC)
    if at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    else:
        at = at.astimezone(UTC)
    iso_ts = at.strftime('%Y-%m-%dT%H:%M:%S.') + f'{at.microsecond // 1000:03d}Z'
    return {
        'schema_version': SHADOW_SCHEMA_VERSION,
        'id': f"nds-{at.strftime('%Y-%m-%dT%H%M%S-%f')}",
        'ts': iso_ts,
        'event': event,
    }


def _as_float(value: Any) -> float | None:
    """Round for readability; a non-numeric probe artifact records as null."""
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


__all__ = [
    'CAPTURE_MODE_FULL',
    'CAPTURE_MODE_METADATA',
    'CAPTURE_MODE_OFF',
    'CONTENT_FREE_FIELDS',
    'DEFAULT_LOG_FILENAME',
    'MATCHED_EXCERPT_CHARS',
    'SHADOW_SCHEMA_VERSION',
    'accepted_event',
    'capture_mode',
    'capture_scope',
    'content_sha256',
    'flush_pending_redactions',
    'is_enabled',
    'is_saturated',
    'log_path',
    'max_capture_bytes',
    'pending_redaction_ids',
    'pending_redactions_path',
    'read_content_free_events',
    'read_events',
    'record_event',
    'record_pending_redactions',
    'redact_records',
    'redact_records_durably',
    'suppressed_event',
    'summarize',
]
