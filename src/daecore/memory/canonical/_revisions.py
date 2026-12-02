"""Canonical ownership of per-record edit revisions and publication epochs."""
from __future__ import annotations

import hmac
import json
import secrets
from collections.abc import Iterable
from datetime import datetime

from daecore.digests import is_sha256
from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.canonical.query_projection import padded_time_sql
from daecore.memory.records.revisions import (
    MemoryRevisionError,
    ObservedMemory,
    memory_revision,
    require_revision_token,
)
from daecore.memory.records.schema import parse_time

PUBLICATION_EPOCH_KEY = 'memory_publication_epoch'
_MAX_REVISION = (1 << 63) - 1


def checked_epoch(value) -> str:
    if not is_sha256(value):
        raise MemoryStoreIntegrityError('the memory publication epoch is missing or malformed')
    return value


def publication_epoch(conn, *, database: str = 'main') -> str:
    if database not in ('main', 'canonical_memory'):
        raise ValueError('unknown canonical database')
    row = conn.execute(f'SELECT value FROM {database}.daecore_meta WHERE key=?', (PUBLICATION_EPOCH_KEY,)).fetchone()
    return checked_epoch(row[0] if row is not None else None)


def next_revision(current: int | None, *, changed: bool) -> int:
    if current is None:
        return 1
    if type(current) is not int or not 1 <= current <= _MAX_REVISION:
        raise MemoryStoreIntegrityError('the memory state revision is malformed')
    if changed and current == _MAX_REVISION:
        raise MemoryStoreIntegrityError('the memory state revision cannot advance')
    return current + int(changed)


def observe(record, row) -> ObservedMemory:
    if record.incarnation_id != row['incarnation_id']:
        raise MemoryStoreIntegrityError('the memory payload and its stored incarnation disagree')
    return ObservedMemory(record, _row_revision(row))


def _row_revision(row) -> str:
    if row['state_revision'] is None:
        raise MemoryStoreIntegrityError('the retained memory state revision is missing')
    revision = next_revision(row['state_revision'], changed=False)
    return memory_revision(
        epoch=checked_epoch(row['publication_epoch']), record_id=row['id'],
        incarnation_id=row['incarnation_id'], state_revision=revision,
    )


def read_revisions(conn, record_ids) -> dict[str, str]:
    """Read a bounded requested set of state handles in one canonical snapshot."""
    if not record_ids:
        return {}
    return {row['id']: _row_revision(row) for row in conn.execute(
        'SELECT id, incarnation_id, state_revision, '
        '(SELECT value FROM daecore_meta WHERE key=?) AS publication_epoch '
        'FROM records WHERE id IN (SELECT value FROM json_each(?)) '
        'AND id NOT IN (SELECT record_id FROM record_holds)',
        (PUBLICATION_EPOCH_KEY, json.dumps(list(record_ids))),
    )}


def receipt_revisions(conn, record_ids) -> dict[str, str]:
    """Capture required receipt handles before the write can commit."""
    revisions = read_revisions(conn, record_ids)
    if revisions.keys() != set(record_ids):
        raise MemoryStoreIntegrityError('a mutation receipt names an unavailable retained participant')
    return revisions


def require_revisions(conn, expected) -> None:
    """Check all reviewed targets before writes in the canonical transaction."""
    if not conn.in_transaction:
        raise RuntimeError('reviewed-state checks require the mutation transaction')
    if not expected:
        return  # Internal source/lifecycle operations have their own authority.
    for value in expected.values():
        require_revision_token(value)
    revisions = read_revisions(conn, expected)
    for record_id, token in expected.items():
        actual = revisions.get(record_id)
        if actual is None or not hmac.compare_digest(actual, token):
            raise MemoryRevisionError(
                'memory_changed',
                f'Memory {record_id} changed or is no longer available as reviewed. '
                'Inspect it again before deciding on a new change.',
            )


def require_absent(conn, record_ids) -> None:
    """A replacement prepared as new must still be absent when writing starts."""
    if not record_ids:
        return
    present = conn.execute(
        'SELECT id FROM records WHERE id IN (SELECT value FROM json_each(?)) LIMIT 1',
        (json.dumps(list(record_ids)),),
    ).fetchone()
    if present is not None:
        raise MemoryRevisionError(
            'replacement_revision_required',
            f'Replacement {present[0]} already exists. Inspect it and supply its replacement_revision '
            'before choosing to reuse it.',
        )


def advance_record(conn, record_id: str) -> None:
    """Advance a record's edit token when its state changes outside the stored body."""
    row = conn.execute('SELECT state_revision FROM records WHERE id=?', (record_id,)).fetchone()
    if row is None:
        return  # Releasing an orphan hold does not create a missing record.
    revision = next_revision(row[0], changed=True)
    conn.execute('UPDATE records SET state_revision=? WHERE id=?', (revision, record_id))


def rotate_publication_epoch(conn) -> None:
    """Invalidate pre-publication handles inside the caller's fenced transaction."""
    if not conn.in_transaction:
        raise RuntimeError('memory publication epoch rotation requires an owned transaction')
    updated = conn.execute(
        'UPDATE daecore_meta SET value=? WHERE key=?',
        (secrets.token_hex(32), PUBLICATION_EPOCH_KEY),
    )
    if updated.rowcount != 1:
        raise MemoryStoreIntegrityError('the memory publication epoch cannot be rotated')


def require_write_time(conn, record_ids: Iterable[str], at: datetime) -> None:
    """Refuse a local change earlier than its records, current notes or retained events.

    Call under the canonical writer lock, before mutating storage. The
    event-time index includes removals whose citation set is now empty; a
    withdrawn note keeps no time. Receipt starts a new local clock
    boundary; carried source dates, those of a note still as it was
    carried included, remain provenance and cannot block an immediate
    edit. A note written or edited here counts again.
    """
    from daecore.memory.canonical.errors import MemoryWriteTimeError

    at = parse_time(at)
    for record_id in dict.fromkeys(record_ids):
        row = conn.execute(
            'SELECT created_at, updated_at, invalid_at, payload FROM records WHERE id=?', (record_id,),
        ).fetchone()
        if row is None:
            continue
        try:
            latest = _latest_local_time(conn, record_id, row)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise MemoryStoreIntegrityError(f'memory {record_id} has an invalid stored timestamp') from exc
        if at < latest:
            raise MemoryWriteTimeError.precedes(record_id, at, latest)


def _latest_local_time(conn, record_id: str, row) -> datetime:
    """The newest time this installation wrote for one record; ``ValueError`` when one is unusable."""
    from daecore.memory.records.contracts import ANNOTATIONS_KEY

    times = [value for value in tuple(row)[:3] if value is not None]
    if any(not isinstance(value, str) or not value for value in times):
        raise ValueError('missing stored date')
    stored_times = [parse_time(value) for value in times]
    receipt = conn.execute(
        "SELECT rowid, payload FROM events WHERE record_id=? AND event_type='arrived' "
        'ORDER BY rowid DESC LIMIT 1',
        (record_id,),
    ).fetchone()
    latest_event = _latest_event_time(conn, record_id, receipt)
    carried = set()
    if receipt is not None:
        stored_times = []
        carried = set(json.loads(receipt['payload'])['metadata']['carried_notes'])
    # A note records no event: its write time is stored with it.
    metadata = json.loads(row['payload']).get('metadata') or {}
    stored_times.extend(parse_time(note['at']) for note in metadata.get(ANNOTATIONS_KEY) or []
                        if note['revision'] not in carried)
    if latest_event is not None:
        stored_times.append(latest_event)
    return max(stored_times)


def _latest_event_time(conn, record_id: str, receipt) -> datetime | None:
    """The newest event time since the record's receipt, or across its whole history."""
    event_time = padded_time_sql('created_at')
    local_clause = ' AND rowid >= ?' if receipt is not None else ''
    parameters = (record_id, receipt[0]) if receipt is not None else (record_id,)
    latest = conn.execute(
        f'SELECT {event_time} AS at FROM events WHERE record_id=?{local_clause} '
        f'ORDER BY {event_time} DESC LIMIT 1', parameters,
    ).fetchone()
    if latest is None:
        return None
    if not isinstance(latest['at'], str) or not latest['at']:
        raise ValueError('missing event date')
    return parse_time(latest['at'])
