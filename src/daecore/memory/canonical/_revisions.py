"""Canonical ownership of per-record edit revisions and publication epochs."""
from __future__ import annotations

import hmac
import json
import re
import secrets

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.records.revisions import (
    MemoryRevisionError,
    ObservedMemory,
    memory_revision,
    require_revision_token,
)

PUBLICATION_EPOCH_KEY = 'memory_publication_epoch'
_EPOCH = re.compile(r'[0-9a-f]{64}\Z')
_MAX_REVISION = (1 << 63) - 1


def checked_epoch(value) -> str:
    if not isinstance(value, str) or _EPOCH.fullmatch(value) is None:
        raise MemoryStoreIntegrityError('the memory publication epoch is missing or malformed')
    return value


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
            'replacement_changed',
            f'Replacement {present[0]} already exists. Inspect it and supply its replacement_revision '
            'before choosing to reuse it.',
        )


def advance_record(conn, record_id: str) -> None:
    """Advance a held record's state without decoding or rewriting its body."""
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
