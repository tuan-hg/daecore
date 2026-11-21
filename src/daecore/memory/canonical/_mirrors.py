"""Durable mirror reconciliation and consent revocation."""
from __future__ import annotations

import json
from contextlib import closing

from daecore.evidence_identity import EvidenceKind
from daecore.memory.canonical import (
    _erasure,
    _imported_files,
    _returns,
    _rows,
)
from daecore.memory.canonical.errors import (
    MemoryStoreIntegrityError,
)
from daecore.memory.records.schema import (
    format_time,
    parse_time,
)


def record_ids(conn, consent_key: str) -> tuple[str, ...]:
    'Inventory one consent unit; unreadable imported ownership is not absence.'
    records: list[str] = []
    with closing(conn.execute(
        'SELECT id, payload FROM records ORDER BY id'
    )) as cursor:
        for row in cursor:
            record_id = str(row['id'])
            imported = record_id.startswith(EvidenceKind.IMPORTED.prefix)
            try:
                payload = json.loads(row['payload'])
            except (TypeError, ValueError):
                payload = None
            if not isinstance(payload, dict) or payload.get('origin') != 'imported':
                if not imported:
                    continue
                raise MemoryStoreIntegrityError(
                    'native mirror inventory cannot classify held imported '
                    f'record {record_id}; run `daecore doctor -v`'
                ) from None
            metadata = payload.get('metadata')
            family = (
                metadata.get('_daecore_source_consent_key')
                if isinstance(metadata, dict)
                else None
            )
            if not imported or not isinstance(family, str) or not family:
                raise MemoryStoreIntegrityError(
                    'native mirror inventory cannot classify imported record '
                    f'{record_id}; run `daecore doctor -v`'
                )
            if family == consent_key:
                records.append(record_id)
    return tuple(records)


def presence_states(conn):
    'Read the durable evidence used to confirm source absence.'
    from daecore.memory.canonical.mirror_evidence import MirrorPresenceState

    out: dict[str, MirrorPresenceState] = {}
    for row in conn.execute(
        'SELECT record_id, missing_readable_epochs, last_missing_epoch_id, '
        'last_missing_at, transient_unavailable FROM mirror_reconcile_state'
    ).fetchall():
        out[str(row['record_id'])] = MirrorPresenceState(
            disposition='persisted',
            missing_readable_epochs=int(row['missing_readable_epochs']),
            last_missing_epoch_id=(
                None
                if row['last_missing_epoch_id'] is None
                else str(row['last_missing_epoch_id'])
            ),
            last_missing_at=(
                None
                if row['last_missing_at'] is None
                else parse_time(str(row['last_missing_at']))
            ),
            transient_unavailable=bool(row['transient_unavailable']),
        )
    return out


def reconcile(conn, *, withdrawn, states):
    """Write absence evidence and remove the mirrors their source withdrew, together.

    A withdrawn mirror goes the way a deleted file's passages do: nothing of
    it stays, and the same words returning to the source are imported anew. A
    citation another memory made to it stays with that memory and reads as
    unresolved, as one to a deleted passage reads as gone. A structural link
    to it is removed, since such a link may only name a record the store
    holds.
    """
    if withdrawn:
        _erasure.scrub_references(conn, set(withdrawn), keep_citations=True)
        _delete(conn, sorted(withdrawn))
    for record_id, state in states.items():
        if state is None:
            conn.execute(
                'DELETE FROM mirror_reconcile_state WHERE record_id = ?',
                (record_id,),
            )
            continue
        conn.execute(
            'INSERT INTO mirror_reconcile_state ('
            'record_id, missing_readable_epochs, last_missing_epoch_id, '
            'last_missing_at, transient_unavailable'
            ') VALUES (?, ?, ?, ?, ?) '
            'ON CONFLICT(record_id) DO UPDATE SET '
            'missing_readable_epochs=excluded.missing_readable_epochs, '
            'last_missing_epoch_id=excluded.last_missing_epoch_id, '
            'last_missing_at=excluded.last_missing_at, '
            'transient_unavailable=excluded.transient_unavailable',
            (
                record_id,
                int(state.missing_readable_epochs),
                state.last_missing_epoch_id,
                (
                    format_time(state.last_missing_at)
                    if state.last_missing_at is not None
                    else None
                ),
                int(bool(state.transient_unavailable)),
            ),
        )


def remove(conn, record_ids):
    'Remove revoked mirrors and scrub owned evidence that referred to them.'
    ordered = sorted(record_ids)
    _erasure.scrub_references(conn, record_ids)
    _delete(conn, ordered)
    for offset in range(0, len(ordered), 400):
        batch = ordered[offset:offset + 400]
        conn.execute(
            f'DELETE FROM durable_reference_index WHERE target_id IN ({",".join("?" for _ in batch)})',
            batch,
        )
    return len(ordered)


def clear_absence(conn, record_ids):
    'Forget the absence evidence of mirrors a read just found in their file.'
    ordered = sorted(record_ids)
    for offset in range(0, len(ordered), 400):
        batch = ordered[offset:offset + 400]
        conn.execute(f'DELETE FROM mirror_reconcile_state WHERE record_id IN ({",".join("?" * len(batch))})', batch)


def has_absence(conn, record_ids) -> bool:
    'Whether any of these mirrors carries absence evidence.'
    ordered = sorted(record_ids)
    return any(
        conn.execute(f'SELECT 1 FROM mirror_reconcile_state WHERE record_id IN ({",".join("?" * len(batch))}) LIMIT 1',
                     batch).fetchone() is not None
        for batch in (ordered[offset:offset + 400] for offset in range(0, len(ordered), 400)))


def _delete(conn, ordered):
    'Delete mirrors with everything stored for them, and withdraw them from search.'
    _rows.advance_links_revision(conn, ordered)
    # A removed mirror takes its delivered-query links and any occurrence
    # made unreachable by those exact removals. The response-write ledger
    # deliberately survives.
    _returns.remove_links(conn, memory_ids=ordered)
    for offset in range(0, len(ordered), 400):
        batch = ordered[offset:offset + 400]
        placeholders = ','.join('?' for _ in batch)
        conn.execute(
            "DELETE FROM durable_reference_index WHERE owner_kind = 'event' "
            'AND owner_id IN (SELECT event_id FROM events '
            f'WHERE record_id IN ({placeholders}))',
            batch,
        )
        conn.execute(
            "DELETE FROM durable_reference_index WHERE owner_kind = 'record' "
            f'AND owner_id IN ({placeholders})',
            batch,
        )
        for table in ('events', 'mirror_reconcile_state', 'record_holds', 'stamp_ledger'):
            conn.execute(
                f'DELETE FROM "{table}" WHERE record_id IN ({placeholders})',
                batch,
            )
        conn.execute(
            f'DELETE FROM records WHERE id IN ({placeholders})',
            batch,
        )
    _imported_files.forget_records(conn, ordered)
    _rows.advance_record_revision(conn, withdrawn=True)
    for record_id in ordered:
        _rows.enqueue_projection(conn, record_id, 'delete')

