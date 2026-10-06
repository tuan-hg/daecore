"""Durable mirror reconciliation and consent revocation."""
from __future__ import annotations

import json

from daecore.evidence_identity import EvidenceKind
from daecore.memory.canonical import (
    _erasure,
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


def record_ids(conn, consent_key=None):
    'Inventory exact imported identities, including held rows, by consent unit.'
    records: dict[str, list[str]] = {}
    for row in conn.execute(
        'SELECT id, payload FROM records ORDER BY id'
    ).fetchall():
        record_id = str(row['id'])
        try:
            payload = json.loads(row['payload'])
        except (TypeError, ValueError):
            if record_id.startswith(EvidenceKind.IMPORTED.prefix):
                raise MemoryStoreIntegrityError(
                    'native mirror inventory cannot classify held imported '
                    f'record {record_id}; run `daecore doctor --verbose`'
                ) from None
            continue
        if not isinstance(payload, dict) or payload.get('origin') != 'imported':
            continue
        metadata = payload.get('metadata')
        family = (
            metadata.get('_daecore_source_consent_key')
            if isinstance(metadata, dict)
            else None
        )
        if not isinstance(family, str) or not family:
            raise MemoryStoreIntegrityError(
                'native mirror inventory cannot classify imported record '
                f'{record_id}; run `daecore doctor --verbose`'
            )
        if consent_key is None or family == consent_key:
            records.setdefault(family, []).append(record_id)
    return {
        family: tuple(record_ids)
        for family, record_ids in records.items()
    }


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


def reconcile(conn, *, records, events, states):
    'Write mirror state, lifecycle events and projection obligations together.'
    for record in records:
        _rows.upsert_record(conn, record, force_projection=True)
    if events:
        _rows.insert_events(conn, events)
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
    _rows.advance_links_revision(conn, ordered)
    placeholders = ','.join('?' for _ in ordered)
    conn.execute(
        "DELETE FROM durable_reference_index WHERE owner_kind = 'event' "
        'AND owner_id IN (SELECT event_id FROM events '
        f'WHERE record_id IN ({placeholders}))',
        ordered,
    )
    conn.execute(
        "DELETE FROM durable_reference_index WHERE owner_kind = 'record' "
        f'AND owner_id IN ({placeholders})',
        ordered,
    )
    for table in (
        'events',
        'mirror_reconcile_state',
        'record_holds',
        'stamp_ledger',
    ):
        conn.execute(
            f'DELETE FROM "{table}" WHERE record_id IN ({placeholders})',
            ordered,
        )
    # Consent revocation removes delivered-query links and any
    # occurrence made unreachable by those exact removals.  The
    # response-write ledger deliberately survives.
    _returns.remove_links(conn, memory_ids=ordered)
    conn.execute(
        f'DELETE FROM records WHERE id IN ({placeholders})',
        ordered,
    )
    conn.execute(
        'DELETE FROM durable_reference_index '
        f'WHERE target_id IN ({placeholders})',
        ordered,
    )
    _rows.advance_record_revision(conn)
    for record_id in ordered:
        _rows.enqueue_projection(conn, record_id, 'delete')
    return len(ordered)

