"""One-shot idempotent migration: retire explicit-rule firing residue.

Salience now fires by inference alone — the explicit-rule machinery (per-rule
trigger conditions + the ``procedural_rule_stats`` lifetime-fire table) is gone
from the schema. A store initialized before that change can still carry:

  1. ``procedural_rule_stats`` rows (encrypted SqlcipherBackend only — the
     plaintext JsonlBackend never had the table), and
  2. a ``trigger_condition`` key baked into a record's stored payload.

This migration drops the table and strips the stale key. Both are idempotent: a
re-run on a clean store finds nothing and no-ops. ``trigger_condition`` is
already ignored by ``MemoryRecord.from_dict`` (the field was removed), so a
record reads back without it — re-writing the record under the store lock is
what removes the key from the on-disk payload. The drop runs through the
backend, so it works on both the plaintext and encrypted stores.
"""
from __future__ import annotations

import json

from daecore.memory.schema import MemoryEventType
from daecore.time_utils import utc_now


def _stale_trigger_ids(backend) -> set:
    """Return the ids of records whose ON-DISK payload still carries the stale
    ``trigger_condition`` key.

    ``MemoryRecord.from_dict`` already discards the field, so a rehydrated
    record never reveals the residue -- the only place it survives is the raw
    persisted payload. Read that raw form directly per backend:

      - JsonlBackend: one JSON object per line in ``records_path``.
      - SqlcipherBackend: the ``payload`` column holds the full ``to_dict``
        JSON for every record.

    Records with the key are the true strip candidates, so a clean store (or a
    re-run after the key was already stripped) yields an empty set and the
    apply path no-ops -- preserving the idempotency contract a retried
    migration relies on."""
    stale: set = set()
    conn_fn = getattr(backend, '_connection', None)
    if callable(conn_fn):
        conn = conn_fn()
        for row in conn.execute('SELECT id, payload FROM records').fetchall():
            payload = json.loads(row['payload'])
            if 'trigger_condition' in payload:
                stale.add(payload.get('id', row['id']))
        return stale

    records_path = getattr(backend, 'records_path', None)
    if records_path is not None and records_path.exists():
        for line in records_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            if 'trigger_condition' in payload:
                stale.add(payload.get('id'))
    return stale


def _drop_rule_stats_table(backend) -> bool:
    """Drop ``procedural_rule_stats`` if the backend exposes a SQL connection.

    The plaintext JsonlBackend has no table to drop (returns False). Returns
    True only when a table actually existed and was dropped, so the census can
    report whether anything happened."""
    conn_fn = getattr(backend, '_connection', None)
    if not callable(conn_fn):
        return False
    conn = conn_fn()
    present = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='procedural_rule_stats'"
    ).fetchone()
    if present is None:
        return False
    conn.execute('DROP TABLE procedural_rule_stats')
    conn.commit()
    return True


def drop_procedural_firing(store, *, apply: bool = False) -> dict:
    """Retire the explicit-rule firing residue.

    Returns ``{records_scanned, records_stripped, table_dropped, applied}``.
    ``apply=False`` (default) is a dry run: it counts records that still carry a
    ``trigger_condition`` payload key and whether the stats table exists, without
    mutating. ``apply=True`` strips the key (re-write under the store lock) and
    drops the table.

    Idempotent — a second run finds zero records to strip and no table to drop.
    """
    backend = store.backend

    with store._locked():
        records = backend._read_records()
        # Detect the stale key on the ACTUAL on-disk payload -- from_dict has
        # already discarded it from the rehydrated record, so selecting by
        # memory_kind would re-strip inert procedural records on every run and
        # accumulate RESTAMPED events. Only records whose persisted form still
        # carries trigger_condition are true candidates; a clean re-run finds
        # none and no-ops.
        stale_ids = _stale_trigger_ids(backend)
        candidates = [rec for rec in records.values() if rec.id in stale_ids]
        records_scanned = len(records)
        records_stripped = len(candidates)

        table_present = False
        conn_fn = getattr(backend, '_connection', None)
        if callable(conn_fn):
            conn = conn_fn()
            table_present = (
                conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name='procedural_rule_stats'"
                ).fetchone()
                is not None
            )

        if not apply:
            return {
                'records_scanned': records_scanned,
                'records_stripped': records_stripped,
                'table_dropped': False,
                'table_present': table_present,
                'applied': False,
            }

        # Re-write the candidate records: from_dict already discarded the stale
        # key, so write_records persists the clean payload. Stamp an audit event
        # so the strip is traceable.
        if candidates:
            backend._write_records(records)
            now = utc_now()
            for rec in candidates:
                store.append_event_type(
                    rec.id,
                    MemoryEventType.RESTAMPED,
                    created_at=now,
                    reason='drop_procedural_firing: stripped explicit-rule trigger residue',
                )
        table_dropped = _drop_rule_stats_table(backend)

    return {
        'records_scanned': records_scanned,
        'records_stripped': records_stripped,
        'table_dropped': table_dropped,
        'table_present': table_present,
        'applied': True,
    }


__all__ = ['drop_procedural_firing']
