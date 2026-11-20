"""Coherent export reads and insert-only publication of accepted memory history."""
from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass, field
from itertools import batched
from typing import Any

from daecore.memory.canonical import (
    _rows,
)
from daecore.memory.canonical.correction_rows import bind_closing_operations
from daecore.memory.canonical.correction_transfer import admit_correction, correction_members
from daecore.memory.canonical.erasure_ledger import ERASURE_GENERATION_FLOOR_META_KEY
from daecore.memory.canonical.errors import (
    MemoryStoreIntegrityError,
)
from daecore.memory.canonical.query_projection import (
    padded_time_sql,
    refresh_retirement_activity,
)
from daecore.memory.canonical.reference_cleanup import (
    indexed_reference_rows,
)
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)


def import_matches(conn, identities):
    from daecore.memory.canonical.record_holds import decode_record
    from daecore.memory.records.succession import SuccessionNode

    matches = {}
    for batch in batched(identities, 512):
        rows = conn.execute(
            'SELECT i.value, r.id, r.incarnation_id, r.document, h.record_id FROM json_each(?) i '
            'LEFT JOIN records r ON r.id=i.value LEFT JOIN record_holds h ON h.record_id=i.value',
            (json.dumps(batch),),
        )
        for identity, found, instance, document, held in rows:
            if held is not None:
                raise MemoryStoreIntegrityError(f'this device holds {identity} for review')
            if found is not None:
                record, failure = decode_record(identity, document)
                if failure or record.incarnation_id != instance:
                    raise MemoryStoreIntegrityError(f'this device cannot read the saved instance of {identity}')
                matches[identity] = SuccessionNode.from_record(record)
    return matches


@dataclass
class ImportWrite:
    previous: dict
    obligations: list = field(default_factory=list)
    citation_holders: tuple = ()
    counts: dict | None = None
    audit_hash: Any = field(default_factory=hashlib.sha256)

    def proof(self):
        return {**self.previous, 'audits': self.audit_hash.hexdigest()}


def hash_audit(digest, event):
    digest.update(json.dumps(event.to_dict(), sort_keys=True, separators=(',', ':')).encode() + b'\n')


def verify_kept(conn, proof):
    if record_revisions_digest(conn, proof['records']) != proof['kept']:
        raise MemoryStoreIntegrityError('the existing memory identities or their edit revisions changed')
    digest = hashlib.sha256()
    kept = []
    for row in conn.execute('SELECT payload FROM events WHERE rowid>? ORDER BY rowid', (proof['added_through'],)):
        event = MemoryEvent.from_dict(json.loads(row[0]))
        if not event.is_duplicate_arrival:
            raise MemoryStoreIntegrityError('unexpected history appended to a kept memory')
        hash_audit(digest, event)
        kept.append(event.record_id)
    if digest.hexdigest() != proof['audits']:
        raise MemoryStoreIntegrityError('the duplicate arrival history differs from the approved audits')
    if kept_history_digest(conn, kept, proof['events']) != proof['kept_audited']:
        raise MemoryStoreIntegrityError('the earlier history of an audited memory changed')
    if conn.execute('SELECT 1 FROM projection_outbox o JOIN records r ON r.id=o.record_id WHERE r.rowid>? LIMIT 1',
                    (proof['records'],)).fetchone():
        raise MemoryStoreIntegrityError('projection of an added memory was not acknowledged')


def record_revisions_digest(conn, through):
    digest = hashlib.sha256()
    for row in conn.execute('SELECT r.id,r.incarnation_id,r.state_revision,h.record_id FROM records r '
                            'LEFT JOIN record_holds h ON r.id=h.record_id WHERE r.rowid<=? ORDER BY r.id',
                            (through,)):
        digest.update(json.dumps(tuple(row), separators=(',', ':')).encode() + b'\n')
    return digest.hexdigest()


def start_import(conn):
    tables = ('records', 'events', 'correction_operations')
    previous = {table: conn.execute(f'SELECT coalesce(max(rowid),0) FROM {table}').fetchone()[0] for table in tables}
    previous['kept'] = record_revisions_digest(conn, previous['records'])
    previous['added_through'] = previous['events']
    previous['kept_audited'] = hashlib.sha256().hexdigest()
    return ImportWrite(previous)


def members(conn, *, retained_event=None, previous=None):
    'Yield validated transfer members from the enclosing read snapshot.'
    held_count = (conn.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0] if previous is None else
                  conn.execute('SELECT COUNT(*) FROM record_holds h JOIN records r ON r.id=h.record_id '
                               'WHERE r.rowid>?', (previous['records'],)).fetchone()[0])
    if held_count:
        raise MemoryStoreIntegrityError(
            f'complete memory read refused: {held_count} held record(s); '
            'run `daecore doctor -v`'
        )
    floors = previous or dict.fromkeys(('records', 'events', 'correction_operations'), 0)
    end = floors.get('added_through', 2**63 - 1)
    bounds = {table: (floors[table], end if table == 'events' else 2**63 - 1)
              for table in ('records', 'events', 'correction_operations')}
    counts = {table: conn.execute(f'SELECT count(*) FROM {table} WHERE rowid>? AND rowid<=?', limits).fetchone()[0]
              for table, limits in bounds.items()}
    yield ('meta', {
        'record_count': counts['records'],
        'event_count': counts['events'],
        'correction_count': counts['correction_operations'],
    })
    for row in conn.execute(
        'SELECT id, document AS payload FROM records WHERE rowid>? ORDER BY '
        f'{padded_time_sql("created_at")}, id', (floors['records'],)
    ):
        payload = _decode_transfer_member('record', row['id'], row['payload'], dict)
        if payload.get('id') != row['id']:
            raise MemoryStoreIntegrityError(
                f'record {row["id"]!r} payload names another identity'
            )
        yield ('record', _decode_transfer_member('record', row['id'], payload, MemoryRecord.from_dict))
    retained = []
    for row in conn.execute(
        'SELECT rowid, event_id, record_id, event_type, payload '
        'FROM events WHERE rowid>? AND rowid<=? ORDER BY rowid ASC', bounds['events']
    ):
        event = _decode_transfer_member(
            'event', row['rowid'], row['payload'], MemoryEvent.from_dict,
        )
        if (
            event.event_id != row['event_id']
            or event.record_id != row['record_id']
            or event.event_type.value != row['event_type']
        ):
            raise MemoryStoreIntegrityError(
                f'event {row["event_id"]!r} payload disagrees with its indexed identity'
            )
        if counts['correction_operations'] and (retained_event is None or retained_event(event)):
            retained.append((row['rowid'], event.event_id))
        yield ('event', event)
    if counts['correction_operations']:
        for member in correction_members(conn, retained, after=floors['correction_operations']):
            yield ('correction', member)


def kept_history_digest(conn, identities, through):
    """Read only the records receiving an audit and their already-established events."""
    digest = hashlib.sha256()
    for batch in batched(sorted(set(identities)), 256):
        ids = json.dumps(batch)
        for row in conn.execute('SELECT id,document FROM records WHERE id IN (SELECT value FROM json_each(?)) '
                                'ORDER BY id', (ids,)):
            digest.update(json.dumps(tuple(row), separators=(',', ':')).encode() + b'\n')
        for row in conn.execute('SELECT record_id,event_id,payload FROM events WHERE rowid<=? '
                                'AND record_id IN (SELECT value FROM json_each(?)) ORDER BY record_id,rowid',
                                (through, ids)):
            digest.update(json.dumps(tuple(row), separators=(',', ':')).encode() + b'\n')
    return digest.hexdigest()


def new_audits(conn, binding, duplicates):
    from daecore.memory.records.contracts import DUPLICATE_ARRIVAL_OUTCOME, MemoryEventType

    scheduled = set()
    for batch in batched(duplicates, 512):
        if binding is None:
            raise ValueError('auditing duplicate arrivals requires an export identity and manifest digest')
        identities = [event.record_id for _, event in batch]
        kept = import_matches(conn, identities)
        # A third device can carry the earlier audit without this installation's manifest binding.
        audited = {row[0] for row in conn.execute(
            "SELECT DISTINCT record_id FROM events WHERE record_id IN (SELECT value FROM json_each(?)) "
            "AND event_type=? AND json_extract(payload,'$.metadata.import_id')=? "
            "AND json_extract(payload,'$.metadata.outcome')=?",
            (json.dumps(identities), MemoryEventType.REINFORCED.value, binding[0], DUPLICATE_ARRIVAL_OUTCOME),
        )}
        for instance, event in batch:
            node = kept.get(event.record_id)
            if (node is None or node.incarnation_id != instance
                    or not event.is_duplicate_arrival or event.metadata['import_id'] != binding[0]):
                raise MemoryStoreIntegrityError('a kept memory changed after the export file was checked')
            if event.record_id not in audited and event.record_id not in scheduled:
                scheduled.add(event.record_id)
                yield event


def manifest_key(export_id):
    return 'import_manifest:' + export_id


def already_applied(conn, export_id, digest):
    previous = conn.execute('SELECT value FROM daecore_meta WHERE key=?', (manifest_key(export_id),)).fetchone()
    if previous is None:
        return False
    if previous[0] != digest:
        raise MemoryStoreIntegrityError('this export identity already belongs to a different manifest')
    return True


def publish(conn, members, *, erasure_generation, binding=None, duplicates=(), write=None, project_change=None):
    """Insert accepted history, audit kept instances and bind the file in the caller's transaction."""
    from daecore.memory.canonical.correction_rows import next_history_position
    from daecore.memory.records.validation import validate_record

    counts = {'records': 0, 'events': 0, 'corrections': 0}
    if binding is not None:
        export_id, digest = binding
        if already_applied(conn, export_id, digest):
            return None
        conn.execute('INSERT INTO daecore_meta(key,value) VALUES (?,?)', (manifest_key(export_id), digest))
    if project_change is not None:
        from daecore.memory.canonical.project_links import apply_import

        project_plan, accepted = project_change
        write.citation_holders = apply_import(conn, project_plan, accepted, enqueue=False)
    audits = list(new_audits(conn, binding, duplicates))
    if write is not None:
        write.previous['kept_audited'] = kept_history_digest(conn, [e.record_id for e in audits],
                                                              write.previous['events'])
        for event in audits:
            hash_audit(write.audit_hash, event)
    prefix = next_history_position(conn)
    inserted = set()
    participants = set()
    for kind, item in members:
        if kind == 'record':
            validate_record(item)
            payload = item.to_dict()
            # Give the added instance a fresh edit token even if it once lived here.
            # Rotating the store epoch would also invalidate every unrelated reviewed edit.
            _rows.write_record(conn, item, payload, state_revision=1 + secrets.randbits(62), insert_only=True)
            inserted.add(item.id)
            _rows.replace_reference_index(
                conn,
                owner_kind='record',
                owner_id=item.id,
                references=indexed_reference_rows(payload),
            )
            op = 'upsert' if item.is_current else 'delete'
            seq = _rows.insert_projection(conn, item.id, op)
            if write is not None:
                write.obligations.append((seq, item.id, op))
            counts['records'] += 1
        elif kind == 'event':
            _rows.insert_event(conn, item)
            if item.record_id not in inserted:
                raise MemoryStoreIntegrityError('an arriving history entry belongs to a memory outside the addition')
            counts['events'] += 1
        elif kind == 'correction':
            key = admit_correction(conn, item, prefix=prefix)
            touched = {s['memory_id'] for s in item.data['participants'] if s['memory_id'] is not None}
            if not touched <= inserted:
                raise MemoryStoreIntegrityError('an arriving correction names a participant outside the addition')
            participants.update(touched)
            refresh_retirement_activity(conn, (key,))
            counts['corrections'] += 1
        else:
            raise ValueError(f'unknown transfer member kind {kind!r}')
    if inserted:
        if conn.execute('SELECT 1 FROM record_holds WHERE record_id IN (SELECT value FROM json_each(?)) LIMIT 1',
                        (json.dumps(sorted(inserted)),)).fetchone():
            raise MemoryStoreIntegrityError('a memory being added is held for review')
        if participants:
            bind_closing_operations(conn, participants)
        _rows.advance_links_revision(conn, inserted)
        _rows.advance_record_revision(conn)
    if write is not None:
        write.previous['added_through'] = conn.execute('SELECT coalesce(max(rowid),0) FROM events').fetchone()[0]
    for event in audits:
        _rows.insert_event(conn, event)
    conn.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = excluded.value '
        'WHERE CAST(excluded.value AS INTEGER) > '
        'CAST(daecore_meta.value AS INTEGER)',
        (ERASURE_GENERATION_FLOOR_META_KEY, str(max(0, int(erasure_generation)))),
    )
    return counts


def _decode_transfer_member(kind: str, identity: Any, payload: Any, factory: Any) -> Any:
    """Decode one stored row for transfer, naming a malformed row as integrity damage.

    ``payload`` is the stored JSON text or an already-decoded object;
    ``factory`` is ``dict`` for the JSON step alone or a ``from_dict`` for the
    typed step. Transfer opens the source read-only, so a row that cannot be
    decoded is reported for repair rather than quarantined in place.
    """
    try:
        decoded = json.loads(payload) if isinstance(payload, str) else payload
        if not isinstance(decoded, dict):
            raise TypeError('payload is not an object')
        return decoded if factory is dict else factory(decoded)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise MemoryStoreIntegrityError(
            f'{kind} {identity!r} payload is malformed; '
            'run `daecore doctor -v`'
        ) from exc

