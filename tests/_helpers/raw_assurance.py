"""Assurance history written straight to the store, with the hashes its format documents.

Older releases sealed the heartbeat journal in another shape, and some faults leave every hash right.
Neither can come from the product's own writer, and its writer should not be what proves its reader.
"""
import hashlib
import json


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def _chained(previous, envelope):
    return hashlib.sha256(f'{previous}|{_canonical(envelope)}'.encode()).hexdigest()


def append_raw_event(connection, event_type, payload, timestamp, *, event_id):
    """Append one event to the chain without projecting it."""
    head = dict(connection.execute("SELECT key, value FROM daecore_meta WHERE key LIKE 'assurance_ledger_head_%'").fetchall())
    previous = head['assurance_ledger_head_hash']
    envelope = {
        'sequence': int(head['assurance_ledger_head_sequence']) + 1, 'event_id': event_id, 'schema_version': 1,
        'event_type': event_type, 'timestamp': timestamp, 'correlation_id': event_id, 'scope_ref': 'global',
        'payload': payload,
    }
    digest = _chained(previous, envelope)
    row = {**envelope, 'payload': _canonical(payload), 'prev_hash': previous, 'event_hash': digest}
    connection.execute(f"INSERT INTO assurance_ledger ({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))
    for key, value in (('sequence', str(envelope['sequence'])), ('hash', digest)):
        connection.execute('UPDATE daecore_meta SET value=? WHERE key=?', (value, f'assurance_ledger_head_{key}'))
    connection.commit()


def append_old_seal(store, observations, *, started_at, ended_at):
    """Append a seal as releases before December 2026 wrote it, repeating each observation whole.

    Every observation counts as evaluated at the end of the window.
    """
    root = hashlib.sha256(ended_at.encode()).hexdigest()
    append_raw_event(
        store._connection(), 'observation.heartbeat',
        {
            'heartbeat_root': root, 'evaluation_count': len(observations),
            'window_started_at': started_at, 'window_ended_at': ended_at,
            'observations': [
                {'scope_ref': 'global', 'evaluated_at': ended_at, 'observation': {**item, 'observed_at': ended_at}}
                for item in observations
            ],
        },
        ended_at, event_id=f'AH-{root[:40]}',
    )
    store.assurance_ledger().rebuild_projections()


def rebase_journal(connection, bases):
    """Place each open journal row behind another ledger event, with every hash made right again."""
    rows = [dict(row) for row in connection.execute('SELECT * FROM assurance_heartbeat_journal ORDER BY sequence')]
    previous = rows[0]['prev_hash']
    for row, base in zip(rows, bases, strict=True):
        row['base_ledger_sequence'] = base
        digest = _chained(previous, {
            **{key: value for key, value in row.items() if key not in ('prev_hash', 'heartbeat_hash')},
            'payload': json.loads(row['payload']),
        })
        connection.execute('UPDATE assurance_heartbeat_journal SET base_ledger_sequence=?, prev_hash=?, heartbeat_hash=? '
                           'WHERE sequence=?', (base, previous, digest, row['sequence']))
        previous = digest
    connection.execute("UPDATE daecore_meta SET value=? WHERE key='assurance_heartbeat_head_hash'", (previous,))
    connection.commit()


def rechain(connection, *, first=1, previous='0' * 64):
    """Hash the events again from ``first`` on, as if they followed ``previous``, and the head that names the last."""
    rows = [dict(row) for row in connection.execute(
        'SELECT * FROM assurance_ledger WHERE sequence>=? ORDER BY sequence', (first,))]
    for row in rows:
        envelope = {key: value for key, value in row.items() if key not in ('prev_hash', 'event_hash')}
        digest = _chained(previous, {**envelope, 'payload': json.loads(row['payload'])})
        connection.execute('UPDATE assurance_ledger SET prev_hash=?, event_hash=? WHERE sequence=?',
                           (previous, digest, row['sequence']))
        previous = digest
    connection.execute("UPDATE daecore_meta SET value=? WHERE key='assurance_ledger_head_hash'", (previous,))
    connection.commit()
