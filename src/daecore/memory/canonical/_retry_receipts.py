"""The receipt of each recognized memory change: its request, its outcome and the records it names, kept for one hour."""
from __future__ import annotations

import hashlib
import json
import time

from daecore.memory.canonical.retry_outcome_schema import RETRY_WINDOW_MS, canonical_json

_PRUNE_BATCH = 256


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def _record_revision(record) -> str:
    return hashlib.sha256(canonical_json(record.to_dict()).encode('utf-8')).hexdigest()


def may_show(record, incarnation_id) -> bool:
    """Whether ``record`` is still the instance that a receipt names, and its source is still allowed."""
    from daecore.memory.consent import imported_record_is_eligible

    return record is not None and record.incarnation_id == incarnation_id and imported_record_is_eligible(record)


class NamedRecords:
    """The records that one receipt names, as its change left them."""

    def __init__(self, database):
        self._database, self._rows = database, []
        # The last correction of each record, so a replay can tell a later one from old history, also for a reused winner.
        self._positions: dict[str, int] = {}
        self.available = True  # False hides the whole reply: a record that it names may no longer be shown.

    def add(self, record) -> None:
        self._rows.append((record.id, record.incarnation_id, _record_revision(record)))
        latest = self._database.latest_transition_for_record(record.id)
        self._positions[record.id] = latest.position if latest else 0

    def result(self, packet) -> str | None:
        """What the receipt keeps of this reply."""
        return canonical_json({**packet, '_correction_positions': self._positions}) if self.available else None

    def save(self, connection, digest) -> None:
        if self.available:
            connection.executemany(
                'INSERT INTO mutation_invocation_references(request_digest,record_id,incarnation_id,revision) '
                'VALUES (?,?,?,?)', [(digest, *row) for row in self._rows],
            )


def _delete(connection, selection: str, parameters=()) -> None:
    """Delete the selected receipts; the store does not cascade to references."""
    connection.execute(f'DELETE FROM mutation_invocation_references WHERE request_digest IN ({selection})', parameters)
    connection.execute(f'DELETE FROM mutation_invocations WHERE request_digest IN ({selection})', parameters)


def reserve(connection, digest, operation, now):
    """Open a receipt for this request, or return the one that an identical request finished within the hour.

    A failed attempt leaves its receipt open, so the hour still counts from the first attempt.
    """
    # A total order makes both statements prune the same bounded batch.
    _delete(connection, 'SELECT request_digest FROM mutation_invocations WHERE created_ms<=? '
                        'ORDER BY created_ms, request_digest LIMIT ?', (now - RETRY_WINDOW_MS, _PRUNE_BATCH))
    row = connection.execute('SELECT * FROM mutation_invocations WHERE request_digest=?', (digest,)).fetchone()
    if row is not None and now - int(row['created_ms']) >= RETRY_WINDOW_MS:
        _delete(connection, '?', (digest,))  # a new action
        row = None
    if row is None:
        connection.execute('INSERT INTO mutation_invocations(request_digest,operation,created_ms) VALUES (?,?,?)',
                           (digest, operation, now))
        return None
    return row if row['outcome'] is not None else None


def is_open(connection, digest, operation) -> bool:
    """Whether a receipt still waits for its outcome. One that expired or is gone never comes back."""
    row = connection.execute(
        'SELECT operation,created_ms,outcome FROM mutation_invocations WHERE request_digest=?', (digest,),
    ).fetchone()
    return (row is not None and row['operation'] == operation and row['outcome'] is None
            and now_ms() - int(row['created_ms']) < RETRY_WINDOW_MS)


def finish(connection, digest, outcome, result) -> bool:
    """Save the outcome of an open receipt, or report that its hour ended.

    Another request may have pruned it by then. Saving anyway would leave an outcome that no retry
    can replay, or references without their receipt.
    """
    return connection.execute(
        'UPDATE mutation_invocations SET outcome=?,result_json=? '
        'WHERE request_digest=? AND outcome IS NULL AND created_ms>?',
        (outcome, result, digest, now_ms() - RETRY_WINDOW_MS),
    ).rowcount == 1


def _saved_tokens(saved: dict) -> dict[str, str]:
    tokens = dict(saved.get('memory_revisions', {}))
    if saved.get('id') and saved.get('memory_revision'):
        tokens[saved['id']] = saved['memory_revision']
    return tokens


def _changed_since(database, connection, digest, tokens):
    """The named memories that differ from what the receipt recorded, or None when one may no longer be shown."""
    changed = []
    for named in connection.execute(
        'SELECT * FROM mutation_invocation_references WHERE request_digest=?', (digest,),
    ).fetchall():
        observation = database.observe_record(named['record_id'])
        if observation is None or not may_show(observation.record, named['incarnation_id']):
            return None
        record = observation.record
        same_token = tokens.get(record.id, observation.memory_revision) == observation.memory_revision
        if _record_revision(record) != named['revision'] or not same_token:
            changed.append(observation)
    return changed


def replay(database, connection, receipt, tool):
    """What an identical request gets instead of running again: its reply, how much of it still holds, and what changed."""
    from daecore.memory.correction_state import current_memory_state

    saved = json.loads(receipt['result_json']) if receipt['result_json'] is not None else None
    changed = _changed_since(database, connection, receipt['request_digest'], _saved_tokens(saved or {}))
    if saved is None or changed is None:
        return {'tool': tool, 'outcome': receipt['outcome'], 'ok': True, 'duration_ms': 0.0}, 'unavailable', []
    positions, current = saved.pop('_correction_positions', {}), []
    for observation in changed:
        identity = observation.record.id
        correction = (database.latest_transition_for_record(identity, after=positions[identity])
                      if identity in positions else None)
        current.append(current_memory_state(database, observation, include_correction=False, correction=correction))
    return saved, 'changed' if changed else 'unchanged', current
