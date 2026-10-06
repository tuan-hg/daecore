"""Projection and classification outcome handling."""
from __future__ import annotations

from typing import Any

from daecore.memory.canonical import (
    _rows,
)
from daecore.memory.canonical.errors import (
    MAX_PROJECTION_ATTEMPTS,
)
from daecore.memory.records.schema import (
    ProjectionObligation,
)


def classify(conn, seq, record, events, *, stamp_entry=None):
    'Apply one worker outcome to its exact obligation sequence.'
    cursor = conn.execute(
        "DELETE FROM projection_outbox WHERE seq = ? AND op = 'classify'", (seq,),
    )
    if cursor.rowcount != 1:
        return False
    if record is not None:
        if events or stamp_entry is not None:
            _rows.upsert_record(conn, record, force_projection=True)
        else:
            # An unstamped or already stamped completion changes only
            # the queued stage. Keep record revision/readers stable.
            _rows.enqueue_projection(conn, record.id, 'upsert')
            _rows.invalidate_classifier_anchor_for_incomplete_records(conn, (record,))
        _rows.insert_events(conn, events)
        if stamp_entry is not None:
            _rows.append_stamp(conn, stamp_entry)
    return True


def record_failure(conn, seq, error, *, spend_attempt=True):
    'Apply one worker outcome to its exact obligation sequence.'
    message = str(error)[:2000]
    if spend_attempt:
        conn.execute(
            'UPDATE projection_outbox SET attempts = attempts + 1, '
            'last_error = ? WHERE seq = ?',
            (message, seq),
        )
        # A classification stage that spent its whole budget retires
        # into the plain publication it stood in for, so the record
        # reaches the index unstamped instead of never.
        retired = conn.execute(
            'SELECT record_id FROM projection_outbox '
            "WHERE seq = ? AND op = 'classify' AND attempts >= ?",
            (seq, MAX_PROJECTION_ATTEMPTS),
        ).fetchone()
        if retired is not None:
            # Publication is new work: give it a fresh acknowledgment
            # token so a late classifier cannot clear or penalize it.
            _rows.enqueue_projection(conn, retired['record_id'], 'upsert', replace_classify=True)
            conn.execute('UPDATE projection_outbox SET last_error=? WHERE record_id=?',
                         (message, retired['record_id']))
            # The anchor was left standing while the stage was queued,
            # because the stage's completion was going to decide it. No
            # completion is coming, so the record publishes permanently
            # unstamped and reconciliation must be able to see it.
            conn.execute(
                "DELETE FROM daecore_meta WHERE key = 'classifier_version'"
            )
    else:
        # Environmental failures must stay visible without consuming the
        # record's retry budget. Avoid rewriting the row every time the
        # throttled worker sees the same unchanged index error.
        conn.execute(
            'UPDATE projection_outbox SET last_error = ? '
            'WHERE seq = ? AND (last_error IS NULL OR last_error != ?)',
            (message, seq, message),
        )


def pending(conn, *, limit=None, max_attempts=None, newest_first=False, include_held_classification=True):
    'Read bounded projection obligations in their requested order.'
    sql = (
        'SELECT seq, record_id, op, enqueued_at, attempts, last_error, '
        'incarnation_id, content_revision '
        'FROM projection_outbox'
    )
    params: list[Any] = []
    clauses: list[str] = []
    if max_attempts is not None:
        # The drainer's retry budget: rows at or past the cap stop being
        # re-attempted but stay visible to uncapped diagnostic readers.
        clauses.append('attempts < ?')
        params.append(int(max_attempts))
    if not include_held_classification:
        # Keep blocked stages durable and visible to diagnostics, while
        # allowing the worker's bounded batch to reach later healthy rows.
        clauses.append(
            "(op != 'classify' OR NOT EXISTS (SELECT 1 FROM record_holds h "
            'WHERE h.record_id = projection_outbox.record_id))'
        )
    if clauses:
        sql += ' WHERE ' + ' AND '.join(clauses)
    # `newest_first` exists so a bounded reader can take the NEWEST rows.
    # The natural order is oldest-first, so a plain LIMIT would return the
    # stalest obligations — the opposite of what a read-your-write
    # reservation wants — which is why the recall path previously had to
    # read the entire outbox to avoid starving the newest write.
    sql += ' ORDER BY seq DESC' if newest_first else ' ORDER BY seq ASC'
    if limit is not None:
        sql += ' LIMIT ?'
        params.append(max(0, int(limit)))
    rows = conn.execute(sql, tuple(params)).fetchall()
    return [
        ProjectionObligation(
            seq=int(row['seq']),
            record_id=str(row['record_id']),
            op=str(row['op']),
            enqueued_at=str(row['enqueued_at']),
            attempts=int(row['attempts']),
            last_error=row['last_error'],
            incarnation_id=row['incarnation_id'],
            content_revision=row['content_revision'],
        )
        for row in rows
    ]

