"""Projection outcome handling."""
from __future__ import annotations

from typing import Any

from daecore.memory.records.schema import (
    ProjectionObligation,
)


def record_failure(conn, seq, error, *, spend_attempt=True):
    'Apply one worker outcome to its exact obligation sequence.'
    message = str(error)[:2000]
    if spend_attempt:
        conn.execute(
            'UPDATE projection_outbox SET attempts = attempts + 1, '
            'last_error = ? WHERE seq = ?',
            (message, seq),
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


def pending(conn, *, limit=None, max_attempts=None, newest_first=False):
    'Read bounded projection obligations in their requested order.'
    sql = (
        'SELECT seq, record_id, op, enqueued_at, attempts, last_error '
        'FROM projection_outbox'
    )
    params: list[Any] = []
    if max_attempts is not None:
        # The drainer's retry budget: rows at or past the cap stop being
        # re-attempted but stay visible to uncapped diagnostic readers.
        sql += ' WHERE attempts < ?'
        params.append(int(max_attempts))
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
        )
        for row in rows
    ]
