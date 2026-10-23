"""Classifier labels stored beside canonical memory, keyed by the text they describe.

A label is derived data: the classifier's result for one exact input under one
contract (model, preprocessing and thresholds). Records and passages carry only
their input fingerprint, so labels never travel with them. A row is written once
and never replaced; a missing row is what makes an input owed, and a retry row
only delays the next attempt.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from typing import Any, NamedTuple

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.time_utils import format_seconds, format_time

LABEL_REVISION_KEY = 'label_revision'

# An input that keeps failing waits longer each time, up to a day; the work stays owed.
# Retry times are whole seconds, so their text sorts as their time does.
_FIRST_RETRY = timedelta(minutes=5)
_LONGEST_RETRY = timedelta(days=1)
# SQLite binds at most this many parameters per statement on older builds.
_DIGEST_CHUNK = 500


class StoredLabel(NamedTuple):
    """One input's labels as the classifier produced them under a contract."""

    content_types: tuple[str, ...]
    posteriors: dict[str, float]
    classifier_version: str
    tau_version: str


def _chunks(digests: Iterable[bytes]) -> Iterable[list[bytes]]:
    batch: list[bytes] = []
    for digest in dict.fromkeys(bytes(value) for value in digests):
        batch.append(digest)
        if len(batch) == _DIGEST_CHUNK:
            yield batch
            batch = []
    if batch:
        yield batch


def _decode(row: Any) -> StoredLabel:
    try:
        content_types = json.loads(row['content_types'])
        posteriors = json.loads(row['posteriors'])
    except (TypeError, ValueError) as exc:
        raise MemoryStoreIntegrityError('a stored classifier label is malformed') from exc
    if (not isinstance(content_types, list) or not content_types
            or not all(isinstance(value, str) for value in content_types)
            or not isinstance(posteriors, dict)
            or not all(isinstance(key, str) and isinstance(value, int | float) and not isinstance(value, bool)
                       for key, value in posteriors.items())):
        raise MemoryStoreIntegrityError('a stored classifier label is malformed')
    return StoredLabel(tuple(content_types), {key: float(value) for key, value in posteriors.items()},
                       str(row['classifier_version']), str(row['tau_version']))


def read(conn: Any, digests: Iterable[bytes], *, contract: str) -> dict[bytes, StoredLabel]:
    """The labels stored for these inputs under ``contract``; an input without one is absent."""
    found: dict[bytes, StoredLabel] = {}
    for batch in _chunks(digests):
        rows = conn.execute(
            'SELECT input_digest, content_types, posteriors, classifier_version, tau_version '
            f'FROM facet_labels WHERE contract = ? AND input_digest IN ({",".join("?" * len(batch))})',
            (contract, *batch),
        ).fetchall()
        for row in rows:
            found[bytes(row['input_digest'])] = _decode(row)
    return found


_OWED_RECORDS = (
    'FROM records r '
    'LEFT JOIN facet_labels l ON l.input_digest = r.classifier_input_digest AND l.contract = :contract '
    'LEFT JOIN facet_label_attempts a '
    'ON a.input_digest = r.classifier_input_digest AND a.contract = :contract '
    # Current records and correction winners still being minted; retired text is not labeled.
    'WHERE r.invalid_at IS NULL AND r.superseded_by IS NULL AND l.input_digest IS NULL '
    # A held record waits for repair, so it cannot starve later inputs.
    'AND NOT EXISTS (SELECT 1 FROM record_holds h WHERE h.record_id = r.id) '
)


def owed_records(conn: Any, *, contract: str, now: datetime, limit: int) -> list[tuple[str, bytes]]:
    """Up to ``limit`` records whose input has no label under ``contract`` and is not backing off."""
    rows = conn.execute(
        'SELECT r.id, r.classifier_input_digest ' + _OWED_RECORDS
        + 'AND (a.input_digest IS NULL OR a.next_attempt_at <= :now) '
        'ORDER BY r.rowid LIMIT :limit',
        {'contract': contract, 'now': format_seconds(now), 'limit': max(0, int(limit))},
    ).fetchall()
    return [(str(row['id']), bytes(row['classifier_input_digest'])) for row in rows]


def owed_record_inputs(conn: Any, *, contract: str) -> dict[bytes, int]:
    """Each input still lacking a label under ``contract`` with how many records hold it."""
    rows = conn.execute(
        'SELECT r.classifier_input_digest, COUNT(*) ' + _OWED_RECORDS + 'GROUP BY r.classifier_input_digest',
        {'contract': contract},
    ).fetchall()
    return {bytes(row[0]): int(row[1]) for row in rows}


def retries(conn: Any, *, contract: str) -> dict[bytes, datetime]:
    """When each input that failed under ``contract`` may be attempted again."""
    from daecore.memory.records.schema import parse_time

    rows = conn.execute(
        'SELECT input_digest, next_attempt_at FROM facet_label_attempts WHERE contract = ?', (contract,),
    ).fetchall()
    return {bytes(row['input_digest']): parse_time(row['next_attempt_at']) for row in rows}


def insert(conn: Any, labels: Mapping[bytes, StoredLabel], *, contract: str, now: datetime) -> int:
    """Store results that are not stored yet; an existing row is never replaced. Returns how many were new."""
    inserted = 0
    labeled_at = format_time(now)
    for digest, label in labels.items():
        cursor = conn.execute(
            'INSERT OR IGNORE INTO facet_labels '
            '(input_digest, contract, content_types, posteriors, classifier_version, tau_version, labeled_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (bytes(digest), contract, json.dumps(list(label.content_types)),
             json.dumps(dict(label.posteriors), sort_keys=True), label.classifier_version,
             label.tau_version, labeled_at),
        )
        inserted += cursor.rowcount
        conn.execute('DELETE FROM facet_label_attempts WHERE input_digest = ? AND contract = ?',
                     (bytes(digest), contract))
    if inserted:
        advance_revision(conn)
    return inserted


def record_failures(conn: Any, failures: Mapping[bytes, str], *, contract: str, now: datetime) -> None:
    """Delay the next attempt for each failed input, longer after every failure."""
    for digest, error in failures.items():
        row = conn.execute(
            'SELECT attempts FROM facet_label_attempts WHERE input_digest = ? AND contract = ?',
            (bytes(digest), contract),
        ).fetchone()
        attempts = (int(row['attempts']) if row is not None else 0) + 1
        delay = min(_LONGEST_RETRY, _FIRST_RETRY * (2 ** min(attempts - 1, 20)))
        conn.execute(
            'INSERT INTO facet_label_attempts '
            '(input_digest, contract, attempts, next_attempt_at, last_error) VALUES (?, ?, ?, ?, ?) '
            'ON CONFLICT(input_digest, contract) DO UPDATE SET attempts = excluded.attempts, '
            'next_attempt_at = excluded.next_attempt_at, last_error = excluded.last_error',
            (bytes(digest), contract, attempts, format_seconds(now + delay), str(error)[:2000]),
        )


def delete_inputs(conn: Any, digests: Iterable[bytes]) -> int:
    """Remove every contract's label and retry rows for these inputs."""
    removed = 0
    for batch in _chunks(digests):
        marks = ','.join('?' * len(batch))
        removed += conn.execute(f'DELETE FROM facet_labels WHERE input_digest IN ({marks})', batch).rowcount
        conn.execute(f'DELETE FROM facet_label_attempts WHERE input_digest IN ({marks})', batch)
    if removed:
        advance_revision(conn)
    return removed


def purge(conn: Any) -> int:
    """Remove every label and retry row."""
    removed = conn.execute('DELETE FROM facet_labels').rowcount
    conn.execute('DELETE FROM facet_label_attempts')
    advance_revision(conn)
    return removed


def advance_revision(conn: Any) -> None:
    conn.execute(
        'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = CAST(runtime_state.value AS INTEGER) + 1',
        (LABEL_REVISION_KEY, '1'),
    )


def revision(conn: Any, *, database: str = 'main') -> int:
    row = conn.execute(
        f'SELECT value FROM {database}.runtime_state WHERE key = ?', (LABEL_REVISION_KEY,),
    ).fetchone()
    value = str(row[0]) if row is not None else '0'
    if not value.isascii() or not value.isdecimal():
        raise MemoryStoreIntegrityError('the canonical label revision is invalid')
    return int(value)
