"""Name history row access inside the canonical database's owned snapshots."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import fields

from daecore.memory.canonical._revisions import next_revision
from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.name_state import (
    NameHistory,
    NameReview,
    NameTarget,
    advance_round,
    assertion_basis,
)
from daecore.name_coverage import NameCoverage
from daecore.named_references import NamedReference

_HISTORY_COLUMNS = tuple(field.name for field in fields(NameHistory) if field.name != 'coverage')
_TARGET_COLUMNS = 'record_id,incarnation_id,assertion_id,asserted_at,content_digest,value,kinds,name_key'
_REVISION_KEY = 'name_history_revision'


def revision(conn) -> int:
    row = conn.execute('SELECT value FROM runtime_state WHERE key=?', (_REVISION_KEY,)).fetchone()
    if row is None:
        return 0
    value = row[0]
    if not isinstance(value, str) or not value.isascii() or not value.isdigit() or str(int(value)) != value:
        raise MemoryStoreIntegrityError('name history revision is malformed')
    return next_revision(int(value), changed=False)


def _advance_revision(conn) -> None:
    value = next_revision(revision(conn) or None, changed=True)
    conn.execute('INSERT INTO runtime_state(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                 (_REVISION_KEY, str(value)))


def remove_records(conn, record_ids) -> None:
    """Erase all assertions' observations and acknowledgments, including an absent record's."""
    ids = tuple(set(record_ids))
    changed = 0
    for offset in range(0, len(ids), 400):
        batch = ids[offset:offset + 400]
        marks = ','.join('?' for _ in batch)
        for table in ('name_observations', 'name_targets', 'name_reviews'):
            changed += conn.execute(f'DELETE FROM {table} WHERE record_id IN ({marks})', batch).rowcount
    if changed:
        _prune_coverage(conn)
        _advance_revision(conn)


def _prune_coverage(conn):
    conn.execute('DELETE FROM name_coverage WHERE coverage_hash NOT IN '
                 '(SELECT coverage_hash FROM name_observations WHERE coverage_hash IS NOT NULL)')


def replace_body(conn, record) -> None:
    """A new imported body or privacy rewrite cannot retain old textual names."""
    row = conn.execute('SELECT incarnation_id,content FROM records WHERE id=?', (record.id,)).fetchone()
    if row is not None and (row[0] != record.incarnation_id or row[1] != record.content):
        remove_records(conn, (record.id,))


def invalidate(conn) -> int:
    """A failed observation round supplies no current absence evidence."""
    cursor = conn.execute("UPDATE name_observations SET state='unknown',missing_since=NULL,missing_basis=NULL,moved_to=NULL "
                          "WHERE state<>'unknown' OR missing_since IS NOT NULL OR moved_to IS NOT NULL")
    if cursor.rowcount:
        _advance_revision(conn)
    return cursor.rowcount


def _target(row) -> NameTarget:
    target = NameTarget(*row[:5], NamedReference(row[5], frozenset(row[6].split(','))))
    if target.key != row[7]:
        raise MemoryStoreIntegrityError('a stored name target has a mismatched identity')
    return target


def read_targets(conn, *, cancelled=None):
    for row in conn.execute(f'SELECT {_TARGET_COLUMNS} FROM name_targets '
                            'ORDER BY record_id,assertion_id,name_key'):
        if cancelled is not None and cancelled():
            raise InterruptedError('name target capture cancelled')
        yield _target(row)


def assertion_targets(conn, record_ids) -> dict[tuple[str, str], list[NameTarget]]:
    """Stored names by record and assertion, so a read need not extract them again."""
    result = defaultdict(list)
    ids = tuple(dict.fromkeys(record_ids))
    for offset in range(0, len(ids), 400):
        batch = ids[offset:offset + 400]
        marks = ','.join('?' for _ in batch)
        for row in conn.execute(f'SELECT {_TARGET_COLUMNS} FROM name_targets WHERE record_id IN ({marks})', batch):
            target = _target(row)
            result[target.record_id, target.assertion_id].append(target)
    return dict(result)


def reviews(conn, record_ids) -> dict[tuple[str, str, str], NameReview]:
    """Current acknowledgments, keyed like ``histories`` by record, assertion and name."""
    result = {}
    ids = tuple(dict.fromkeys(record_ids))
    for offset in range(0, len(ids), 400):
        batch = ids[offset:offset + 400]
        marks = ','.join('?' for _ in batch)
        for row in conn.execute('SELECT record_id,assertion_id,name_key,last_seen,reason,reviewed_at,client,model '
                                f'FROM name_reviews WHERE record_id IN ({marks})', batch):
            result[(row[0], row[1], row[2])] = NameReview(*row[3:])
    return result


def record_reviews(conn, record_id: str, assertion_id: str, entries: dict[str, NameReview]) -> int:
    """Store acknowledgments for one assertion's names, replacing earlier ones."""
    for name_key, review in entries.items():
        conn.execute('INSERT INTO name_reviews VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(record_id,assertion_id,name_key) '
                     'DO UPDATE SET last_seen=excluded.last_seen,reason=excluded.reason,'
                     'reviewed_at=excluded.reviewed_at,client=excluded.client,model=excluded.model',
                     (record_id, assertion_id, name_key, review.last_seen, review.reason, review.reviewed_at,
                      review.client, review.model))
    if entries:
        _advance_revision(conn)
    return len(entries)


def withdraw_reviews(conn, record_id: str, assertion_id: str, name_keys) -> int:
    """Remove acknowledgments, so those disappearances flag the memory again."""
    changed = sum(conn.execute('DELETE FROM name_reviews WHERE record_id=? AND assertion_id=? AND name_key=?',
                               (record_id, assertion_id, key)).rowcount for key in dict.fromkeys(name_keys))
    if changed:
        _advance_revision(conn)
    return changed


def histories(conn, record_ids):
    """All retained assertion histories, grouped without rereading source files."""
    result = defaultdict(dict)
    ids = tuple(dict.fromkeys(record_ids))
    descriptions = {}
    for offset in range(0, len(ids), 400):
        batch = ids[offset:offset + 400]
        marks = ','.join('?' for _ in batch)
        for digest, text in conn.execute('SELECT coverage_hash,description FROM name_coverage WHERE coverage_hash IN '
                                         f'(SELECT coverage_hash FROM name_observations WHERE record_id IN ({marks}))', batch):
            if digest not in descriptions:
                try:
                    descriptions[digest] = NameCoverage.decode(text, digest)
                except (ValueError, TypeError) as exc:
                    raise MemoryStoreIntegrityError('stored name coverage is malformed') from exc
        for row in conn.execute(f'SELECT record_id,assertion_id,name_key,{",".join(_HISTORY_COLUMNS)} '
                                f'FROM name_observations WHERE record_id IN ({marks})', batch):
            history = NameHistory(*row[3:], coverage=descriptions.get(row[5]))
            result[(row[0], row[1], row[2])][history.workspace_id] = history
    return dict(result)


def _forget_name(conn, key) -> int:
    return sum(conn.execute(f'DELETE FROM {table} WHERE record_id=? AND assertion_id=? AND name_key=?', key).rowcount
               for table in ('name_observations', 'name_targets', 'name_reviews'))


def apply_batch(conn, targets, observations, *, extracted, record_reader, event_reader) -> int:
    """Commit one batch of captured evidence while its record instance/text still exists.

    Previously tracked assertions keep their evidence through later assertions
    and undo. A newly captured assertion that changed before this transaction
    cannot start history under an obsolete binding. Reads trust the stored names
    of a current assertion, so one the extraction rules no longer find leaves here.

    An unchanged assertion means unchanged text, so ``extracted`` still answers
    which names it holds. Extracting them again here would only make every other
    writer wait for the same answer.
    """
    by_record = defaultdict(list)
    for target in targets:
        by_record[target.record_id].append(target)
    old = histories(conn, by_record)
    existing = {(target.record_id, target.assertion_id, target.key): target
                for stored in assertion_targets(conn, by_record).values() for target in stored}
    changed = 0
    for record_id, selected in by_record.items():
        record = record_reader(record_id)
        if record is None:
            continue
        basis = assertion_basis(record, event_reader(record_id))
        for target in selected:
            key = (record_id, target.assertion_id, target.key)
            unchanged = target.assertion_id == basis.identity
            if unchanged and key not in extracted:
                changed += _forget_name(conn, key)
                continue
            received = observations.get(target, ())
            if not received:
                continue
            if (target.incarnation_id != record.incarnation_id or target.content_digest != basis.content_digest
                    or target != existing.get(key, target if unchanged else None)):
                continue
            if key not in existing:
                conn.execute('INSERT INTO name_targets VALUES(?,?,?,?,?,?,?,?)',
                             (record_id, target.incarnation_id, target.assertion_id, target.asserted_at,
                              target.content_digest, target.key, target.reference.value, ','.join(sorted(target.reference.kinds))))
                existing[key] = target
            previous = old.get(key, {})
            updated = advance_round(previous, received, asserted_at=target.asserted_at, reference=target.reference)
            for workspace_id, history in updated.items():
                if previous.get(workspace_id) == history:
                    continue
                if history.coverage is not None:
                    if history.coverage.digest != history.coverage_hash:
                        raise ValueError('name observation coverage does not match its identity')
                    conn.execute('INSERT OR IGNORE INTO name_coverage VALUES(?,?)',
                                 (history.coverage_hash, history.coverage.encode()))
                conn.execute('INSERT INTO name_observations(record_id,assertion_id,name_key,'
                             + ','.join(_HISTORY_COLUMNS) + ') VALUES('
                             + ','.join('?' for _ in range(3 + len(_HISTORY_COLUMNS))) + ') '
                             'ON CONFLICT(record_id,assertion_id,name_key,workspace_id) DO UPDATE SET '
                             + ','.join(f'{column}=excluded.{column}' for column in _HISTORY_COLUMNS[1:]),
                             (*key, *(getattr(history, column) for column in _HISTORY_COLUMNS)))
                changed += 1
    return changed


def finish_round(conn, changed: int) -> None:
    """Close a round. Its batches share one revision, so each can check nothing newer ran."""
    if changed:
        _prune_coverage(conn)
        _advance_revision(conn)
