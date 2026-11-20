"""Name history row access inside the canonical database's owned snapshots."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import fields

from daecore.memory.canonical._revisions import next_revision
from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.name_state import (
    CHANGED,
    ERASED,
    RETIRED,
    FileObservation,
    NameHistory,
    NameObservationMarker,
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
# Rises with each authored assertion, which restarts its memory's name checks. Name rounds do not guard on it:
# a round's stale assertion counts as unchecked, never flagged.
_ASSERTION_KEY = 'name_assertion_revision'
_UNUSED_COVERAGE = ('SELECT coverage_hash FROM name_coverage WHERE coverage_hash NOT IN '
                    '(SELECT coverage_hash FROM name_observations WHERE coverage_hash IS NOT NULL)')
_NAME_KEY_COLUMNS = 'record_id,assertion_id,name_key,workspace_id'
_OBSERVATION_PREFIX = 'name_observation:'
_ASSERTION_TABLES = ('name_file_matches', 'name_observations', 'name_targets', 'name_reviews')


def observation_markers(conn, workspace_ids):
    """Read only selected workspaces; ordinary memory revisions do not cover these rows."""
    selected = tuple(dict.fromkeys(workspace_ids))
    result = dict.fromkeys(selected, NameObservationMarker())
    for offset in range(0, len(selected), 400):
        batch = selected[offset:offset + 400]
        keys = tuple(_OBSERVATION_PREFIX + workspace for workspace in batch)
        for key, encoded in conn.execute(
            f'SELECT key,value FROM runtime_state WHERE key IN ({",".join("?" for _ in keys)})', keys,
        ):
            try:
                value = json.loads(encoded)
                if not isinstance(value, dict) or set(value) != {'revision', 'scan_id', 'finished_at'}:
                    raise ValueError('unexpected fields')
                marker = NameObservationMarker(**value)
                if marker.revision is None:
                    raise ValueError('stored marker has no revision')
                next_revision(marker.revision, changed=False)
                if marker.scan_id is None:
                    if marker.finished_at is not None:
                        raise ValueError('finish without a scan')
                elif (not isinstance(marker.scan_id, str) or not marker.scan_id
                      or type(marker.finished_at) not in (int, float)
                      or not math.isfinite(marker.finished_at) or marker.finished_at < 0):
                    raise ValueError('invalid finished scan')
            except (TypeError, ValueError) as exc:
                raise MemoryStoreIntegrityError('name observation marker is malformed') from exc
            result[key[len(_OBSERVATION_PREFIX):]] = marker
    return result


def _advance_observations(conn, changed, *, completed=()) -> bool:
    finished = {scan.workspace_id: scan for scan in completed}
    selected = set(changed) | finished.keys()
    advanced = False
    for workspace, marker in observation_markers(conn, sorted(selected)).items():
        scan = finished.get(workspace)
        scan_id, at = (scan.scan_id, scan.finished_at) if scan else (marker.scan_id, marker.finished_at)
        if workspace not in changed and (scan_id, at) == (marker.scan_id, marker.finished_at):
            continue
        value = {'revision': next_revision(marker.revision, changed=True),
                 'scan_id': scan_id, 'finished_at': at}
        conn.execute('INSERT INTO runtime_state(key,value) VALUES(?,?) '
                     'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                     (_OBSERVATION_PREFIX + workspace, json.dumps(value, separators=(',', ':'))))
        advanced = True
    return advanced


def missing_everywhere(conn, workspace_ids) -> list[str]:
    """The memories that can hold a name missing from every workspace: one some workspace once held, now
    absent, and seen present by none of ``workspace_ids``. Each flagged memory is among them; a reader still
    checks each against the current scans."""
    marks = ','.join('?' for _ in workspace_ids)
    return [row[0] for row in conn.execute(
        "SELECT DISTINCT o.record_id FROM name_observations o "
        "WHERE o.state='absent' AND o.missing_since IS NOT NULL AND o.first_seen IS NOT NULL "
        "AND NOT EXISTS (SELECT 1 FROM name_observations p WHERE p.record_id=o.record_id "
        "AND p.assertion_id=o.assertion_id AND p.name_key=o.name_key AND p.state='present' "
        f"AND p.workspace_id IN ({marks})) ORDER BY o.record_id", tuple(workspace_ids))]


def revision(conn) -> int:
    row = conn.execute('SELECT value FROM runtime_state WHERE key=?', (_REVISION_KEY,)).fetchone()
    if row is None:
        return 0
    value = row[0]
    if not isinstance(value, str) or not value.isascii() or not value.isdigit() or str(int(value)) != value:
        raise MemoryStoreIntegrityError('name history revision is malformed')
    return next_revision(int(value), changed=False)


def assertion_changed(conn) -> None:
    """Record that an authored assertion restarted its memory's name checks."""
    conn.execute('INSERT INTO runtime_state(key,value) VALUES(?,?) '
                 'ON CONFLICT(key) DO UPDATE SET value=CAST(runtime_state.value AS INTEGER)+1',
                 (_ASSERTION_KEY, '1'))


def assertion_revision(conn) -> int:
    """How many authored assertions have restarted name checks; 0 before the first."""
    row = conn.execute('SELECT value FROM runtime_state WHERE key=?', (_ASSERTION_KEY,)).fetchone()
    if row is None:
        return 0
    if not str(row[0]).isdecimal():
        raise MemoryStoreIntegrityError('the name assertion revision is malformed')
    return int(row[0])


def _advance_revision(conn) -> None:
    value = next_revision(revision(conn) or None, changed=True)
    conn.execute('INSERT INTO runtime_state(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                 (_REVISION_KEY, str(value)))


def remove_records(conn, record_ids) -> None:
    """Erase all assertions' observations and acknowledgments, including an absent record's."""
    ids = tuple(set(record_ids))
    changed = 0
    workspaces = set()
    for offset in range(0, len(ids), 400):
        batch = ids[offset:offset + 400]
        marks = ','.join('?' for _ in batch)
        workspaces.update(row[0] for row in conn.execute(
            f'SELECT DISTINCT workspace_id FROM name_observations WHERE record_id IN ({marks})', batch))
        for table in _ASSERTION_TABLES:
            changed += conn.execute(f'DELETE FROM {table} WHERE record_id IN ({marks})', batch).rowcount
    if changed:
        _advance_observations(conn, workspaces)
        _prune_coverage(conn)
        _advance_revision(conn)


def _prune_coverage(conn):
    conn.execute(f'DELETE FROM name_coverage WHERE coverage_hash IN ({_UNUSED_COVERAGE})')


def unused_coverage(conn) -> tuple[str, ...]:
    """Coverage nothing refers to. Finding it reads every observation, so a round asks before taking the lease."""
    return tuple(row[0] for row in conn.execute(_UNUSED_COVERAGE))


def replace_body(conn, record) -> None:
    """A new imported body or privacy rewrite cannot retain old textual names."""
    row = conn.execute('SELECT incarnation_id,content FROM records WHERE id=?', (record.id,)).fetchone()
    if row is not None and (row[0] != record.incarnation_id or row[1] != record.content):
        remove_records(conn, (record.id,))


def _target(row) -> NameTarget:
    target = NameTarget(*row[:5], NamedReference(row[5], frozenset(row[6].split(','))))
    if target.key != row[7]:
        raise MemoryStoreIntegrityError('a stored name target has a mismatched identity')
    return target


def read_targets(conn):
    for row in conn.execute(f'SELECT {_TARGET_COLUMNS} FROM name_targets '
                            'ORDER BY record_id,assertion_id,name_key'):
        yield _target(row)


def _whole_records(record_ids, *, assertion_ids=None):
    """Each SQL condition, with its values, that reads everything of these records."""
    ids = tuple(dict.fromkeys(record_ids))
    for offset in range(0, len(ids), 400):
        batch = ids[offset:offset + 400]
        if assertion_ids is None:
            yield f"record_id IN ({','.join('?' for _ in batch)})", batch
        else:
            pairs = [(record_id, assertion_ids[record_id]) for record_id in batch]
            yield ("(record_id,assertion_id) IN (SELECT json_extract(value,'$[0]'),"
                   "json_extract(value,'$[1]') FROM json_each(?))", (json.dumps(pairs),))


def _named_rows(targets):
    """Each SQL condition, with its values, that reads only these names.

    A very long record spans batches, and reading all of it for each one would
    make every batch as slow as the record is long.
    """
    names = defaultdict(list)
    for target in targets:
        names[target.record_id, target.assertion_id].append(target.key)
    for (record_id, assertion_id), keys in names.items():
        for offset in range(0, len(keys), 400):
            batch = keys[offset:offset + 400]
            yield (f"record_id=? AND assertion_id=? AND name_key IN ({','.join('?' for _ in batch)})",
                   (record_id, assertion_id, *batch))


def _targets_where(conn, conditions) -> dict[tuple[str, str], list[NameTarget]]:
    result = defaultdict(list)
    for condition, values in conditions:
        for row in conn.execute(f'SELECT {_TARGET_COLUMNS} FROM name_targets WHERE {condition}', values):
            target = _target(row)
            result[target.record_id, target.assertion_id].append(target)
    return dict(result)


def assertion_targets(conn, record_ids, *, assertion_ids=None) -> dict[tuple[str, str], list[NameTarget]]:
    """Stored names by record and assertion, so a read need not extract them again."""
    return _targets_where(conn, _whole_records(record_ids, assertion_ids=assertion_ids))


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


def _read_coverage(conn, digests, descriptions) -> None:
    unread = tuple(digests - descriptions.keys())
    for offset in range(0, len(unread), 400):
        batch = unread[offset:offset + 400]
        marks = ','.join('?' for _ in batch)
        for digest, text in conn.execute(f'SELECT coverage_hash,description FROM name_coverage '
                                         f'WHERE coverage_hash IN ({marks})', batch):
            try:
                descriptions[digest] = NameCoverage.decode(text, digest)
            except (ValueError, TypeError) as exc:
                raise MemoryStoreIntegrityError('stored name coverage is malformed') from exc


def _histories_where(conn, conditions):
    result = defaultdict(dict)
    descriptions = {}
    for condition, values in conditions:
        rows = conn.execute(f'SELECT record_id,assertion_id,name_key,{",".join(_HISTORY_COLUMNS)} '
                            f'FROM name_observations WHERE {condition}', values).fetchall()
        _read_coverage(conn, {row[5] for row in rows if row[5] is not None}, descriptions)
        for row in rows:
            history = NameHistory(*row[3:], coverage=descriptions.get(row[5]))
            result[(row[0], row[1], row[2])][history.workspace_id] = history
    return dict(result)


def histories(conn, record_ids):
    """All retained assertion histories, grouped without rereading source files."""
    return _histories_where(conn, _whole_records(record_ids))


def file_matches(conn, conditions):
    """Physical file candidates, keyed by the exact observation that owns them."""
    result = defaultdict(list)
    for condition, values in conditions:
        for row in conn.execute(f'SELECT {_NAME_KEY_COLUMNS},path FROM name_file_matches WHERE {condition} '
                                f'ORDER BY {_NAME_KEY_COLUMNS},path', values):
            result[tuple(row[:4])].append(row[4])
    return {key: tuple(paths) for key, paths in result.items()}


def _in_workspaces(conditions, workspace_ids):
    for condition, values in conditions:
        if workspace_ids is None:
            yield condition, values
        else:
            yield f'({condition}) AND workspace_id IN (SELECT value FROM json_each(?))', (*values, json.dumps(list(workspace_ids)))


def read_file_matches(conn, record_ids, *, workspace_ids=None, assertion_ids=None):
    return file_matches(conn, _in_workspaces(_whole_records(record_ids, assertion_ids=assertion_ids), workspace_ids))


def file_observations(conn, record_ids, workspace_ids, *, assertion_ids=None):
    result = {}
    for condition, values in _in_workspaces(_whole_records(record_ids, assertion_ids=assertion_ids), workspace_ids):
        for row in conn.execute(f'SELECT {_NAME_KEY_COLUMNS},state,checked_finish,scan_id,witness_path '
                                f'FROM name_observations WHERE {condition}', values):
            result[tuple(row[:4])] = FileObservation(*row[4:])
    return result


def file_counts(conn, record_ids):
    result = {}
    for condition, values in _whole_records(record_ids):
        result.update((tuple(row[:4]), row[4]) for row in conn.execute(
            f'SELECT {_NAME_KEY_COLUMNS},COUNT(*) FROM name_file_matches WHERE {condition} '
            f'GROUP BY {_NAME_KEY_COLUMNS}', values))
    return result


def _replace_files(conn, key, paths):
    conn.execute('DELETE FROM name_file_matches WHERE record_id=? AND assertion_id=? AND name_key=? AND workspace_id=?', key)
    conn.executemany('INSERT INTO name_file_matches VALUES(?,?,?,?,?)', ((*key, path) for path in paths))


def _forget_name(conn, key) -> int:
    return sum(conn.execute(f'DELETE FROM {table} WHERE record_id=? AND assertion_id=? AND name_key=?', key).rowcount
               for table in _ASSERTION_TABLES)


def apply_batch(conn, targets, observations, *, extracted, record_reader, event_reader, read_undone,
                tally=None) -> int:
    """Commit one batch of captured evidence while its record instance/text still exists.

    Previously tracked assertions keep their evidence through later assertions
    and undo. A newly captured assertion that changed before this transaction
    cannot start history under an obsolete binding. Reads trust the stored names
    of a current assertion, so one the extraction rules no longer find leaves here,
    and every one they find is stored, checked or not, whichever projects are enabled.

    An unchanged assertion means unchanged text, so ``extracted`` still answers
    which names it holds. Extracting them again here would only make every other
    writer wait for the same answer.

    ``tally`` (a ``RoundTally``) receives, for each observation of each name, how
    the round treated it or why it wrote nothing.
    """
    def account(target, reason):
        if tally is not None:
            for observation in observations.get(target, ()):
                tally.add(observation.workspace_id, reason)

    by_record = defaultdict(list)
    for target in targets:
        by_record[target.record_id].append(target)
    named = tuple(_named_rows(targets))
    old = _histories_where(conn, named)
    old_files = file_matches(conn, named)
    existing = {(target.record_id, target.assertion_id, target.key): target
                for stored in _targets_where(conn, named).values() for target in stored}
    changed = 0
    workspaces = set()
    undone = read_undone(by_record)
    for record_id, selected in by_record.items():
        record = record_reader(record_id)
        if record is None:
            for target in selected:
                account(target, ERASED)
            continue
        basis = assertion_basis(record, event_reader(record_id), undone[record_id])
        for target in selected:
            key = (record_id, target.assertion_id, target.key)
            unchanged = target.assertion_id == basis.identity
            if unchanged and key not in extracted:
                account(target, RETIRED)
                changed += _forget_name(conn, key)
                workspaces.update(old.get(key, {}))
                continue
            if (target.incarnation_id != record.incarnation_id or target.content_digest != basis.content_digest
                    or target != existing.get(key, target if unchanged else None)):
                account(target, CHANGED)
                continue
            if key not in existing:
                conn.execute('INSERT INTO name_targets VALUES(?,?,?,?,?,?,?,?)',
                             (record_id, target.incarnation_id, target.assertion_id, target.asserted_at,
                              target.content_digest, target.key, target.reference.value, ','.join(sorted(target.reference.kinds))))
                existing[key] = target
            received = observations.get(target, ())
            if not received:
                continue
            previous = old.get(key, {})
            updated, outcomes = advance_round(previous, received, asserted_at=target.asserted_at,
                                              reference=target.reference)
            if tally is not None:
                for workspace_id, outcome in outcomes.items():
                    tally.add(workspace_id, outcome)
            incoming = {observation.workspace_id: observation for observation in received}
            for workspace_id, history in updated.items():
                file_key = (*key, workspace_id)
                observed = incoming.get(workspace_id)
                paths = (tuple(sorted(set(observed.file_paths))) if observed is not None
                         and history.state == 'present' and history.scan_id == observed.scan_id else ())
                if previous.get(workspace_id) == history and old_files.get(file_key, ()) == paths:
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
                if old_files.get(file_key, ()) != paths:
                    _replace_files(conn, file_key, paths)
                changed += 1
                workspaces.add(workspace_id)
    _advance_observations(conn, workspaces)
    return changed


def finish_round(conn, changed: int, unused, *, completed=()) -> None:
    """Close a round. Its batches share one revision, so each can check nothing newer ran."""
    completed_changed = _advance_observations(conn, (), completed=completed)
    if changed or completed_changed:
        for offset in range(0, len(unused), 400):
            batch = unused[offset:offset + 400]
            conn.execute(f"DELETE FROM name_coverage WHERE coverage_hash IN ({','.join('?' for _ in batch)})", batch)
        _advance_revision(conn)
