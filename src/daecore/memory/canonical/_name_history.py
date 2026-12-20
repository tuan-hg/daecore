"""Stage, publish and retire code name checks in the canonical database."""
from __future__ import annotations

import json
from collections import defaultdict
from contextlib import closing
from typing import NamedTuple

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.name_state import (
    FRESH_OUTCOMES,
    UNSTABLE_LIMIT,
    NameHistory,
    NameResult,
    NameReview,
    NameTarget,
    RoundRow,
    ordered_path_digest,
)
from daecore.name_coverage import NameCoverage
from daecore.named_references import NamedReference

_PUBLISHED_KEY = 'name_published_round'
_COUNTER_KEY = 'name_round_counter'
# Rises with every acknowledgment change, which changes the review queue within one published round.
_REVIEW_KEY = 'name_review_revision'
# Rises with each authored assertion, which restarts its memory's name checks.
_ASSERTION_KEY = 'name_assertion_revision'
# Rises with every erasure, and with a body rewrite that takes a memory's names out of the rounds: a round
# staged across either must not publish.
_REMOVAL_KEY = 'name_removal_revision'
_TARGET_COLUMNS = 'record_id,incarnation_id,assertion_id,asserted_at,content_digest,value,kinds,name_key'
_HISTORY_COLUMNS = ('workspace_id', 'state', 'coverage_hash', 'first_seen', 'last_seen', 'missing_since',
                    'checked_start', 'checked_finish', 'scan_id', 'boot_id', 'witness_path', 'git_witness', 'moved_to',
                    'checked_coverage_hash')
_ROW_COLUMNS = (*_HISTORY_COLUMNS, 'out_of_view_reason', 'sighting_round', 'outcome', 'unstable_run',
                'evidence_release', 'match_set')
# A carried row preserves its evidence, including its immutable coverage and file-set identities.
_EVIDENCE_COLUMNS = tuple(col for col in _ROW_COLUMNS if col not in ('outcome', 'unstable_run'))
_PROJECT_COLUMNS = ('workspace_id', 'scan_id', 'boot_id', 'scan_started', 'scan_finished', 'coverage_hash', 'unchecked',
                    'carried_since', 'latest_finish', 'alias_map', 'root')
_CHUNK = 400
_DIRECT_LOOKUP_RECORDS = 20


class StoredProject(NamedTuple):
    """One project of a stored round: the scan it checked there, or why it could not, with the date of the result
    it carried, the latest check finish on the project's rows, and its file listing: the alias map and the root
    its logical paths are under, carried with the result for a project the round could not check."""

    workspace_id: str
    scan_id: str | None
    boot_id: str | None
    scan_started: float | None
    scan_finished: float | None
    coverage_hash: str | None
    unchecked: str | None
    carried_since: float | None
    latest_finish: float | None
    alias_map: str | None
    root: str | None


def _number(conn, key) -> int:
    row = conn.execute('SELECT value FROM runtime_state WHERE key=?', (key,)).fetchone()
    if row is None:
        return 0
    if not str(row[0]).isdecimal():
        raise MemoryStoreIntegrityError(f'{key} is malformed')
    return int(row[0])


def _set_number(conn, key, value: int) -> None:
    conn.execute('INSERT INTO runtime_state(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                 (key, str(value)))


def digest(values) -> str:
    """The identity of an immutable set of paths or path pairs."""
    return ordered_path_digest(sorted(values))


# ----------------------------------------------------------------------------------------------------------------
# Revisions a read binds


def published_round(conn) -> int | None:
    value = _number(conn, _PUBLISHED_KEY)
    return value or None


def review_revision(conn) -> int:
    return _number(conn, _REVIEW_KEY)


def removal_revision(conn) -> int:
    return _number(conn, _REMOVAL_KEY)


def assertion_changed(conn) -> None:
    """Record that an authored assertion restarted its memory's name checks."""
    _set_number(conn, _ASSERTION_KEY, _number(conn, _ASSERTION_KEY) + 1)


def assertion_revision(conn) -> int:
    """How many authored assertions have restarted name checks; 0 before the first."""
    return _number(conn, _ASSERTION_KEY)


# ----------------------------------------------------------------------------------------------------------------
# A round's life: begin, stage, seal, publish, retire


def predecessor(conn) -> int | None:
    """The round a new one builds from: the published round, or the converted baseline before the first."""
    published = published_round(conn)
    if published is not None:
        return published
    row = conn.execute("SELECT round_id FROM name_rounds WHERE state='baseline'").fetchone()
    return None if row is None else row[0]


def begin_round(conn, *, started_at: float, authorities: dict) -> tuple[int, int | None]:
    """Start a round under a new id, retiring any earlier round left unfinished; its id and predecessor."""
    conn.execute("UPDATE name_rounds SET state='retired' WHERE state IN ('staging','sealed')")
    newest = conn.execute('SELECT max(round_id) FROM name_rounds').fetchone()[0] or 0
    round_id = max(_number(conn, _COUNTER_KEY), newest) + 1
    _set_number(conn, _COUNTER_KEY, round_id)
    before = predecessor(conn)
    conn.execute("INSERT INTO name_rounds(round_id,predecessor,state,started_at,published_at,authorities) "
                 "VALUES(?,?,'staging',?,NULL,?)",
                 (round_id, before, started_at, json.dumps(authorities, sort_keys=True, separators=(',', ':'))))
    return round_id, before


def staging(conn, round_id: int, before: int | None, removals: int) -> bool:
    """Whether round ``round_id`` may still write: it is being staged, nothing replaced its predecessor, and no
    memory's names left the store since it captured them (``removals``)."""
    row = conn.execute('SELECT state FROM name_rounds WHERE round_id=?', (round_id,)).fetchone()
    return (row is not None and row[0] == 'staging' and predecessor(conn) == before
            and removal_revision(conn) == removals)


def listing_identity(conn, alias_map: str, change=None) -> str:
    """The identity of the files stored as ``alias_map``, as they will be once ``change`` is made."""
    stored = map(tuple, alias_pairs(conn, alias_map))
    return ordered_path_digest(stored if change is None else change.applied(stored))


def write_alias_pairs(conn, alias_map: str, pairs) -> None:
    conn.executemany('INSERT OR IGNORE INTO name_alias_maps(alias_map,logical,physical) VALUES(?,?,?)',
                     ((alias_map, logical, physical) for logical, physical in pairs))


def write_projects(conn, round_id: int, projects) -> None:
    """Each project enabled when the round began, as ``_PROJECT_COLUMNS`` tuples."""
    conn.executemany(f"INSERT INTO name_round_projects(round_id,{','.join(_PROJECT_COLUMNS)}) "
                     f"VALUES(?,{','.join('?' for _ in _PROJECT_COLUMNS)})",
                     ((round_id, *project) for project in projects))


def _intern_targets(conn, targets) -> dict[tuple[str, str, str], int]:
    """Each target's id, storing those no round has stored yet."""
    for target in targets:
        conn.execute(f'INSERT OR IGNORE INTO name_targets({_TARGET_COLUMNS}) VALUES(?,?,?,?,?,?,?,?)',
                     (target.record_id, target.incarnation_id, target.assertion_id, target.asserted_at,
                      target.content_digest, target.reference.value, ','.join(sorted(target.reference.kinds)),
                      target.key))
    ids = {}
    for target in targets:
        row = conn.execute('SELECT target_id FROM name_targets WHERE record_id=? AND assertion_id=? AND name_key=?',
                           (target.record_id, target.assertion_id, target.key)).fetchone()
        ids[target.record_id, target.assertion_id, target.key] = row[0]
    return ids


def _match_set(conn, files) -> str | None:
    if not files:
        return None
    identity = digest(files)
    if conn.execute('SELECT 1 FROM name_rows WHERE match_set=? LIMIT 1', (identity,)).fetchone() is None:
        conn.executemany('INSERT OR IGNORE INTO name_match_sets(match_set,path) VALUES(?,?)',
                         ((identity, path) for path in files))
        # A set is named by its content: before a first row names it, it must hold exactly those files.
        stored = [row[0] for row in conn.execute('SELECT path FROM name_match_sets WHERE match_set=?', (identity,))]
        if digest(stored) != identity:
            raise MemoryStoreIntegrityError('a file match set does not hold exactly the files its digest names')
    return identity


def _coverage(conn, history: NameHistory, stored: set[str]) -> None:
    if history.coverage is not None and history.coverage_hash is not None:
        if history.coverage.digest != history.coverage_hash:
            raise ValueError('name observation coverage does not match its identity')
        if history.coverage_hash not in stored:
            conn.execute('INSERT OR IGNORE INTO name_coverage VALUES(?,?)', (history.coverage_hash, history.coverage.encode()))
            stored.add(history.coverage_hash)


def write_names(conn, round_id: int, decided, assertions) -> None:
    """Stage this batch's name decisions and newly captured assertion headers."""
    ids = _intern_targets(conn, [target for target, _rows, _result in decided])
    stored: set[str] = set()
    for target, rows, result in decided:
        target_id = ids[target.record_id, target.assertion_id, target.key]
        for row in rows.values():
            _coverage(conn, row.history, stored)
            conn.execute(f"INSERT INTO name_rows(round_id,target_id,{','.join(_ROW_COLUMNS)}) "
                         f"VALUES(?,?,{','.join('?' for _ in _ROW_COLUMNS)})",
                         (round_id, target_id, *(getattr(row.history, column) for column in _HISTORY_COLUMNS),
                          row.reason, row.sighting_round, row.outcome, row.unstable_run, row.release,
                          _match_set(conn, row.files)))
        conn.execute('INSERT INTO name_results(round_id,target_id,state,since,disappearance,evidence_release) '
                     'VALUES(?,?,?,?,?,?)',
                     (round_id, target_id, result.state, result.since, result.disappearance, result.release))
    conn.executemany('INSERT INTO name_round_assertions(round_id,record_id,assertion_id) VALUES(?,?,?)',
                     ((round_id, record_id, assertion_id) for record_id, assertion_id in assertions))


def write_dropped(conn, round_id: int, dropped) -> None:
    """Assertions the round wrote nothing for, as ``(record_id, assertion_id)``, their memory having been saved
    again or its text or instance having changed. One split across batches can change between them: what an
    earlier batch staged for it goes, so an assertion is wholly staged or wholly dropped."""
    for record_id, assertion_id in dropped:
        targets = 'SELECT target_id FROM name_targets WHERE record_id=? AND assertion_id=?'
        for table in ('name_rows', 'name_results'):
            conn.execute(f'DELETE FROM {table} WHERE round_id=? AND target_id IN ({targets})',
                         (round_id, record_id, assertion_id))
        conn.execute('DELETE FROM name_round_assertions WHERE round_id=? AND record_id=? AND assertion_id=?',
                     (round_id, record_id, assertion_id))
    conn.executemany('INSERT OR IGNORE INTO name_round_dropped(round_id,record_id,assertion_id) VALUES(?,?,?)',
                     ((round_id, *entry) for entry in dropped))


def dropped_in(conn, round_id: int, record_id: str, assertion_id: str) -> bool:
    """Whether round ``round_id`` dropped this assertion, which it then writes nothing more for."""
    return conn.execute('SELECT 1 FROM name_round_dropped WHERE round_id=? AND record_id=? AND assertion_id=?',
                        (round_id, record_id, assertion_id)).fetchone() is not None


_UNCAPTURED = ('NOT EXISTS (SELECT 1 FROM name_round_assertions a WHERE a.round_id=? '
               'AND a.record_id=t.record_id AND a.assertion_id=t.assertion_id)')


def needs_retained(conn, round_id: int, before: int) -> bool:
    """Whether any earlier result lacks a complete assertion in the staged round."""
    return conn.execute(
        'SELECT 1 FROM name_results p JOIN name_targets t ON t.target_id=p.target_id '
        f'WHERE p.round_id=? AND {_UNCAPTURED} LIMIT 1',
        (before, round_id)).fetchone() is not None


def copy_retained(conn, round_id: int, before: int | None, after: int, limit: int) -> int | None:
    """Preserve earlier assertions for undo. Names no longer extracted from recaptured text leave with their history."""
    if before is None:
        return None
    # Every name the predecessor decided has a result, a name no project could hold included; not every name has
    # a row, so the results set the batches.
    upto = conn.execute('SELECT max(target_id) FROM (SELECT target_id FROM name_results WHERE round_id=? '
                        'AND target_id>? ORDER BY target_id LIMIT ?)', (before, after, limit)).fetchone()[0]
    if upto is None:
        return None
    columns = ','.join(_ROW_COLUMNS)
    # Changing the text ends a name's run of blocked checks, so a text an undo may restore keeps none.
    carried = ','.join("'retained'" if column == 'outcome' else '0' if column == 'unstable_run' else f'p.{column}'
                       for column in _ROW_COLUMNS)
    uncaptured = ('JOIN name_targets t ON t.target_id=p.target_id WHERE p.round_id=? AND p.target_id>? '
                  f'AND p.target_id<=? AND {_UNCAPTURED}')
    conn.execute(f'INSERT INTO name_rows(round_id,target_id,{columns}) SELECT ?,p.target_id,{carried} '
                 f'FROM name_rows p {uncaptured}', (round_id, before, after, upto, round_id))
    conn.execute('INSERT INTO name_results(round_id,target_id,state,since,disappearance,evidence_release) '
                 'SELECT ?,p.target_id,p.state,p.since,p.disappearance,p.evidence_release '
                 f'FROM name_results p {uncaptured}', (round_id, before, after, upto, round_id))
    return upto


class StagedRound(NamedTuple):
    """What one round staged, read back for its seal."""

    # Global totals for assertions with a header, including any identities the capture never requested.
    rows: int
    results: int
    # The ``(record, assertion)`` pairs it captured whole, and those it dropped.
    headers: frozenset
    dropped: frozenset
    # For every other assertion, whose evidence is the predecessor's: how many of the predecessor's rows and results
    # it lacks, and how many it holds that the predecessor does not.
    inherited: tuple[int, int]


def staged_round(conn, round_id: int) -> StagedRound:
    """Read back what round ``round_id`` staged."""
    headers = frozenset(tuple(row) for row in conn.execute(
        'SELECT record_id,assertion_id FROM name_round_assertions WHERE round_id=?', (round_id,)))
    dropped = frozenset(tuple(row) for row in conn.execute(
        'SELECT record_id,assertion_id FROM name_round_dropped WHERE round_id=?', (round_id,)))

    def written(table):
        return conn.execute(
            f'SELECT count(*) FROM {table} n JOIN name_targets t ON t.target_id=n.target_id '
            'JOIN name_round_assertions a ON a.round_id=n.round_id AND a.record_id=t.record_id '
            'AND a.assertion_id=t.assertion_id WHERE n.round_id=?', (round_id,)).fetchone()[0]

    return StagedRound(written('name_rows'), written('name_results'), headers, dropped, _inherited(conn, round_id))


def _inherited(conn, round_id: int) -> tuple[int, int]:
    """Compare, both ways, the rows and results round ``round_id`` holds for the assertions it did not capture
    whole with its predecessor's for them: its copies must be exact, and it may hold nothing else."""
    before = conn.execute('SELECT predecessor FROM name_rounds WHERE round_id=?', (round_id,)).fetchone()[0]
    outside = ('JOIN name_targets t ON t.target_id={0}.target_id WHERE {0}.round_id=? AND NOT EXISTS '
               '(SELECT 1 FROM name_round_assertions a WHERE a.round_id=? AND a.record_id=t.record_id '
               'AND a.assertion_id=t.assertion_id)')
    # A copy keeps all evidence; its outcome and its run of blocked checks are the copy's own.
    row_columns = ','.join(f'r.{column}' for column in ('target_id', *_EVIDENCE_COLUMNS))
    rows = f'SELECT {row_columns} FROM name_rows r ' + outside.format('r')
    results = ('SELECT n.target_id,n.state,n.since,n.disappearance,n.evidence_release FROM name_results n '
               + outside.format('n'))

    def count(sql, values):
        return conn.execute(f'SELECT COUNT(*) FROM ({sql})', values).fetchone()[0]

    kept = f"{rows} AND r.outcome='retained'"
    missing = (count(f'{rows} EXCEPT {kept}', (before, round_id, round_id, round_id))
               + count(f'{results} EXCEPT {results}', (before, round_id, round_id, round_id)))
    unexpected = (count(f"{rows} AND r.outcome<>'retained'", (round_id, round_id))
                  + count(f'{kept} EXCEPT {rows}', (round_id, round_id, before, round_id))
                  + count(f'{results} EXCEPT {results}', (round_id, round_id, before, round_id)))
    return missing, unexpected


def outcome_counts(conn, round_id: int) -> dict[str, dict[str, int]]:
    """How many names each project's check concluded about, or met each blocker for."""
    counts = defaultdict(dict)
    for workspace_id, outcome, count in conn.execute(
            'SELECT workspace_id,outcome,count(*) FROM name_rows WHERE round_id=? AND outcome IN '
            f"({','.join('?' for _ in FRESH_OUTCOMES)}) GROUP BY workspace_id,outcome",
            (round_id, *sorted(FRESH_OUTCOMES))):
        counts[workspace_id][outcome] = count
    return dict(counts)


def stuck_counts(conn, round_id: int) -> dict[str, int]:
    """Per enabled project, how many names a file being written blocked through ``UNSTABLE_LIMIT`` published
    checks in a row: rows the round decided or carried, never one it retained or of a name set aside."""
    return dict(conn.execute(
        'SELECT r.workspace_id,count(*) FROM name_rows r JOIN name_results n ON n.round_id=r.round_id '
        "AND n.target_id=r.target_id WHERE r.round_id=? AND r.unstable_run>=? AND r.outcome<>'retained' "
        "AND n.state<>'set_aside' GROUP BY r.workspace_id", (round_id, UNSTABLE_LIMIT)))


def seal(conn, round_id: int) -> None:
    conn.execute("UPDATE name_rounds SET state='sealed' WHERE round_id=? AND state='staging'", (round_id,))


def publish(conn, round_id: int, before: int | None, removals: int, *, published_at: float,
            listing_changes=()) -> bool:
    """Make sealed round ``round_id`` the one readers see, if its predecessor still stands and no memory's
    names left the store since it captured them; the round it replaces, and a converted baseline, are retired
    at once. A listing both rounds name changes in the same transaction, so no reader pairs either round with
    the other's files."""
    row = conn.execute('SELECT state FROM name_rounds WHERE round_id=?', (round_id,)).fetchone()
    if row is None or row[0] != 'sealed' or predecessor(conn) != before or removal_revision(conn) != removals:
        return False
    for change in listing_changes:
        conn.executemany('DELETE FROM name_alias_maps WHERE alias_map=? AND logical=?',
                         ((change.alias_map, logical) for logical in change.gone))
        conn.executemany('INSERT INTO name_alias_maps(alias_map,logical,physical) VALUES(?,?,?) '
                         'ON CONFLICT(alias_map,logical) DO UPDATE SET physical=excluded.physical',
                         ((change.alias_map, logical, physical) for logical, physical in change.written))
    conn.execute("UPDATE name_rounds SET state='retired' WHERE state IN ('published','baseline')")
    conn.execute("UPDATE name_rounds SET state='published',published_at=? WHERE round_id=?", (published_at, round_id))
    _set_number(conn, _PUBLISHED_KEY, round_id)
    return True


def _listing_used(conn, listing: str) -> bool:
    return conn.execute('SELECT 1 FROM name_round_projects WHERE alias_map=? LIMIT 1', (listing,)).fetchone() is not None


def _unused_listings(conn, limit: int):
    """Seek past each live map as a whole, including partially staged listings."""
    after = ''
    while limit:
        row = conn.execute('SELECT alias_map FROM name_alias_maps WHERE alias_map>? '
                           'ORDER BY alias_map LIMIT 1', (after,)).fetchone()
        if row is None:
            return
        after = row[0]
        if not _listing_used(conn, after):
            count = conn.execute('SELECT count(*) FROM (SELECT 1 FROM name_alias_maps WHERE alias_map=? LIMIT ?)',
                                 (after, limit)).fetchone()[0]
            yield after, count
            limit -= count


# Use the same reference checks to find candidates on a reader and to delete them under BEGIN IMMEDIATE.
_SHARED_ROWS = (
    ('name_match_sets', ('match_set', 'path'),
     'NOT EXISTS (SELECT 1 FROM name_rows r WHERE r.match_set=name_match_sets.match_set)'),
    ('name_coverage', ('coverage_hash',),
     'NOT EXISTS (SELECT 1 FROM name_rows r WHERE r.coverage_hash=name_coverage.coverage_hash)'),
    ('name_targets', ('target_id',),
     'NOT EXISTS (SELECT 1 FROM name_rows r WHERE r.target_id=name_targets.target_id) '
     'AND NOT EXISTS (SELECT 1 FROM name_results n WHERE n.target_id=name_targets.target_id)'),
)


class _Retirement(NamedTuple):
    round_id: int | None
    listings: tuple[tuple[str, int], ...] = ()
    rows: tuple = ()


def retirement_batch(conn, limit: int) -> _Retirement | None:
    """Find at most one batch per shared table without holding up saves on a mostly live store."""
    row = conn.execute("SELECT round_id FROM name_rounds WHERE state='retired' ORDER BY round_id LIMIT 1").fetchone()
    if row is not None:
        return _Retirement(row[0])
    listings = tuple(_unused_listings(conn, limit))
    rows = tuple(conn.execute(f"SELECT {','.join(keys)} FROM {table} WHERE {unused} LIMIT ?", (limit,)).fetchall()
                 for table, keys, unused in _SHARED_ROWS)
    return _Retirement(None, listings, rows) if listings or any(rows) else None


def retire_step(conn, batch: _Retirement, limit: int) -> int:
    """Only remove rows still unused at the time of deletion."""
    round_id = batch.round_id
    if round_id is not None:
        if not conn.execute("SELECT 1 FROM name_rounds WHERE round_id=? AND state='retired'", (round_id,)).fetchone():
            return 0
        for table, keys in _ROUND_TABLE_KEYS.items():
            if deleted := _delete_round_rows(conn, table, keys, round_id, limit):
                return deleted
        conn.execute('DELETE FROM name_rounds WHERE round_id=?', (round_id,))
        return 1
    removed = 0
    for listing, count in batch.listings:
        if _listing_used(conn, listing):
            continue
        removed += conn.execute(
            'DELETE FROM name_alias_maps WHERE alias_map=? AND logical IN '
            '(SELECT logical FROM name_alias_maps WHERE alias_map=? ORDER BY logical LIMIT ?)',
            (listing, listing, count)).rowcount
    for (table, keys, unused), victims in zip(_SHARED_ROWS, batch.rows, strict=True):
        if victims:
            where = ' AND '.join(f'{key}=?' for key in keys)
            removed += conn.executemany(f'DELETE FROM {table} WHERE {where} AND {unused}', victims).rowcount
    return removed


# Each table a round owns rows in, with the rest of its primary key after the round.
_ROUND_TABLE_KEYS = {
    'name_rows': ('target_id', 'workspace_id'),
    'name_results': ('target_id',),
    'name_round_assertions': ('record_id', 'assertion_id'),
    'name_round_dropped': ('record_id', 'assertion_id'),
    'name_round_projects': ('workspace_id',),
}


def _delete_round_rows(conn, table: str, keys: tuple[str, ...], round_id: int, limit: int) -> int:
    victims = conn.execute(f"SELECT {','.join(keys)} FROM {table} WHERE round_id=? LIMIT ?",
                           (round_id, limit)).fetchall()
    if not victims:
        return 0
    where = ' AND '.join(f'{key}=?' for key in keys)
    conn.executemany(f'DELETE FROM {table} WHERE round_id=? AND {where}', ((round_id, *key) for key in victims))
    return len(victims)


# ----------------------------------------------------------------------------------------------------------------
# Reading one round


def _target(row) -> NameTarget:
    target = NameTarget(*row[:5], NamedReference(row[5], frozenset(row[6].split(','))))
    if target.key != row[7]:
        raise MemoryStoreIntegrityError('a stored name target has a mismatched identity')
    return target


def _records(record_ids):
    ids = tuple(dict.fromkeys(record_ids))
    for offset in range(0, len(ids), _CHUNK):
        yield ids[offset:offset + _CHUNK]


def published_at(conn, round_id: int | None) -> float | None:
    """When round ``round_id`` was published; None for a round never published."""
    if round_id is None:
        return None
    row = conn.execute('SELECT published_at FROM name_rounds WHERE round_id=?', (round_id,)).fetchone()
    return None if row is None else row[0]


def round_projects(conn, round_id: int | None) -> dict[str, StoredProject]:
    """Each project of the round, by project."""
    if round_id is None:
        return {}
    return {row[0]: StoredProject(*row) for row in conn.execute(
        f"SELECT {','.join(_PROJECT_COLUMNS)} FROM name_round_projects WHERE round_id=? ORDER BY workspace_id",
        (round_id,))}


def round_assertions(conn, round_id: int | None, record_ids) -> frozenset[tuple[str, str]]:
    """The ``(record, assertion)`` pairs the round captured whole for these memories."""
    if round_id is None:
        return frozenset()
    result = set()
    for batch in _records(record_ids):
        result.update(tuple(row) for row in conn.execute(
            'SELECT record_id,assertion_id FROM name_round_assertions WHERE round_id=? AND '
            f"record_id IN ({','.join('?' for _ in batch)})", (round_id, *batch)))
    return frozenset(result)


def round_names(conn, round_id: int | None, record_ids) -> dict[tuple[str, str], list[tuple[NameTarget, NameResult]]]:
    """Each captured assertion's names with their results in the round, by record and assertion."""
    result = defaultdict(list)
    if round_id is None:
        return {}
    for batch in _records(record_ids):
        # For a page of memories, start at their targets so SQLite cannot scan the entire round.
        # For larger reads a sparse round can be cheaper to visit first. Let SQLite choose.
        tables = ('name_targets t CROSS JOIN name_results n' if len(batch) <= _DIRECT_LOOKUP_RECORDS
                  else 'name_results n JOIN name_targets t')
        for row in conn.execute(
                f"SELECT {','.join('t.' + column for column in _TARGET_COLUMNS.split(','))},"
                f'n.state,n.since,n.disappearance,n.evidence_release FROM {tables} '
                'ON t.target_id=n.target_id WHERE n.round_id=? AND t.record_id IN '
                f"({','.join('?' for _ in batch)}) ORDER BY t.record_id,t.assertion_id,t.name_key",
                (round_id, *batch)):
            target = _target(row[:8])
            result[target.record_id, target.assertion_id].append((target, NameResult(*row[8:])))
    return dict(result)


def _read_coverage(conn, digests, descriptions) -> None:
    unread = tuple(digests - descriptions.keys())
    for offset in range(0, len(unread), _CHUNK):
        batch = unread[offset:offset + _CHUNK]
        for identity, text in conn.execute('SELECT coverage_hash,description FROM name_coverage WHERE coverage_hash '
                                           f"IN ({','.join('?' for _ in batch)})", batch):
            try:
                descriptions[identity] = NameCoverage.decode(text, identity)
            except (ValueError, TypeError) as exc:
                raise MemoryStoreIntegrityError('stored name coverage is malformed') from exc


def _decode_rows(conn, rows, descriptions, files, result):
    _read_coverage(conn, {row[5] for row in rows if row[5] is not None}, descriptions)
    sets = match_set_paths(conn, {row[-1] for row in rows if row[-1] is not None}) if files else {}
    width = len(_HISTORY_COLUMNS)
    for row in rows:
        history = NameHistory(*row[3:3 + width], coverage=descriptions.get(row[5]))
        reason, sighting, outcome, run, release, match_set = row[3 + width:]
        result[row[0], row[1], row[2]][history.workspace_id] = RoundRow(
            history, outcome, reason=reason, sighting_round=sighting, unstable_run=run,
            files=sets.get(match_set, ()), release=release)


def _wanted_names(targets):
    wanted = ','.join('(?,?,?)' for _ in targets)
    values = tuple(part for t in targets for part in (t.record_id, t.assertion_id, t.key))
    return (f'WITH wanted(record_id,assertion_id,name_key) AS (VALUES {wanted}) ',
            ' FROM wanted w CROSS JOIN name_targets t USING(record_id,assertion_id,name_key) ', values)


def round_evidence(conn, round_id, targets, descriptions):
    """Read histories and results for exactly one batch of captured names, including a split assertion."""
    if round_id is None or not targets:
        return {}, {}
    source, joined, values = _wanted_names(targets)
    rows = conn.execute(
        source + f"SELECT t.record_id,t.assertion_id,t.name_key,{','.join('r.' + col for col in _ROW_COLUMNS)}"
        + joined + 'CROSS JOIN name_rows r ON r.target_id=t.target_id AND r.round_id=?', (*values, round_id)).fetchall()
    histories = defaultdict(dict)
    # Coverage descriptions can contain a workspace's entire ignore list. Reuse one across adjacent pages,
    # releasing descriptions once the page no longer refers to them.
    for digest in descriptions.keys() - {row[5] for row in rows}:
        del descriptions[digest]
    _decode_rows(conn, rows, descriptions, True, histories)
    results = {}
    for row in conn.execute(
            source + f"SELECT {','.join('t.' + col for col in _TARGET_COLUMNS.split(','))},"
            'n.state,n.since,n.disappearance,n.evidence_release' + joined
            + 'CROSS JOIN name_results n ON n.target_id=t.target_id AND n.round_id=?', (*values, round_id)):
        target = _target(row[:8])
        results[target.record_id, target.assertion_id, target.key] = NameResult(*row[8:])
    return histories, results


def check_staged_names(conn, before, round_id, live, checked, set_aside, headers):
    """Count missing evidence and matched identities for a page of independently captured, undropped names."""
    if not live:
        return 0, 0
    source, joined, values = _wanted_names(live)
    # Unstored names are still expected. Only a stored name with a written assertion header can satisfy a check.
    ids, admitted, eligible = [], set(), set()
    for tid, record, assertion, name in conn.execute(source + 'SELECT t.target_id,t.record_id,t.assertion_id,t.name_key'
                                                     + joined, values):
        ids.append(tid)
        if (record, assertion) in headers:
            admitted.add(tid)
        if (record, assertion, name) not in set_aside:
            eligible.add(tid)
    missing = len(live) + len(checked) * sum((t.record_id, t.assertion_id, t.key) not in set_aside for t in live)
    if not ids:
        return missing, 0
    within = f"IN ({','.join('?' for _ in ids)})"
    matched = sum(tid in admitted for tid, in conn.execute(
        f'SELECT target_id FROM name_results WHERE round_id=? AND target_id {within}', (round_id, *ids)))
    fresh = conn.execute(f'SELECT target_id,workspace_id,outcome FROM name_rows WHERE round_id=? AND target_id {within}',
                         (round_id, *ids))
    matched += sum(tid in admitted and tid in eligible and workspace in checked and outcome in FRESH_OUTCOMES
                   for tid, workspace, outcome in fresh)
    missing -= matched
    if before is not None:
        # A LEFT JOIN visits every predecessor row even when the staged writer omitted its counterpart.
        # SQLite's IS compares nullable columns for equality, including two absent values.
        same = ' AND '.join(f'p.{col} IS r.{col}' for col in _EVIDENCE_COLUMNS)
        kept = conn.execute(
            f'SELECT p.target_id,p.workspace_id,r.outcome,({same}) FROM name_rows p LEFT JOIN name_rows r '
            'ON r.round_id=? AND r.target_id=p.target_id AND r.workspace_id=p.workspace_id '
            f'WHERE p.round_id=? AND p.target_id {within}', (round_id, before, *ids))
        for tid, workspace, outcome, equal in kept:
            if tid in eligible and workspace in checked:
                continue
            found = tid in admitted and outcome is not None and outcome not in FRESH_OUTCOMES
            matched += found
            missing += not (found and equal)
    return missing, matched


def git_witnesses(conn, round_id, record_ids):
    if round_id is None:
        return
    for ids in _records(record_ids):
        yield from conn.execute(
            'SELECT t.record_id,t.assertion_id,t.name_key,r.workspace_id,r.git_witness FROM name_targets t '
            'CROSS JOIN name_rows r ON r.target_id=t.target_id AND r.round_id=? '
            f"WHERE t.record_id IN ({','.join('?' for _ in ids)}) AND r.git_witness IS NOT NULL", (round_id, *ids))


def round_rows(conn, round_id: int | None, record_ids, *, files: bool = False):
    """Every row the round keeps for these memories' names, by ``(record, assertion, name)`` then project;
    ``files`` reads each row's matched files too."""
    result = defaultdict(dict)
    if round_id is None:
        return {}
    descriptions = {}
    for batch in _records(record_ids):
        rows = conn.execute(
            f"SELECT t.record_id,t.assertion_id,t.name_key,{','.join('r.' + column for column in _ROW_COLUMNS)} "
            'FROM name_rows r JOIN name_targets t ON t.target_id=r.target_id WHERE r.round_id=? AND t.record_id IN '
            f"({','.join('?' for _ in batch)})", (round_id, *batch)).fetchall()
        _decode_rows(conn, rows, descriptions, files, result)
    return dict(result)


def match_set_paths(conn, identities) -> dict[str, tuple[str, ...]]:
    result = defaultdict(list)
    ordered = tuple(identities)
    for offset in range(0, len(ordered), _CHUNK):
        batch = ordered[offset:offset + _CHUNK]
        for identity, path in conn.execute('SELECT match_set,path FROM name_match_sets WHERE match_set IN '
                                           f"({','.join('?' for _ in batch)}) ORDER BY match_set,path", batch):
            result[identity].append(path)
    return {identity: tuple(paths) for identity, paths in result.items()}


def alias_pairs(conn, alias_map: str):
    """Stream the listing in digest order within the caller's read snapshot."""
    with closing(conn.execute('SELECT logical,physical FROM name_alias_maps WHERE alias_map=? ORDER BY logical',
                              (alias_map,))) as rows:
        yield from rows


def flag_candidates(conn, round_id: int | None) -> list[str]:
    """The memories the round found a name gone from every project for; each flagged memory is among them."""
    if round_id is None:
        return []
    return [row[0] for row in conn.execute(
        "SELECT DISTINCT t.record_id FROM name_results n JOIN name_targets t ON t.target_id=n.target_id "
        "WHERE n.round_id=? AND n.state='gone' ORDER BY t.record_id", (round_id,))]


def floors(conn, round_id: int | None) -> dict[str, float]:
    """Each project's latest check finish on the round's rows."""
    if round_id is None:
        return {}
    return dict(conn.execute('SELECT workspace_id,max(checked_finish) FROM name_rows WHERE round_id=? '
                             'GROUP BY workspace_id', (round_id,)).fetchall())


# ----------------------------------------------------------------------------------------------------------------
# Acknowledgments and erasure, live across rounds


def reviews(conn, record_ids) -> dict[tuple[str, str, str], NameReview]:
    """Current acknowledgments, keyed by record, assertion and name."""
    result = {}
    for batch in _records(record_ids):
        for row in conn.execute('SELECT record_id,assertion_id,name_key,disappearance,reason,reviewed_at,client,model '
                                f"FROM name_reviews WHERE record_id IN ({','.join('?' for _ in batch)})", batch):
            result[(row[0], row[1], row[2])] = NameReview(*row[3:])
    return result


def changed_disappearances(conn, record_id: str, assertion_id: str, seen: dict[str, str]) -> tuple[str, ...]:
    """The names of ``seen``, by name key, whose disappearance in the published check is no longer the one
    ``seen`` gives: the name returned, and perhaps went again, since it was read."""
    current = dict(conn.execute(
        'SELECT t.name_key,n.disappearance FROM name_results n JOIN name_targets t ON t.target_id=n.target_id '
        'WHERE n.round_id=? AND t.record_id=? AND t.assertion_id=?', (published_round(conn), record_id, assertion_id)))
    return tuple(sorted(key for key, disappearance in seen.items() if current.get(key) != disappearance))


def record_reviews(conn, record_id: str, assertion_id: str, entries: dict[str, NameReview]) -> int:
    """Store acknowledgments for one assertion's names, replacing earlier ones."""
    for name_key, review in entries.items():
        conn.execute('INSERT INTO name_reviews VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(record_id,assertion_id,name_key) '
                     'DO UPDATE SET disappearance=excluded.disappearance,reason=excluded.reason,'
                     'reviewed_at=excluded.reviewed_at,client=excluded.client,model=excluded.model',
                     (record_id, assertion_id, name_key, review.disappearance, review.reason, review.reviewed_at,
                      review.client, review.model))
    if entries:
        _set_number(conn, _REVIEW_KEY, review_revision(conn) + 1)
    return len(entries)


def withdraw_reviews(conn, record_id: str, assertion_id: str, name_keys) -> int:
    """Remove acknowledgments, so those disappearances flag the memory again."""
    changed = sum(conn.execute('DELETE FROM name_reviews WHERE record_id=? AND assertion_id=? AND name_key=?',
                               (record_id, assertion_id, key)).rowcount for key in dict.fromkeys(name_keys))
    if changed:
        _set_number(conn, _REVIEW_KEY, review_revision(conn) + 1)
    return changed


def remove_records(conn, record_ids, *, erased: bool) -> None:
    """Remove these memories' names, with their rows, results, assertions and acknowledgments, from every round.

    A round staging stops, to run again, when this removes anything it may have staged, and always for an
    erasure: the round captured those memories and can write nothing about an erased one.
    """
    for batch in _records(record_ids):
        marks = ','.join('?' for _ in batch)
        targets = f'SELECT target_id FROM name_targets WHERE record_id IN ({marks})'
        changed = 0
        for table in ('name_rows', 'name_results'):
            changed += conn.execute(f'DELETE FROM {table} WHERE target_id IN ({targets})', batch).rowcount
        for table in ('name_targets', 'name_round_assertions', 'name_round_dropped', 'name_reviews'):
            changed += conn.execute(f'DELETE FROM {table} WHERE record_id IN ({marks})', batch).rowcount
        if changed:
            _set_number(conn, _REVIEW_KEY, review_revision(conn) + 1)
        if changed or erased:
            _set_number(conn, _REMOVAL_KEY, removal_revision(conn) + 1)


def replace_body(conn, record) -> None:
    """A rewritten body cannot keep the names its old text held. One that held none, as an imported memory's
    never does, leaves a staging round alone: if the round captured it, it drops the changed text."""
    row = conn.execute('SELECT incarnation_id,content FROM records WHERE id=?', (record.id,)).fetchone()
    if row is not None and (row[0] != record.incarnation_id or row[1] != record.content):
        remove_records(conn, (record.id,), erased=False)
