"""Check staged name evidence against the capture and the preceding round."""
from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

from daecore.memory.canonical._name_history import _EVIDENCE_COLUMNS, _wanted_names
from daecore.memory.code_references.decisions import FRESH_OUTCOMES, UNSTABLE_LIMIT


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


class _StagedPage(NamedTuple):
    ids: list[int]
    admitted: set[int]
    eligible: set[int]
    checked: set[str]

    @property
    def within(self):
        return f"IN ({','.join('?' for _ in self.ids)})"

    def matches(self, conn, round_id):
        matched = sum(tid in self.admitted for tid, in conn.execute(
            f'SELECT target_id FROM name_results WHERE round_id=? AND target_id {self.within}', (round_id, *self.ids)))
        fresh = conn.execute(
            f'SELECT target_id,workspace_id,outcome FROM name_rows WHERE round_id=? AND target_id {self.within}',
            (round_id, *self.ids))
        return matched + sum(tid in self.admitted and tid in self.eligible and workspace in self.checked
                             and outcome in FRESH_OUTCOMES for tid, workspace, outcome in fresh)

    def carried(self, conn, before, round_id):
        """Count evidence omitted or changed even when the writer skipped a predecessor row."""
        missing = matched = 0
        # SQLite's IS compares nullable columns for equality, including two absent values.
        same = ' AND '.join(f'p.{col} IS r.{col}' for col in _EVIDENCE_COLUMNS)
        kept = conn.execute(
            f'SELECT p.target_id,p.workspace_id,r.outcome,({same}) FROM name_rows p LEFT JOIN name_rows r '
            'ON r.round_id=? AND r.target_id=p.target_id AND r.workspace_id=p.workspace_id '
            f'WHERE p.round_id=? AND p.target_id {self.within}', (round_id, before, *self.ids))
        for tid, workspace, outcome, equal in kept:
            if tid in self.eligible and workspace in self.checked:
                continue
            found = tid in self.admitted and outcome is not None and outcome not in FRESH_OUTCOMES
            matched += found
            missing += not (found and equal)
        return missing, matched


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
    page = _StagedPage(ids, admitted, eligible, checked)
    matched = page.matches(conn, round_id)
    if before is None:
        return missing - matched, matched
    absent, carried = page.carried(conn, before, round_id)
    return missing - matched + absent, matched + carried
