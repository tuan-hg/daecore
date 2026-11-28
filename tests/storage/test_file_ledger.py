"""The file ledger's table refuses rows that contradict themselves, and clears per workspace."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from daecore.storage.index import chunk_projection, connections, file_ledger
from daecore.storage.index.file_ledger import LedgerFile, LedgerWorkspace

_INDEXED = LedgerFile(
    'ws-a', 'docs/guide.md', 'declared', 'docs', stored_fingerprint='a' * 64, stored_reader='reader',
    stored_lane='declared', stored_source_name='docs', stored_parser_options='{}', passage_count=2,
    verdict='indexed', reason='parsed', detail='parsed', verdict_fingerprint='a' * 64, verdict_reader='reader',
)


@pytest.fixture
def conn(tmp_path):
    conn = connections.open_db(tmp_path / 'index.db', encryption_key=b'r' * 32)
    chunk_projection.init_schema(conn, embed_dim=3)
    yield conn
    conn.close()


def test_a_fresh_index_has_the_ledger_tables_this_runtime_expects(conn):
    assert file_ledger.file_ledger_faults(conn) == []
    conn.execute("INSERT INTO ledger_workspaces(workspace_id, ignore_files, walk_complete) VALUES('ws-a', '[]', 1)")
    empty = file_ledger.read_workspace(conn, 'ws-a').unlisted_folders
    assert empty == LedgerWorkspace('ws-a', None, '[]', True).unlisted_folders
    assert json.loads(empty) == dict(since={}, inaccessible=[], unresolved=[], selected_paths={})


def test_a_folder_reports_the_same_time_when_its_membership_protection_differs(conn):
    workspace = LedgerWorkspace('ws-a', 'c' * 64, '[]', False)
    failed = file_ledger.ListingHistory({'since': '2026-11-24T00:00:00Z'}, frozenset({'since'}), frozenset())
    signatures = set()
    held = replace(failed, inaccessible=frozenset(), unresolved=frozenset({'guide.md'}))
    for listing in (failed, replace(failed, inaccessible=frozenset()), held,
                    replace(held, selected_paths={'guide.md': 'old/alias.md'})):
        file_ledger.write_workspace(conn, replace(workspace, unlisted_folders=listing.dump()))
        assert set(json.loads(listing.dump())) == {'since', 'inaccessible', 'unresolved', 'selected_paths'}
        assert file_ledger.read_workspace(conn, 'ws-a').listing == listing
        signatures.add(tuple(file_ledger.membership(conn, 'ws-a')))
        assert file_ledger.folder_decisions(conn, ('ws-a',), overdue_before='2026-11-25T00:00:00Z') == [
            dict(kind='folder', source_path='since', since='2026-11-24T00:00:00Z', needs_attention=True)]
    assert len(signatures) == 4


def test_file_decisions_use_the_callers_fixable_reasons_and_strict_cutoff(conn):
    queued = '2026-01-01T00:00:00Z'
    file_ledger.write_files(conn, [
        LedgerFile('ws-a', 'new.md', 'discovered', pending='read', queued_at=queued),
        LedgerFile('ws-a', 'refused.md', 'discovered', verdict='left_out', verdict_reader='reader', reason='custom'),
    ])

    def warnings(reasons, cutoff):
        rows = file_ledger.file_decisions(conn, 'ws-a', source_path=None, attention_limit=None,
                                          fixable_reasons=reasons, overdue_before=cutoff)
        return [row['source_path'] for row in rows if row['needs_attention']]

    assert warnings(('custom',), queued) == ['refused.md']
    assert warnings((), '2026-01-01T00:00:01Z') == ['new.md']


def test_an_index_without_the_ledger_is_refused_and_not_repaired(conn):
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.profiles import (
        EmbeddingCompatibilityEvidence,
        check_version_drift,
        verify_schema,
    )

    conn.execute('DROP TABLE ledger_files')
    conn.commit()
    with pytest.raises(SchemaMismatchError):
        chunk_projection.init_schema(conn, embed_dim=3)
    with pytest.raises(SchemaMismatchError, match='ledger_files'):
        verify_schema(conn, embed_dim=3)
    drift = check_version_drift(conn, embed_dim=3, compatibility=EmbeddingCompatibilityEvidence('test', None, None,
                                                                                               None, {}))
    assert 'ledger_files' in drift.message
    # The table's index went with it.
    assert file_ledger.file_ledger_faults(conn) == ['ledger_files', 'ledger_files_pending']


@pytest.mark.parametrize('row', [
    replace(_INDEXED, source_name=None),
    replace(_INDEXED, lane='discovered'),
    replace(_INDEXED, verdict_fingerprint='b' * 64),
    replace(_INDEXED, verdict='left_out'),
    replace(_INDEXED, passage_count=None),
    replace(_INDEXED, verdict_reader=None),
    replace(_INDEXED, verdict=None, reason=None, detail=None, verdict_fingerprint=None, verdict_reader=None),
    replace(_INDEXED, stored_fingerprint='not a digest', verdict_fingerprint='not a digest'),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', attempt_cause='input_unreadable'),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', verdict='left_out'),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', attempt_fingerprint='a' * 64),
    replace(_INDEXED, verdict_size=10),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', verdict_size=10, verdict_mtime_ns=1, verdict_at='2026-11-24'),
    replace(_INDEXED, recheck=True),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', attempt_crashes=1),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', next_attempt_at='2026-11-25'),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', observed_size=10, observed_at='2026-11-24'),
    replace(_INDEXED, observed_size=10, observed_mtime_ns=1, observed_at='2026-11-24', observed_locality='cloud'),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', selected_as='new.md'),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', queued_at='2026-11-24'),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', pending='read'),
    LedgerFile('ws-a', 'docs/new.md', 'discovered', queued_at='2026-11-24', pending='later'),
], ids=['declared without a name', 'discovered with a name', 'verdict on other bytes', 'left out with passages',
        'passages without a count', 'verdict without a reader', 'passages without a verdict', 'not a digest',
        'half an attempt', 'verdict without a reason', 'attempt fields without an attempt', 'half a verdict stamp',
        'a stamp without a verdict', 'a recheck mark without a stamp', 'crashes without an attempt',
        'a next attempt without an attempt', 'half an observation', 'an unknown locality',
        'a discovered file with a declared path', 'waiting for nothing', 'owed without waiting',
        'owed something unknown'])
def test_a_row_that_contradicts_itself_is_refused(conn, row):
    from daecore_core import sqlcipher

    with pytest.raises(sqlcipher.IntegrityError):
        file_ledger.write_files(conn, [row])


def test_stamps_observations_and_owed_work_read_back_as_written(conn):
    from daecore_core import sqlcipher

    stamped = replace(
        _INDEXED, verdict_size=10, verdict_mtime_ns=1_700_000_000_000_000_000, verdict_identity='a:1',
        verdict_at='2026-11-24T00:00:00Z', recheck=True, observed_size=10, observed_mtime_ns=1_700_000_000_000_000_000,
        observed_identity='a:1', observed_locality='local', observed_at='2026-11-24T00:00:00Z', queued_at='2026-11-24',
        selected_as='linked/guide.md', pending='read',
    )
    failing = LedgerFile('ws-a', 'notes/locked.md', 'discovered', attempt_cause='sharing_violation',
                         attempt_count=2, attempted_at='2026-11-24', attempt_crashes=1, next_attempt_at='2026-11-25')
    file_ledger.write_files(conn, [stamped, failing])
    assert file_ledger.read_files(conn, 'ws-a') == {'docs/guide.md': stamped, 'notes/locked.md': failing}
    owed = LedgerWorkspace('ws-a', 'c' * 64, '[]', True, pruned_folders='["build"]',
                           unlisted_folders=file_ledger.ListingHistory({'locked': '2026-11-24'}, frozenset({'locked'}),
                                                                       frozenset()).dump(), last_sweep_at='2026-11-24',
                           sweep_requested=3, sweep_covered=1, sweep_owed_since='2026-11-24',
                           sweep_owed_reason='overflow', policy_owed='d' * 64, membership_epoch=5)
    file_ledger.write_workspace(conn, owed)
    assert file_ledger.read_workspace(conn, 'ws-a') == owed
    # A cause without its time, an answered request still owed, an owed one without a cause, more answered than
    # asked, or a negative epoch is refused.
    for broken in (replace(owed, sweep_owed_reason=None), replace(owed, sweep_covered=3),
                   replace(owed, sweep_owed_since=None, sweep_owed_reason=None), replace(owed, sweep_covered=4),
                   replace(owed, membership_epoch=-1)):
        with pytest.raises(sqlcipher.IntegrityError):
            file_ledger.write_workspace(conn, broken)


def test_each_mark_is_counted_and_a_cleared_one_is_not(conn):
    file_ledger.write_files(conn, [LedgerFile('ws-a', 'docs/new.md', 'discovered')])
    file_ledger.mark(conn, 'ws-a', {'docs/new.md': 'read'}, '2026-11-24')
    file_ledger.mark(conn, 'ws-a', {'docs/new.md': 'withdraw'}, '2026-11-25')
    marked = file_ledger.read_file(conn, 'ws-a', 'docs/new.md')
    file_ledger.mark(conn, 'ws-a', {'docs/new.md': None}, '2026-11-26')
    cleared = file_ledger.read_file(conn, 'ws-a', 'docs/new.md')

    # The file keeps the time it began waiting while it waits.
    assert (marked.pending, marked.queued_at, marked.mark_count) == ('withdraw', '2026-11-24', 2)
    assert (cleared.pending, cleared.queued_at, cleared.mark_count) == (None, None, 2)


def test_a_files_turn_comes_when_its_read_has_waited_out_any_retry_or_its_loss_is_proven(conn):
    def owed(key: str, pending: str | None, retry: str | None = None) -> LedgerFile:
        attempt = {'attempt_cause': 'sharing_violation', 'attempt_count': 1, 'attempted_at': '2026-11-25T00:00:00Z',
                   'next_attempt_at': retry} if retry else {}
        return LedgerFile('ws-a', key, 'discovered', queued_at='2026-11-24T00:00:00Z' if pending else None,
                          pending=pending, **attempt)

    rows = [owed('a/gone.md', 'withdraw', '2026-11-25T00:15:00Z'), owed('b/read.md', 'read'),
            owed('c/waiting.md', 'read', '2026-11-25T00:15:00Z'), owed('d/waited.md', 'read', '2026-11-25T00:05:00Z'),
            owed('e/confirm.md', 'confirm'), owed('f/held.md', 'held'), owed('g/settled.md', None),
            replace(owed('a/other.md', 'read'), workspace_id='ws-b')]
    file_ledger.write_files(conn, rows[::-1])

    due = list(file_ledger.due_files(conn, 'ws-a', '2026-11-25T00:10:00Z'))
    assert [key for page in due for key in page] == ['a/gone.md', 'b/read.md', 'd/waited.md']


def test_turns_read_later_pages_before_a_withdrawal_and_recheck_it_when_they_return(conn):
    now = '2026-11-25T00:10:00Z'
    reads = [f'docs/{i:03}.md' for i in range(80)]
    losses = ['a/removed.md', 'b/restored.md']
    file_ledger.write_files(conn, [LedgerFile('ws-a', key, 'discovered', queued_at=now, pending=mark)
                                   for keys, mark in ((losses, 'withdraw'), (reads, 'read')) for key in keys])

    pages, visited = file_ledger.TurnPages(), []
    while pages.after is not None:
        keys = pages.next_page(conn, 'ws-a', now) or []
        visited.extend(keys)
        if reads[-1] in keys:
            file_ledger.mark(conn, 'ws-a', {losses[1]: None}, now)
    assert visited == [*reads, losses[0]]


def test_each_due_page_seeks_past_the_last_examined_key_and_bounds_the_database_read(conn):
    now = '2026-11-25T00:10:00Z'
    keys = [f'docs/{i:04}.md' for i in range(135)]
    # At least two full pages of failed reads are still waiting.
    rows = []
    for i, key in enumerate(keys):
        row = LedgerFile('ws-a', key, 'discovered', pending='read', queued_at=now)
        if i < 64:
            row = replace(row, attempt_cause='sharing_violation', attempt_count=1, attempted_at=now,
                          next_attempt_at='2026-11-25T01:00:00Z')
        rows.append(row)
    file_ledger.write_files(conn, reversed(rows))
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        examined = 0
        for page in file_ledger.due_files(conn, 'ws-a', now):
            (query,) = statements
            conn.set_trace_callback(None)
            # Execute the traced SQL independently: slicing an unbounded result in Python would fail here.
            scanned = [row[0] for row in conn.execute(query)]
            assert 0 < len(scanned) <= 32
            assert scanned == keys[examined:examined + len(scanned)]
            examined += len(scanned)
            plan = [row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + query)]
            assert plan == ['SEARCH ledger_files USING INDEX ledger_files_pending (workspace_id=? AND source_path>?)']
            assert page == [key for key in scanned if key >= keys[64]]
            statements.clear()
            conn.set_trace_callback(statements.append)
        assert examined == len(keys)
    finally:
        conn.set_trace_callback(None)


def test_clearing_a_workspace_leaves_the_others(conn):
    other = replace(_INDEXED, workspace_id='ws-b')
    pending = LedgerFile('ws-a', 'notes/new.md', 'discovered')
    file_ledger.write_files(conn, [_INDEXED, other, pending])
    file_ledger.write_workspace(conn, LedgerWorkspace('ws-a', 'c' * 64, '[]', True))
    file_ledger.write_workspace(conn, LedgerWorkspace('ws-b', 'c' * 64, '[]', True))
    assert file_ledger.read_files(conn, 'ws-a') == {'docs/guide.md': _INDEXED, 'notes/new.md': pending}

    file_ledger.clear_workspace(conn, 'ws-a')
    assert file_ledger.read_files(conn, 'ws-a') == {} and file_ledger.read_workspace(conn, 'ws-a') is None
    assert file_ledger.read_files(conn, 'ws-b') == {'docs/guide.md': other}
    assert file_ledger.read_workspace(conn, 'ws-b') == LedgerWorkspace('ws-b', 'c' * 64, '[]', True)


def test_deleting_a_path_leaves_the_same_path_in_another_workspace(conn):
    other = replace(_INDEXED, workspace_id='ws-b')
    file_ledger.write_files(conn, [_INDEXED, other])
    file_ledger.delete_file(conn, 'ws-a', 'docs/guide.md')
    assert file_ledger.read_files(conn, 'ws-a') == {}
    assert file_ledger.read_files(conn, 'ws-b') == {'docs/guide.md': other}
