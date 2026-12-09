"""Stored source decisions remain readable independently of changes in the workspace."""
from contextlib import closing

import pytest

from daecore.status.sources import build_sources_snapshot
from daecore.storage.index import connections, file_ledger
from tests.indexing.test_ledger_candidate import _note, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


def test_sources_all_reads_the_stored_files_without_listing_the_workspace(tmp_path, monkeypatch):
    from daecore import filesystem_walk

    work = _Workspaces(tmp_path, {'ws-a': {'before.md': _note('Before')}})
    work.write('ws-a', 'after.md', _note('After'))
    (work.roots['ws-a'] / 'docs/before.md').unlink()
    monkeypatch.setattr(filesystem_walk, 'walk_shared', lambda *args, **kw: pytest.fail('sources walked the root'))
    row, = [r for r in build_sources_snapshot(workspace='ws-a', include_all=True)['sources'] if r['workspace_id'] == 'ws-a']
    assert row['decisions_error'] is None
    assert row['searchable_files'] == 1
    entry, = row['decisions']['entries']
    assert entry['source_path'] == 'docs/before.md'


def test_a_workspace_without_a_record_reports_its_missing_decisions(tmp_path):
    work = _Workspaces(tmp_path, {'ws-a': {'before.md': _note('Before')}})
    work.add('ws-b', {'other.md': _note('Other')})
    snapshot = build_sources_snapshot()
    rows = {r['workspace_id']: r for r in snapshot['sources'] if r['kind'] == 'corpus'}
    assert rows['ws-b']['decisions'] is None
    assert rows['ws-b']['decisions_error'] == 'no file scan has been recorded for this workspace'
    assert rows['ws-a']['decisions_error'] is None
    with closing(connections.open_db_readonly(work.served_path())) as conn:
        assert file_ledger.read_workspace(conn, 'ws-b') is None
