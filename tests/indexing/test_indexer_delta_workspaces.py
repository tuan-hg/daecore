"""A served edit has one workspace, including when another workspace has exactly the same relative file."""
from contextlib import closing
from dataclasses import replace

import pytest

from daecore.storage.index import connections, file_ledger
from tests._helpers.watching import apply_file_turn
from tests.indexing.test_ledger_candidate import _note, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


@pytest.mark.parametrize('change', ['edit', 'delete', 'unscoped-delete'])
def test_a_file_turn_changes_only_the_registered_owner(tmp_path, change):
    work = _Workspaces(tmp_path, {ws: {'note.md': _note(ws), 'keep.md': _note('Keep')} for ws in ('ws-a', 'ws-b')})
    cfg = work.workspace('ws-a').config
    path = work.roots['ws-a'] / 'docs/note.md'

    def stored(ws):
        with closing(connections.open_db_readonly(work.served_path())) as conn:
            return (file_ledger.read_file(conn, ws, 'docs/note.md'), list(map(tuple, conn.execute(
                "SELECT id, content_ref FROM chunks WHERE workspace_id=? AND source_path='docs/note.md' ORDER BY id",
                (ws,)))))

    before = stored('ws-a')
    neighbor = stored('ws-b')
    assert len(before[1]) == len(neighbor[1]) == 1
    if change == 'edit':
        work.write('ws-a', 'note.md', _note('Edited'))
    else:
        path.unlink()
    if change == 'unscoped-delete':
        assert apply_file_turn(replace(cfg, workspace_id=None), path) == 'deferred'
        assert stored('ws-a') == before
    else:
        apply_file_turn(cfg, path)
        if change == 'delete':
            assert stored('ws-a') == (None, [])
        else:
            row, passages = stored('ws-a')
            assert len(passages) == 1 and passages != before[1]
            assert row.verdict_fingerprint != before[0].verdict_fingerprint
    assert stored('ws-b') == neighbor
