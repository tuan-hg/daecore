"""Long sections keep separate parents and all their passage positions through an edit and a rebuild."""
from contextlib import closing

import pytest

from daecore.storage.index import connections
from tests._helpers.watching import apply_file_turn
from tests.indexing.test_ledger_candidate import _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


def test_repeated_overflow_sections_retain_every_position_on_edit_and_rebuild(tmp_path):
    # A native document keeps the parser path and its parent rows; text formats are packed and write none. The
    # document's reader numbers its sections, so two equal headings still give two section paths.
    work = _Workspaces(tmp_path, {'ws-a': {'guide.html': b'<html><body><p>Before</p></body></html>'}})
    section = b'<h2>Details</h2><p>' + b'each position matters ' * 110 + b'</p>'
    work.write('ws-a', 'guide.html', b'<html><body>' + section * 2 + b'</body></html>')
    cfg = work.workspace('ws-a').config
    apply_file_turn(cfg, work.roots['ws-a'] / 'docs/guide.html')

    def rows():
        with closing(connections.open_db_readonly(work.served_path())) as conn:
            parents = list(map(tuple, conn.execute('SELECT id, content_ref FROM chunk_parents ORDER BY id')))
            children = list(map(tuple, conn.execute('SELECT id, parent_id, passage_ordinal, passage_count FROM chunks '
                                                     'ORDER BY parent_id, passage_ordinal')))
        return parents, children

    parents, children = rows()
    assert len(parents) == 2 and parents[0][0] != parents[1][0]
    assert len({child[0] for child in children}) == len(children)
    for parent, _ in parents:
        group = [child for child in children if child[1] == parent]
        assert len(group) > 1
        assert [(c[2], c[3]) for c in group] == [(i, len(group)) for i in range(len(group))]
    work.full_build(cold=True)
    assert rows() == (parents, children)
