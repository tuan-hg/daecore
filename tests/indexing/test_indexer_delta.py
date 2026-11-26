"""A foreground turn commits the current file and leaves its neighbors alone."""
from contextlib import closing
from hashlib import sha256

import pytest

from daecore.storage.index import connections, file_ledger
from tests._helpers.watching import apply_file_turn
from tests.indexing.test_ledger_candidate import _note, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


@pytest.mark.parametrize('edit', ['create', 'edit', 'delete', 'unchanged', 'malformed', 'off-source'])
def test_served_file_turn_records_exactly_what_is_searchable(tmp_path, edit):
    work = _Workspaces(tmp_path, {'ws-a': {'keep.md': _note('Keep'), 'old.md': _note('Old')}})
    key = {'create': 'docs/new.md', 'malformed': 'docs/broken.json', 'off-source': 'unknown.xyz'}.get(edit, 'docs/old.md')
    path = work.roots['ws-a'] / key
    cfg = work.workspace('ws-a').config

    def stored(key):
        with closing(connections.open_db_readonly(work.served_path())) as conn:
            row = file_ledger.read_file(conn, 'ws-a', key)
            ids = tuple(r[0] for r in conn.execute('SELECT id FROM chunks WHERE workspace_id=? AND source_path=?',
                                                   ('ws-a', key)))
            return row, ids

    neighbor = stored('docs/keep.md')
    old, before = stored(key)
    if edit == 'delete':
        path.unlink()
    elif edit != 'unchanged':
        path.write_bytes(b'{"records": [invalid' if edit == 'malformed' else _note('Replacement'))
    apply_file_turn(cfg, path)
    row, after = stored(key)
    assert stored('docs/keep.md') == neighbor
    if edit in {'create', 'edit', 'unchanged'}:
        assert row.verdict == 'indexed' and row.verdict_fingerprint == sha256(path.read_bytes()).hexdigest()
        assert len(after) == row.passage_count == 1
        assert (before == after) == (edit == 'unchanged')
    elif edit == 'malformed':
        assert row.verdict == 'left_out' and row.reason == 'malformed'
        assert not after
    else:
        assert (row, after) == (None, ())


def test_repeated_atoms_keep_distinct_passage_ids_on_a_turn_and_a_cold_refresh(tmp_path):
    work = _Workspaces(tmp_path, {'ws-a': {'notes.md': _note('Original')}})
    atom = b'## Repeated\n\nA repeated heading and body, in two positions in the document.\n\n'
    work.write('ws-a', 'notes.md', atom * 2)
    cfg = work.workspace('ws-a').config
    apply_file_turn(cfg, work.roots['ws-a'] / 'docs/notes.md')

    def positions():
        with closing(connections.open_db_readonly(work.served_path())) as conn:
            return list(map(tuple, conn.execute('SELECT id, atom_identity, content_ref FROM chunks ORDER BY id')))

    before = positions()
    assert len(before) == len({r[0] for r in before}) == 2
    work.full_build(cold=True)
    assert positions() == before
