"""Stored file decisions identify the bytes read, including files producing no passages."""
from contextlib import closing
from hashlib import sha256

import pytest

from daecore.storage.index import connections, file_ledger
from tests.indexing.test_ledger_candidate import _note, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


def test_each_read_keeps_its_own_fingerprint_owner_and_stored_passage_count(tmp_path):
    contents = {'good.md': _note('Good'), 'blank.txt': b'   \n\n', 'bad.json': b'[{not JSON!]'}
    work = _Workspaces(tmp_path, {'ws-a': contents})
    with closing(connections.open_db_readonly(work.served_path())) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
        assert set(rows) == {f'docs/{name}' for name in contents}
        for name, data in contents.items():
            key = 'docs/' + name
            row = rows[key]
            assert (row.lane, row.source_name) == ('declared', 'docs')
            assert row.verdict_fingerprint == sha256(data).hexdigest()
            count = conn.execute('SELECT COUNT(DISTINCT id) FROM chunks WHERE source_path=?', (key,)).fetchone()[0]
            assert count == (row.passage_count or 0)
            assert (count > 0) == (name == 'good.md')
            if count == 0:
                assert row.verdict == 'left_out'
