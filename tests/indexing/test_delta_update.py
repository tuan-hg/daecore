"""Edits to metadata refresh existing passage rows without changing their identity."""
from contextlib import closing

import pytest

from daecore.storage.index import connections, file_ledger
from tests._helpers.watching import apply_file_turn
from tests.indexing.test_ledger_candidate import _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')


@pytest.mark.parametrize('date', ['2024-01-01', '2026-05-31'], ids=['identical', 'frontmatter-only'])
def test_a_served_edit_keeps_a_passages_identity_and_uses_the_current_frontmatter_date(tmp_path, date):
    def document(date):
        return f'---\ndate: {date}\n---\n\n# Guide\n\n## Note\n\nThe same note remains after the date changes.\n'.encode()

    def passage():
        with closing(connections.open_db_readonly(work.served_path())) as conn:
            row, = conn.execute("SELECT id, corpus_date, corpus_state FROM chunks WHERE section_path='Guide > Note'")
            return tuple(row), file_ledger.read_file(conn, 'ws-a', 'docs/note.md').verdict_fingerprint

    work = _Workspaces(tmp_path, {'ws-a': {'note.md': document('2024-01-01')}})
    before, old_digest = passage()
    assert before[1:] == ('2024-01-01', 'live')
    work.write('ws-a', 'note.md', document(date))
    apply_file_turn(work.workspace('ws-a').config, work.roots['ws-a'] / 'docs/note.md')
    after, digest = passage()
    assert after == (before[0], date, 'live')
    assert (digest == old_digest) == (date == '2024-01-01')
