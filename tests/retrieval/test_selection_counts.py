"""Occurrence counts share ranking's compact, transactionally maintained records."""
from daecore.retrieval.selection import ChunkSelection
from tests.retrieval.test_unique_text_ranking import _put


def test_counts_follow_duplicates_sealing_and_deletion_without_reading_bodies(native_text_searcher):
    searcher = native_text_searcher
    first = _put(searcher, 'a.md', 'identical text', workspace='a')
    _put(searcher, 'copy.md', 'identical text', workspace='a')
    _put(searcher, 'b.md', 'other text', workspace='b')
    selected = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    sealed = ChunkSelection.corpus(state='sealed') & ChunkSelection.workspaces(('a',))
    assert selected.count(searcher.conn) == 2  # occurrences, not unique texts
    searcher.conn.execute("UPDATE chunks SET corpus_state='sealed', corpus_state_reason='superseded' WHERE rowid=?", (first,))
    searcher.conn.commit()
    statements = []
    searcher.conn.set_trace_callback(statements.append)
    try:
        assert selected.count(searcher.conn) == 1 and selected.exists(searcher.conn)
        assert sealed.count(searcher.conn) == 1 and sealed.exists(searcher.conn)
    finally:
        searcher.conn.set_trace_callback(None)
    # The view declares a body lookup, but SQLite must eliminate it from these
    # metadata-only reads. An authorizer would see even eliminated expressions.
    assert len(statements) == 4
    for statement in statements:
        plan = ' '.join(row[3] for row in searcher.conn.execute('EXPLAIN QUERY PLAN ' + statement))
        assert 'chunks' not in plan and 'search_atoms' not in plan
    searcher.conn.execute('DELETE FROM chunks WHERE rowid=?', (first,))
    searcher.conn.commit()
    assert sealed.count(searcher.conn) == 0 and not sealed.exists(searcher.conn)
