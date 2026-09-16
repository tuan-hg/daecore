"""Performance state yields to lane degradation, pressure and concurrent loads."""
from hashlib import sha256

from tests.retrieval.test_dense_codes import _put


def test_hydration_uses_the_digest_covering_index(native_text_searcher):
    searcher = native_text_searcher
    atom = _put(searcher, 'covered.md', 'covering identity read')
    statements = []
    searcher.conn.set_trace_callback(statements.append)
    try:
        rows = searcher._fetch_rows([atom])
    finally:
        searcher.conn.set_trace_callback(None)
    assert rows[0]['content'] == 'covering identity read'
    query = next(sql for sql in statements if sql.startswith('SELECT atom_id,'))
    plan = [row[3] for row in searcher.conn.execute('EXPLAIN QUERY PLAN ' + query)]
    assert any('COVERING INDEX search_atom_hash_lookup' in step for step in plan), plan
    assert rows[0]['text_sha256'] == sha256(rows[0]['content'].encode()).hexdigest()
