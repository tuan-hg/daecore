"""Performance state yields to lane degradation, pressure and concurrent loads."""
import subprocess
import sys
from hashlib import sha256

import pytest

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


@pytest.mark.parametrize('logical,expected', [(4, 1), (16, 4)])
def test_thread_probe_failure_uses_a_conservative_logical_estimate(monkeypatch, logical, expected):
    monkeypatch.setenv('DAECORE_SEARCH_THREADS', '0')
    # The process owns one topology reading. Exercise its public entry in a
    # fresh interpreter instead of resetting the private cache from a test.
    script = (
        'import os, psutil\n'
        'from daecore.retrieval import dense\n'
        'def unavailable(**kwargs):\n'
        '    raise OSError("topology unavailable")\n'
        'psutil.cpu_count = unavailable\n'
        f'os.cpu_count = lambda: {logical}\n'
        'print(dense.sweep_threads())\n'
    )
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) == expected
