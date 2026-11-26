"""Source decisions are metadata, keyed by workspace and source path."""
from __future__ import annotations

from contextlib import closing

from daecore.storage.index import chunk_projection, connections, file_ledger


def test_file_decisions_hold_no_source_body_and_a_path_read_uses_both_key_columns(tmp_path):
    with closing(connections.open_db(tmp_path / 'index.db')) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        file_ledger.write_files(conn, [
            file_ledger.LedgerFile(ws, 'a.md', 'discovered') for ws in ('ws-first', 'ws-second')
        ])
        conn.commit()
        traced = []
        conn.set_trace_callback(traced.append)
        try:
            row = file_ledger.read_file(conn, 'ws-second', 'a.md')
        finally:
            conn.set_trace_callback(None)
        assert row.workspace_id == 'ws-second' and row.source_path == 'a.md'
        query, = [statement for statement in traced if 'SELECT' in statement.upper()]
        plan = ' '.join(str(item[3]) for item in conn.execute('EXPLAIN QUERY PLAN ' + query))
        assert 'SEARCH' in plan and 'workspace_id=? AND source_path=?' in plan
        fields = {item[1] for item in conn.execute('PRAGMA table_info(ledger_files)')}
        assert {'stored_fingerprint', 'verdict_fingerprint', 'attempt_fingerprint'} <= fields
        assert fields.isdisjoint({'body', 'content', 'raw_bytes', 'text', 'embedding'})
