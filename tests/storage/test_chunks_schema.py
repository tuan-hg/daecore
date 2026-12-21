"""The passage table's columns and its layout version.

The chunks table is a rebuild-only corpus index (no in-place ALTER migration).
``init_schema`` accepts only the current layout and refuses mismatches without
mutating them; fresh generations replace stale indexes. These tests pin that
contract against the real encrypted storage. Inserts go through
the shared fixture helper, which stamps a passage as a build does, because the
writer accepts only fully projected rows.
"""
from __future__ import annotations

import pytest

from daecore.storage.index import chunk_projection, connections, errors, metadata, profiles, schema


@pytest.fixture(autouse=True)
def _index_directory(instance_index_path):
    """Give each test ``self.db_path`` before its class's setup_method reads it."""

COORDINATE_COLUMNS = {
    'origin', 'origin_subtype', 'corpus_state',
    'memory_id', 'invalid_at', 'corpus_date', 'updated_at',
}
DISSOLVED_COLUMNS = {
    'lifecycle_state', 'authority', 'action_vector', 'memory_class',
    'epistemic_class', 'validation_status',
    # `attention` was a record state that changed with the clock, so a value
    # stamped into a projected chunk went stale; records no longer have it.
    'attention',
    # Retired source-time and never-read axes: git owns source history, a
    # revision's first-seen time is `updated_at`, and a source's directory is
    # already in its path.
    'zone', 'valid_at', 'observed_at', 'served_from', 'served_to', 'source_authored_at',
    'edit_episode_id', 'coverage_state', 'clock_confidence', 'provisional',
}
_DIM = 4
_TEST_KEY = b'k' * 32


def _embedding():
    return [0.1, 0.2, 0.3, 0.4]


def _chunk(content='passage content', **values):
    base = {
        'source': 'lessons',
        'source_path': 'docs/agents/logs/lessons.md',
        'section_path': '## A Section',
        'content': content,
        'type': 'TRAP',
        'title': None,
        'workspace_id': 'ws-test',
    }
    base.update(values)
    return base


def _project(chunks):
    """Stamp the full projection identity the way a build does."""
    from tests._helpers.chunks import project_chunks

    return project_chunks(chunks, source_name='lessons', source_path='docs')


class ChunksSchemaTests:
    def setup_method(self):
        self.conn = connections.open_db(self.db_path, encryption_key=_TEST_KEY)
        chunk_projection.init_schema(self.conn, embed_dim=_DIM)

    def teardown_method(self):
        self.conn.close()

    def _columns(self):
        return {row[1] for row in self.conn.execute('PRAGMA table_info(chunks)')}

    def _insert(self, **values):
        chunk = _chunk(**values)
        _project([chunk])
        chunk_projection.insert_chunk(
            self.conn, chunk=chunk, embedding=_embedding(), now_epoch=1000,
        )
        return chunk

    def test_init_schema_creates_corpus_date_column(self):
        assert 'corpus_date' in self._columns()

    def test_schema_version_is_current_and_verify_passes(self):
        assert metadata.get_meta(self.conn, 'schema_version') == str(schema.SCHEMA_VERSION)
        # Reader-path verification must not raise on the current schema.
        profiles.verify_schema(self.conn, embed_dim=_DIM)

    def test_init_schema_creates_coordinate_columns_without_dissolved_axes(self):
        # The current schema exposes origin and corpus_state coordinates;
        # none of the dissolved columns may reappear.
        cols = self._columns()
        assert COORDINATE_COLUMNS.issubset(cols)
        assert 'workspace_id' in cols
        assert not DISSOLVED_COLUMNS & cols


    def test_insert_chunk_round_trips_corpus_date(self):
        self._insert(content='dated', corpus_date='2026-05-31')
        row = self.conn.execute('SELECT corpus_date FROM chunks').fetchone()
        assert row['corpus_date'] == '2026-05-31'

    def test_insert_chunk_without_corpus_date_reads_null(self):
        self._insert(content='undated')
        row = self.conn.execute('SELECT corpus_date FROM chunks').fetchone()
        assert row['corpus_date'] is None

    def test_to_result_surfaces_corpus_date_from_fetch_row(self):
        # Full _fetch_rows path: an inserted corpus_date surfaces in _to_result.
        self._insert(content='c', corpus_date='2026-05-31')
        from daecore.retrieval.searcher import SemanticSearcher
        s = SemanticSearcher.__new__(SemanticSearcher)
        s.conn = self.conn
        rowid = self.conn.execute('SELECT rowid FROM chunks').fetchone()[0]
        rows = s.result_rows.fetch([rowid])
        result = s.result_rows.to_result(rows[0], score=0.5)
        assert result['corpus_date'] == '2026-05-31'

    def test_init_schema_idempotent(self):
        # Re-running at the current version is a no-op (no drift, no rebuild).
        self._insert(content='kept')
        chunk_projection.init_schema(self.conn, embed_dim=_DIM)
        n = self.conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
        assert n == 1  # idempotent: existing rows survive a same-version re-init

    def test_version_mismatch_refuses_in_place_rewrite(self):
        # Ordinary initialization must refuse a non-current layout unchanged;
        # a fresh generation is the recovery path.
        self._insert(content='stale')
        metadata.set_meta(self.conn, 'schema_version', '8')
        with pytest.raises(errors.SchemaMismatchError):
            chunk_projection.init_schema(self.conn, embed_dim=_DIM)
        # Nothing was dropped by the refusal.
        n = self.conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
        assert n == 1
