"""Corpus input digests and schema-contract coverage.

The chunks table is a rebuild-only corpus index (no in-place ALTER migration).
``init_schema`` accepts only the current layout and refuses mismatches without
mutating them; fresh generations replace stale indexes. These tests pin that
contract against the real encrypted storage. Inserts go through
the same ``CorpusProjector`` stamping the indexer uses, because the writer
accepts only fully projected rows.
"""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from daecore.classifier_inputs import input_digest
from daecore.config import SourceConfig
from daecore.retrieval.projection import CorpusProjector
from daecore.storage.index import chunk_projection, connections, errors, metadata, profiles, schema
from daecore.storage.index.schema import PROJECTION_VERSION


@pytest.fixture(autouse=True)
def _index_directory(instance_index_path):
    """Give each test ``self.db_path`` before its class's setup_method reads it."""

FACET_COLUMNS = {
    'content_type', 'content_types', 'facet_confidence', 'facet_posteriors',
    'classifier_version', 'tau_version',
}
COORDINATE_COLUMNS = {
    'origin', 'origin_subtype', 'corpus_state',
    'memory_id', 'invalid_at', 'corpus_date', 'updated_at',
}
DISSOLVED_COLUMNS = {
    'lifecycle_state', 'authority', 'action_vector', 'memory_class',
    'epistemic_class', 'validation_status',
    # `attention` is derived from the owning record's dormancy deadline
    # against the clock, so a value stamped into a projected chunk is stale
    # the moment the deadline passes. The index carries `memory_id`; the
    # state is read from the record.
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


def _chunk(content='facet content', **facets):
    base = {
        'source': 'lessons',
        'source_path': 'docs/agents/logs/lessons.md',
        'section_path': '## A Section',
        'content': content,
        'date': None,
        'type': 'TRAP',
        'title': None,
        'workspace_id': 'ws-test',
        'classifier_input_digest': input_digest(content),
    }
    base.update(facets)
    return base


def _project(chunks):
    """Stamp the full projection identity the way the indexer does."""
    stamp = datetime.now(UTC).isoformat().replace('+00:00', 'Z')
    CorpusProjector(
        projection_version=PROJECTION_VERSION,
        updated_at=stamp,
    ).project_source(chunks, SourceConfig(name='lessons', path='docs'))
    return chunks


class ChunksInputSchemaTests:
    def setup_method(self):
        self.conn = connections.open_db(self.db_path, encryption_key=_TEST_KEY)
        chunk_projection.init_schema(self.conn, embed_dim=_DIM)

    def teardown_method(self):
        self.conn.close()

    def _columns(self):
        return {row[1] for row in self.conn.execute('PRAGMA table_info(chunks)')}

    def _insert(self, **facets):
        chunk = _chunk(**facets)
        _project([chunk])
        chunk_projection.insert_chunk(
            self.conn, chunk=chunk, embedding=_embedding(), now_epoch=1000,
        )
        return chunk

    def test_inputs_replace_labels_on_chunks_and_parents(self):
        for table in ('chunks', 'chunk_parents'):
            columns = {row[1] for row in self.conn.execute(f'PRAGMA table_info({table})')}
            assert 'classifier_input_digest' in columns
            assert not FACET_COLUMNS & columns

    def test_init_schema_creates_corpus_date_column(self):
        # corpus_date is temporal metadata, not a facet — tracked separately
        # from FACET_COLUMNS but present on the same chunks table.
        assert 'corpus_date' in self._columns()

    def test_schema_version_is_current_and_verify_passes(self):
        assert metadata.get_meta(self.conn, 'schema_version') == str(schema.SCHEMA_VERSION)
        # Reader-path verification must not raise on the current schema.
        profiles.verify_schema(self.conn, embed_dim=_DIM)

    def test_init_schema_creates_coordinate_columns_without_dissolved_axes(self):
        # The current schema exposes origin/attention/corpus_state coordinates;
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
        assert 'classifier_input_digest' in self._columns()
        assert not FACET_COLUMNS & self._columns()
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


    def test_exact_input_digest_round_trips(self):
        body = '\ufeffexact\r\nbody'
        self._insert(content=body)
        row = self.conn.execute('SELECT classifier_input_digest, origin, corpus_state FROM chunks').fetchone()
        assert tuple(row) == (input_digest(body), 'declared', 'live')

    @pytest.mark.parametrize('value', [None, 'a' * 32, b'', b'a' * 31, b'a' * 33])
    def test_schema_refuses_missing_or_malformed_input_digests(self, value):
        from daecore_core import sqlcipher

        self._insert()
        with pytest.raises(sqlcipher.IntegrityError):
            self.conn.execute('UPDATE chunks SET classifier_input_digest=?', (value,))

    @pytest.mark.parametrize('value', [None, 'a' * 32, b'', b'a' * 31, b'a' * 33])
    def test_writer_refuses_missing_or_malformed_input_digests(self, value):
        with pytest.raises(ValueError, match='classifier_input_digest'):
            self._insert(classifier_input_digest=value)
