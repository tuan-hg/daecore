"""Corpus chunk facet columns and schema-contract coverage.

The chunks table is a rebuild-only corpus index (no in-place ALTER migration).
``init_schema`` accepts only the current layout and refuses mismatches without
mutating them; fresh generations replace stale indexes. These tests pin that
contract against the real encrypted storage. Inserts go through
the same ``CorpusProjector`` stamping the indexer uses, because the writer
accepts only fully projected rows.
"""
from __future__ import annotations

import unittest
from datetime import UTC, datetime

import pytest

from daecore import storage
from daecore.config.schema import SourceConfig
from daecore.retrieval.projection import CorpusProjector
from daecore.storage.schema import PROJECTION_VERSION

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


@pytest.mark.parametrize('raw', [None, '', 'not-json', '[]', '{"trap":true}', '{"trap":"0.9"}',
                                  '{"trap":null}', '{"trap":NaN}', '{"trap":Infinity}',
                                  '{"trap":-0.1}', '{"trap":1.1}', '{"trap":0.9,"decision":{}}'])
def test_damaged_stored_probabilities_never_become_classifier_scores(raw):
    assert storage.decode_posteriors(raw) == {}


def test_stored_probability_boundaries_and_complete_maps_stay_usable():
    assert storage.decode_posteriors('{"trap":0,"decision":1,"mechanism":0.5}') == {
        'trap': 0.0, 'decision': 1.0, 'mechanism': 0.5}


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
        'content_type': 'observation',
        'content_types': ['observation'],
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


@pytest.fixture(autouse=True)
def _index_directory(request, tmp_path):
    if request.instance is not None:
        request.instance.db_path = tmp_path / 'index.db'


class ChunksFacetSchemaTests(unittest.TestCase):
    def setUp(self):
        self.conn = storage.open_db(self.db_path, encryption_key=_TEST_KEY)
        storage.init_schema(self.conn, embed_dim=_DIM)

    def tearDown(self):
        self.conn.close()

    def _columns(self):
        return {row[1] for row in self.conn.execute('PRAGMA table_info(chunks)')}

    def _insert(self, **facets):
        chunk = _chunk(**facets)
        _project([chunk])
        storage.insert_chunk(
            self.conn, chunk=chunk, embedding=_embedding(), now_epoch=1000,
        )
        return chunk

    def test_init_schema_creates_facet_columns(self):
        self.assertTrue(FACET_COLUMNS.issubset(self._columns()))

    def test_init_schema_creates_corpus_date_column(self):
        # corpus_date is temporal metadata, not a facet — tracked separately
        # from FACET_COLUMNS but present on the same chunks table.
        self.assertIn('corpus_date', self._columns())

    def test_schema_version_is_current_and_verify_passes(self):
        self.assertEqual(
            storage.get_meta(self.conn, 'schema_version'),
            str(storage.SCHEMA_VERSION),
        )
        # Reader-path verification must not raise on the current schema.
        storage.verify_schema(self.conn, embed_dim=_DIM)

    def test_init_schema_creates_coordinate_columns_without_dissolved_axes(self):
        # The current schema exposes origin/attention/corpus_state coordinates;
        # none of the dissolved columns may reappear.
        cols = self._columns()
        self.assertTrue(COORDINATE_COLUMNS.issubset(cols))
        self.assertIn('workspace_id', cols)
        self.assertFalse(DISSOLVED_COLUMNS & cols)

    def test_insert_chunk_round_trips_facets(self):
        self._insert(
            content='classified content',
            content_type='trap',
            content_types=['trap'],
            facet_confidence=0.87,
        )
        row = self.conn.execute(
            'SELECT content_type, content_types, facet_confidence, origin, '
            'corpus_state FROM chunks'
        ).fetchone()
        self.assertEqual(row['content_type'], 'trap')
        self.assertEqual(
            storage.decode_content_types(row['content_types']), ['trap'],
        )
        self.assertAlmostEqual(row['facet_confidence'], 0.87)
        self.assertEqual(row['origin'], 'declared')
        self.assertEqual(row['corpus_state'], 'live')

    def test_insert_chunk_round_trips_corpus_date(self):
        self._insert(content='dated', corpus_date='2026-05-31')
        row = self.conn.execute('SELECT corpus_date FROM chunks').fetchone()
        self.assertEqual(row['corpus_date'], '2026-05-31')

    def test_insert_chunk_without_corpus_date_reads_null(self):
        self._insert(content='undated')
        row = self.conn.execute('SELECT corpus_date FROM chunks').fetchone()
        self.assertIsNone(row['corpus_date'])

    def test_insert_chunk_without_stamps_reads_null(self):
        self._insert(content='unstamped')
        row = self.conn.execute(
            'SELECT facet_confidence, facet_posteriors, classifier_version, '
            'tau_version, memory_id FROM chunks'
        ).fetchone()
        self.assertEqual(
            (row['facet_confidence'], row['facet_posteriors'],
             row['classifier_version'], row['tau_version'],
             row['memory_id']),
            (None, None, None, None, None),
        )

    def test_insert_chunk_round_trips_content_types_and_posteriors(self):
        self._insert(
            content='classified multi-label',
            content_type='constraint',
            content_types=['constraint', 'mechanism'],
            facet_posteriors={
                'trap': 0.1, 'decision': 0.2, 'constraint': 0.98, 'mechanism': 0.99,
            },
            classifier_version='clf@abc12345',
            tau_version='tau-test',
        )
        row = self.conn.execute(
            'SELECT content_types, facet_posteriors, classifier_version, '
            'tau_version FROM chunks'
        ).fetchone()
        self.assertEqual(
            storage.decode_content_types(row['content_types']),
            ['constraint', 'mechanism'],
        )
        self.assertEqual(
            storage.decode_posteriors(row['facet_posteriors']),
            {'trap': 0.1, 'decision': 0.2, 'constraint': 0.98, 'mechanism': 0.99},
        )
        self.assertEqual(row['classifier_version'], 'clf@abc12345')
        self.assertEqual(row['tau_version'], 'tau-test')

    def test_searcher_chunks_surfaces_facets(self):
        self._insert(content='c', content_type='decision',
                     content_types=['decision'], facet_confidence=0.5)
        from daecore.retrieval.searcher import SemanticSearcher
        s = SemanticSearcher.__new__(SemanticSearcher)
        s.conn = self.conn
        from daecore.storage.read_pool import ReadPool

        self.conn.commit()
        s._query_readers = ReadPool(lambda: storage.open_db_readonly(
            self.db_path, encryption_key=_TEST_KEY, allow_wal=True,
        ))
        try:
            chunks = s.chunks
        finally:
            s._query_readers.close()
        self.assertEqual(chunks[0]['content_type'], 'decision')
        self.assertAlmostEqual(chunks[0]['facet_confidence'], 0.5)

    def test_to_result_surfaces_corpus_date_from_fetch_row(self):
        # Full _fetch_rows path: an inserted corpus_date surfaces in _to_result.
        self._insert(content='c', corpus_date='2026-05-31')
        from daecore.retrieval.searcher import SemanticSearcher
        s = SemanticSearcher.__new__(SemanticSearcher)
        s.conn = self.conn
        rowid = self.conn.execute('SELECT rowid FROM chunks').fetchone()[0]
        rows = s._fetch_rows([rowid])
        result = s._to_result(rows[0], score=0.5)
        self.assertEqual(result['corpus_date'], '2026-05-31')

    def test_to_result_synthetic_row_missing_corpus_date_yields_none(self):
        # A minimal synthetic row lacking the column must not KeyError — _row_get
        # maps an absent corpus_date to None (the trap that broke prior tests).
        from daecore.retrieval.searcher import SemanticSearcher
        s = SemanticSearcher.__new__(SemanticSearcher)
        synthetic = {
            'id': 'x', 'content': 'c', 'source': 'docs',
            'source_path': 'docs/x.md', 'section_path': None,
            'date': None, 'type': None, 'title': None,
        }
        result = s._to_result(synthetic, score=0.5)
        self.assertIsNone(result['corpus_date'])

    def test_init_schema_idempotent(self):
        # Re-running at the current version is a no-op (no drift, no rebuild).
        self._insert(content='kept')
        storage.init_schema(self.conn, embed_dim=_DIM)
        self.assertTrue(FACET_COLUMNS.issubset(self._columns()))
        n = self.conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
        self.assertEqual(n, 1)  # idempotent: existing rows survive a same-version re-init

    def test_version_mismatch_refuses_in_place_rewrite(self):
        # Ordinary initialization must refuse a non-current layout unchanged;
        # a fresh generation is the recovery path.
        self._insert(content='stale')
        storage.set_meta(self.conn, 'schema_version', '8')
        with self.assertRaises(storage.SchemaMismatchError):
            storage.init_schema(self.conn, embed_dim=_DIM)
        # Nothing was dropped by the refusal.
        n = self.conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
        self.assertEqual(n, 1)


if __name__ == '__main__':
    unittest.main()
