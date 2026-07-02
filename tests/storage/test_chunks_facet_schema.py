"""Corpus chunk facet columns and rebuild-on-version-bump coverage.

The chunks table is a rebuild-only corpus index (no in-place ALTER migration —
`storage.migrations.py` is explicitly carved out from the chunks/FTS/vec flow).
The "migration" for facet columns is therefore: DDL adds the columns + a
SCHEMA_VERSION bump, and `init_schema` cold-rebuilds an older index on the
version mismatch. These tests pin that contract against the real sqlite-vec
extension (no stub).
"""
from __future__ import annotations

import unittest

from daecore import storage

FACET_COLUMNS = {
    'content_type', 'content_types', 'lifecycle_state', 'authority',
    'facet_confidence', 'action_vector', 'facet_posteriors',
    'classifier_version', 'tau_version',
}
COORDINATE_COLUMNS = {'memory_class', 'memory_id', 'zone', 'valid_at', 'invalid_at'}
_DIM = 4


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
    }
    base.update(facets)
    return base


class ChunksFacetSchemaTests(unittest.TestCase):
    def setUp(self):
        self.conn = storage.open_db(':memory:')
        storage.init_schema(self.conn, embed_dim=_DIM)

    def tearDown(self):
        self.conn.close()

    def _columns(self):
        return {row[1] for row in self.conn.execute('PRAGMA table_info(chunks)')}

    def test_init_schema_creates_facet_columns(self):
        self.assertTrue(FACET_COLUMNS.issubset(self._columns()))

    def test_init_schema_creates_corpus_date_column(self):
        # corpus_date is temporal metadata, not a facet — tracked separately
        # from FACET_COLUMNS but present on the same chunks table.
        self.assertIn('corpus_date', self._columns())

    def test_schema_version_is_13_and_verify_passes(self):
        self.assertEqual(storage.get_meta(self.conn, 'schema_version'), str(storage.SCHEMA_VERSION))
        self.assertEqual(storage.SCHEMA_VERSION, 13.1)
        # Reader-path verification must not raise on the current schema.
        storage.verify_schema(self.conn, embed_dim=_DIM)

    def test_init_schema_creates_coordinate_columns(self):
        # v12: memory-class governance + spatial/bi-temporal coordinates.
        # v13: + workspace_id (multi-workspace scope). record_kind columns are gone.
        cols = self._columns()
        self.assertTrue(COORDINATE_COLUMNS.issubset(cols))
        self.assertIn('workspace_id', cols)
        self.assertNotIn('record_kind', cols)
        self.assertNotIn('record_kind_confidence', cols)

    def test_insert_chunk_round_trips_facets(self):
        storage.insert_chunk(
            self.conn,
            chunk=_chunk(
                content='classified content',
                content_type='trap',
                lifecycle_state='active',
                authority='confirmed',
                facet_confidence=0.87,
                action_vector='guard',
            ),
            embedding=_embedding(),
            now_epoch=1000,
        )
        row = self.conn.execute(
            'SELECT content_type, lifecycle_state, authority, facet_confidence, '
            'action_vector FROM chunks'
        ).fetchone()
        self.assertEqual(row['content_type'], 'trap')
        self.assertEqual(row['lifecycle_state'], 'active')
        self.assertEqual(row['authority'], 'confirmed')
        self.assertAlmostEqual(row['facet_confidence'], 0.87)
        self.assertEqual(row['action_vector'], 'guard')

    def test_insert_chunk_round_trips_corpus_date(self):
        storage.insert_chunk(
            self.conn,
            chunk=_chunk(content='dated', corpus_date='2026-05-31'),
            embedding=_embedding(), now_epoch=1000,
        )
        row = self.conn.execute('SELECT corpus_date FROM chunks').fetchone()
        self.assertEqual(row['corpus_date'], '2026-05-31')

    def test_insert_chunk_without_corpus_date_reads_null(self):
        storage.insert_chunk(
            self.conn, chunk=_chunk(content='undated'),
            embedding=_embedding(), now_epoch=1000,
        )
        row = self.conn.execute('SELECT corpus_date FROM chunks').fetchone()
        self.assertIsNone(row['corpus_date'])

    def test_insert_chunk_without_facets_reads_null(self):
        storage.insert_chunk(
            self.conn, chunk=_chunk(content='unclassified'),
            embedding=_embedding(), now_epoch=1000,
        )
        row = self.conn.execute(
            'SELECT content_type, lifecycle_state, authority, facet_confidence, '
            'action_vector FROM chunks'
        ).fetchone()
        self.assertEqual(
            (row['content_type'], row['lifecycle_state'], row['authority'],
             row['facet_confidence'], row['action_vector']),
            (None, None, None, None, None),
        )

    def test_insert_chunk_round_trips_content_types_and_posteriors(self):
        storage.insert_chunk(
            self.conn,
            chunk=_chunk(
                content='classified multi-label',
                content_type='constraint',
                content_types=['constraint', 'mechanism'],
                facet_posteriors={'trap': 0.1, 'decision': 0.2, 'constraint': 0.98, 'mechanism': 0.99},
                classifier_version='clf@abc12345',
                tau_version='tau-test',
            ),
            embedding=_embedding(),
            now_epoch=1000,
        )
        row = self.conn.execute(
            'SELECT content_types, facet_posteriors, classifier_version, tau_version FROM chunks'
        ).fetchone()
        self.assertEqual(storage.decode_content_types(row['content_types']), ['constraint', 'mechanism'])
        self.assertEqual(
            storage.decode_posteriors(row['facet_posteriors']),
            {'trap': 0.1, 'decision': 0.2, 'constraint': 0.98, 'mechanism': 0.99},
        )
        self.assertEqual(row['classifier_version'], 'clf@abc12345')
        self.assertEqual(row['tau_version'], 'tau-test')

    def test_insert_chunk_without_stamps_reads_null(self):
        storage.insert_chunk(
            self.conn, chunk=_chunk(content='unstamped'),
            embedding=_embedding(), now_epoch=1000,
        )
        row = self.conn.execute(
            'SELECT content_types, facet_posteriors, classifier_version, '
            'tau_version, memory_class, memory_id FROM chunks'
        ).fetchone()
        self.assertEqual(
            (row['content_types'], row['facet_posteriors'],
             row['classifier_version'], row['tau_version'], row['memory_id']),
            (None, None, None, None, None),
        )
        self.assertEqual(row['memory_class'], 'corpus')  # NOT NULL default

    def test_update_chunk_facets_round_trips_v12_columns(self):
        storage.insert_chunk(
            self.conn, chunk=_chunk(content='restamp me'),
            embedding=_embedding(), now_epoch=1000,
        )
        cid = self.conn.execute('SELECT id FROM chunks').fetchone()[0]
        storage.update_chunk_facets(
            self.conn, cid,
            content_type='trap', content_types=['trap'],
            lifecycle_state='active', authority=None,
            facet_confidence=0.9, action_vector='guard', corpus_date=None,
            facet_posteriors={'trap': 0.9, 'decision': 0.1, 'constraint': 0.0, 'mechanism': 0.0},
            classifier_version='clf@abc12345', tau_version='tau-test',
            zone='docs',
            now_epoch=2000,
        )
        row = self.conn.execute(
            'SELECT content_type, content_types, facet_posteriors, zone FROM chunks'
        ).fetchone()
        self.assertEqual(row['content_type'], 'trap')
        self.assertEqual(storage.decode_content_types(row['content_types']), ['trap'])
        self.assertEqual(
            storage.decode_posteriors(row['facet_posteriors'])['trap'], 0.9,
        )
        self.assertEqual(row['zone'], 'docs')

    def test_searcher_chunks_surfaces_facets(self):
        storage.insert_chunk(
            self.conn,
            chunk=_chunk(content='c', content_type='decision', facet_confidence=0.5),
            embedding=_embedding(), now_epoch=1000,
        )
        from daecore.retrieval.searcher import SemanticSearcher
        s = SemanticSearcher.__new__(SemanticSearcher)
        s.conn = self.conn
        chunks = s.chunks
        self.assertEqual(chunks[0]['content_type'], 'decision')
        self.assertAlmostEqual(chunks[0]['facet_confidence'], 0.5)
        self.assertIsNone(chunks[0]['authority'])

    def test_to_result_surfaces_corpus_date_from_fetch_row(self):
        # Full _fetch_rows path: an inserted corpus_date surfaces in _to_result.
        storage.insert_chunk(
            self.conn,
            chunk=_chunk(content='c', corpus_date='2026-05-31'),
            embedding=_embedding(), now_epoch=1000,
        )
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
        storage.insert_chunk(
            self.conn, chunk=_chunk(content='kept'),
            embedding=_embedding(), now_epoch=1000,
        )
        storage.init_schema(self.conn, embed_dim=_DIM)
        self.assertTrue(FACET_COLUMNS.issubset(self._columns()))
        n = self.conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
        self.assertEqual(n, 1)  # idempotent: existing rows survive a same-version re-init

    def test_version_bump_forces_cold_rebuild(self):
        # Simulate an older index: a row + the pre-bump schema_version meta.
        storage.insert_chunk(
            self.conn, chunk=_chunk(content='stale'),
            embedding=_embedding(), now_epoch=1000,
        )
        storage.set_meta(self.conn, 'schema_version', '8')
        # init_schema sees the version mismatch and cold-rebuilds the corpus.
        storage.init_schema(self.conn, embed_dim=_DIM)
        self.assertEqual(storage.get_meta(self.conn, 'schema_version'), str(storage.SCHEMA_VERSION))
        n = self.conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
        self.assertEqual(n, 0)  # destructive rebuild dropped the stale rows
        self.assertTrue(FACET_COLUMNS.issubset(self._columns()))


if __name__ == '__main__':
    unittest.main()
