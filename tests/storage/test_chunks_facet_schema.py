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
    'content_type', 'lifecycle_state', 'authority', 'facet_confidence', 'action_vector',
}
RECORD_KIND_COLUMNS = {'record_kind', 'record_kind_confidence'}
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

    def test_schema_version_is_11_and_verify_passes(self):
        self.assertEqual(storage.get_meta(self.conn, 'schema_version'), str(storage.SCHEMA_VERSION))
        self.assertEqual(storage.SCHEMA_VERSION, 11)
        # Reader-path verification must not raise on the current schema.
        storage.verify_schema(self.conn, embed_dim=_DIM)

    def test_init_schema_creates_record_kind_columns(self):
        # record_kind ({incident, learning} | NULL) is an orthogonal axis to
        # content_type; record_kind_confidence is the classifier margin (NULL =
        # deterministic seed). Both nullable, same chunks table.
        self.assertTrue(RECORD_KIND_COLUMNS.issubset(self._columns()))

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

    def test_insert_chunk_round_trips_record_kind(self):
        storage.insert_chunk(
            self.conn,
            chunk=_chunk(
                content='resolved incident',
                content_type='trap',
                record_kind='incident',
                record_kind_confidence=0.91,
            ),
            embedding=_embedding(),
            now_epoch=1000,
        )
        row = self.conn.execute(
            'SELECT record_kind, record_kind_confidence FROM chunks'
        ).fetchone()
        self.assertEqual(row['record_kind'], 'incident')
        self.assertAlmostEqual(row['record_kind_confidence'], 0.91)

    def test_insert_chunk_without_record_kind_reads_null(self):
        storage.insert_chunk(
            self.conn, chunk=_chunk(content='no record kind'),
            embedding=_embedding(), now_epoch=1000,
        )
        row = self.conn.execute(
            'SELECT record_kind, record_kind_confidence FROM chunks'
        ).fetchone()
        self.assertEqual(
            (row['record_kind'], row['record_kind_confidence']), (None, None),
        )

    def test_update_chunk_facets_round_trips_record_kind(self):
        storage.insert_chunk(
            self.conn, chunk=_chunk(content='restamp me'),
            embedding=_embedding(), now_epoch=1000,
        )
        cid = self.conn.execute('SELECT id FROM chunks').fetchone()[0]
        storage.update_chunk_facets(
            self.conn, cid,
            content_type='pattern', lifecycle_state='active', authority=None,
            facet_confidence=None, action_vector='recommend', corpus_date=None,
            record_kind='learning', record_kind_confidence=None,
            now_epoch=2000,
        )
        row = self.conn.execute(
            'SELECT content_type, record_kind, record_kind_confidence FROM chunks'
        ).fetchone()
        self.assertEqual(row['content_type'], 'pattern')
        self.assertEqual(row['record_kind'], 'learning')
        self.assertIsNone(row['record_kind_confidence'])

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
