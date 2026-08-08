"""Per-branch characterization of the current-schema serving matrix."""
from __future__ import annotations

import os
import sqlite3
import unittest

from daecore import storage
from tests._helpers.chunk_geometry import character_geometry, stamp_geometry_meta

_DIM = 768
_MODEL = 'baseline-model'

# Typed current-schema columns keep the fixture aligned with `init_schema`.
_COLUMN_TYPES = {
    'id': 'TEXT PRIMARY KEY',
    'facet_confidence': 'REAL',
    'provisional': 'INTEGER',
    'created_at': 'INTEGER',
    'updated_at': 'INTEGER',
}
_ALL_COLUMNS = tuple(
    (name, _COLUMN_TYPES.get(name, 'TEXT'))
    for name in storage.CHUNK_COLUMNS
)
_PARENT_GEOMETRY_COLUMNS = frozenset({
    'geometry_version',
    'parent_id',
    'parent_qrel_target_id',
    'parent_content_hash',
    'passage_ordinal',
    'passage_count',
})


class CheckVersionDriftTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(':memory:')
        self.conn.row_factory = sqlite3.Row

    def tearDown(self):
        self.conn.close()

    # `omit_columns` in `_build` drops any of the module-level _ALL_COLUMNS
    # to simulate a partial current-token layout.

    def _build(self, *, version=None, with_vec=True, with_fts=True,
               with_parents=True, with_geometry_meta=True,
               embedder_dim=str(_DIM), embedder_model=_MODEL, omit_columns=(),
               extra_columns=()):
        version = str(storage.SCHEMA_VERSION) if version is None else version
        cols = [(n, t) for n, t in _ALL_COLUMNS if n not in omit_columns]
        cols += [(name, 'TEXT') for name in extra_columns]
        col_defs = ', '.join(f'{n} {t}' for n, t in cols)
        self.conn.executescript(f'''
            CREATE TABLE chunks ({col_defs});
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        if with_parents:
            self.conn.execute(f'CREATE TABLE chunk_parents ({col_defs})')
        if with_vec:
            self.conn.execute(
                'CREATE TABLE vec_chunks (rowid INTEGER PRIMARY KEY, embedding BLOB)'
            )
        if with_fts:
            self.conn.executescript(
                'CREATE VIRTUAL TABLE chunks_fts USING fts5(content, section_path);'
            )
        storage.set_meta(self.conn, 'schema_version', version)
        if embedder_dim is not None:
            storage.set_meta(self.conn, 'embedder_dim', embedder_dim)
        if embedder_model is not None:
            storage.set_meta(self.conn, 'embedder_model', embedder_model)
        if with_geometry_meta:
            stamp_geometry_meta(self.conn, character_geometry())
        self.conn.commit()

    def _report(self):
        return storage.check_version_drift(
            self.conn, embed_dim=_DIM, embedder_model=_MODEL,
        )

    def test_ok_when_current(self):
        self._build()
        r = self._report()
        self.assertTrue(r.is_ok)
        self.assertEqual((r.kind, r.severity), ('ok', 'ok'))
        self.assertTrue(r.dense_usable and r.bm25_usable)
        self.assertFalse(r.refuse or r.degraded)

    def test_missing_chunks_refuses_both_lanes(self):
        r = self._report()  # empty DB — no chunks table at all
        self.assertEqual((r.kind, r.severity), ('missing-chunks', 'fail'))
        self.assertTrue(r.refuse)
        self.assertFalse(r.dense_usable or r.bm25_usable)

    def test_retired_schema_version_refuses_both_lanes(self):
        self._build(version='13')
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-version', 'fail'))
        self.assertFalse(r.dense_usable or r.bm25_usable)
        self.assertTrue(r.refuse)
        self.assertFalse(r.degraded)

    def test_pre_geometry_schema_version_refuses_both_lanes(self):
        # Schemas predating parent/passage geometry (14-16) get no read lane:
        # only the current layout serves; `refresh --all` is the sole recovery.
        self._build(
            version='14',
            omit_columns=_PARENT_GEOMETRY_COLUMNS,
            with_parents=False,
            with_geometry_meta=False,
        )

        r = self._report()

        self.assertEqual((r.kind, r.severity), ('schema-version', 'fail'))
        self.assertTrue(r.refuse)
        self.assertFalse(r.dense_usable or r.bm25_usable)
        self.assertIn('refresh --all', r.message)

    def test_partial_schema_current_version_refuses(self):
        self._build(omit_columns=('source_path',))
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-columns', 'fail'))
        self.assertFalse(r.dense_usable or r.bm25_usable)
        self.assertTrue(r.refuse)
        self.assertIn('source_path', r.message)

    def test_missing_core_column_refuses(self):
        self._build(omit_columns=('content',))
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-columns', 'fail'))
        self.assertTrue(r.refuse)
        self.assertFalse(r.dense_usable or r.bm25_usable)

    def test_current_chunk_columns_matches_init_schema(self):
        # CURRENT_CHUNK_COLUMNS is the reader/doctor source of truth for a
        # complete layout; pin it to what init_schema actually builds so the
        # two can never drift. Uses `open_db` (loads the vec0 extension
        # init_schema needs) against a real temp file.
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            probe = storage.open_db(str(Path(td) / 'probe.db'))
            try:
                storage.init_schema(probe)
                actual = {row[1] for row in probe.execute('PRAGMA table_info(chunks)')}
            finally:
                probe.close()
        self.assertEqual(set(storage.CURRENT_CHUNK_COLUMNS), actual)

    def test_future_schema_version_refuses_both_lanes(self):
        self._build(version=str(storage.SCHEMA_VERSION + 1))
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-version', 'fail'))
        self.assertFalse(r.dense_usable or r.bm25_usable)
        self.assertTrue(r.refuse)
        self.assertFalse(r.degraded)

    def test_opaque_schema_version_refuses_without_ordering_it(self):
        self._build(version='future-preview')
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-version', 'fail'))
        self.assertTrue(r.refuse)

    def test_missing_schema_version_refuses(self):
        self._build()
        self.conn.execute("DELETE FROM daecore_meta WHERE key = 'schema_version'")
        self.conn.commit()
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-version', 'fail'))
        self.assertTrue(r.refuse)

    def test_missing_fts_with_dim_mismatch_is_unusable(self):
        # Regression: the old missing-fts branch returned dense_usable=True
        # unconditionally, without ever checking dim/model — serving dense
        # over wrong-shape vectors. The lane flags must reflect the COMPLETE
        # predicate set, so this compound drift serves neither lane.
        self._build(with_fts=False, embedder_dim='512')
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('unusable', 'fail'))
        self.assertFalse(r.dense_usable or r.bm25_usable)
        self.assertTrue(r.refuse)

    def test_unexpected_column_with_missing_fts_refuses(self):
        self._build(extra_columns=('obsolete_field',), with_fts=False)
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-columns', 'fail'))
        self.assertFalse(r.dense_usable or r.bm25_usable)
        self.assertTrue(r.refuse)

    def test_missing_vec_with_missing_fts_is_unusable(self):
        self._build(with_vec=False, with_fts=False)
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('unusable', 'fail'))
        self.assertFalse(r.dense_usable or r.bm25_usable)
        self.assertTrue(r.refuse)

    def test_current_index_is_the_ok_report_singleton(self):
        self._build()
        r = self._report()
        self.assertIs(r, storage._OK_REPORT)

    def test_unexpected_column_refuses_both_lanes(self):
        self._build(extra_columns=('obsolete_field',))
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-columns', 'fail'))
        self.assertFalse(r.dense_usable or r.bm25_usable)
        self.assertTrue(r.refuse)

    def test_missing_vec_chunks_serves_bm25_only(self):
        self._build(with_vec=False)
        r = self._report()
        self.assertEqual(r.kind, 'missing-vec')
        self.assertEqual((r.dense_usable, r.bm25_usable), (False, True))

    def test_missing_fts_serves_dense_only(self):
        self._build(with_fts=False)
        r = self._report()
        self.assertEqual(r.kind, 'missing-fts')
        self.assertEqual((r.dense_usable, r.bm25_usable), (True, False))

    def test_embedder_dim_mismatch_suppresses_dense(self):
        self._build(embedder_dim='512')
        r = self._report()
        self.assertEqual(r.kind, 'embedder-dim')
        self.assertEqual((r.dense_usable, r.bm25_usable), (False, True))

    def test_embedder_dim_non_int_suppresses_dense(self):
        self._build(embedder_dim='not-an-int')
        r = self._report()
        self.assertEqual(r.kind, 'embedder-dim')
        self.assertFalse(r.dense_usable)

    def test_embedder_model_mismatch_suppresses_dense(self):
        self._build(embedder_model='other-model')
        r = self._report()
        self.assertEqual(r.kind, 'embedder-model')
        self.assertEqual((r.dense_usable, r.bm25_usable), (False, True))

    def test_embedder_model_mismatch_bypassed_by_env(self):
        self._build(embedder_model='other-model')
        os.environ['DAECORE_ALLOW_EMBEDDER_MISMATCH'] = '1'
        try:
            r = self._report()
        finally:
            del os.environ['DAECORE_ALLOW_EMBEDDER_MISMATCH']
        self.assertTrue(r.is_ok)


if __name__ == '__main__':
    unittest.main()
