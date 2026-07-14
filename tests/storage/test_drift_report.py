"""Per-branch characterization of ``check_version_drift`` — the typed sibling
of ``verify_schema``. One row per drift state in the read-path serving matrix,
asserting which lanes stay usable (dense / BM25) and the severity. The
legacy-columns and missing-vec_chunks branches — previously exercised only by
code inspection — get dedicated coverage here.
"""
from __future__ import annotations

import os
import sqlite3
import unittest

from daecore import storage

_DIM = 768
_MODEL = 'baseline-model'


class CheckVersionDriftTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(':memory:')
        self.conn.row_factory = sqlite3.Row

    def tearDown(self):
        self.conn.close()

    # Full current-schema chunks columns (typed) — a realistic fixture so the
    # column-completeness check sees a healthy layout. `omit_columns` drops any
    # to simulate a partial / older layout.
    _ALL_COLUMNS = (
        ('id', 'TEXT PRIMARY KEY'), ('source', 'TEXT'), ('source_path', 'TEXT'),
        ('section_path', 'TEXT'), ('content', 'TEXT'), ('date', 'TEXT'),
        ('type', 'TEXT'), ('title', 'TEXT'), ('metadata', 'TEXT'),
        ('content_type', 'TEXT'), ('content_types', 'TEXT'),
        ('lifecycle_state', 'TEXT'), ('authority', 'TEXT'),
        ('facet_confidence', 'REAL'), ('action_vector', 'TEXT'),
        ('facet_posteriors', 'TEXT'), ('classifier_version', 'TEXT'),
        ('tau_version', 'TEXT'), ('memory_class', 'TEXT'), ('memory_id', 'TEXT'),
        ('workspace_id', 'TEXT'), ('zone', 'TEXT'), ('valid_at', 'TEXT'),
        ('invalid_at', 'TEXT'), ('corpus_date', 'TEXT'),
        ('created_at', 'INTEGER'), ('updated_at', 'INTEGER'),
    )

    def _build(self, *, version=None, with_vec=True, with_fts=True, legacy=False,
               embedder_dim=str(_DIM), embedder_model=_MODEL, omit_columns=()):
        version = str(storage.SCHEMA_VERSION) if version is None else version
        cols = [(n, t) for n, t in self._ALL_COLUMNS if n not in omit_columns]
        if legacy:
            cols += [('content_hash', 'TEXT'), ('context', 'TEXT')]
        col_defs = ', '.join(f'{n} {t}' for n, t in cols)
        self.conn.executescript(f'''
            CREATE TABLE chunks ({col_defs});
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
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

    def test_schema_version_drift_serves_both_degraded(self):
        # Canon C4 — reconcilable version drift NEVER takes recall down: an
        # OLDER schema_version degrade-serves both lanes (best-effort, tagged),
        # it does NOT refuse. A column the reader needs but an old layout lacks
        # is contained by the SEARCHER into an empty degraded result at query
        # time, not a refusal here. '13.0' is OLDER than storage.SCHEMA_VERSION
        # (13.1); a NEWER version is a distinct refuse path.
        self._build(version='13.0')
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-version', 'warn'))
        self.assertTrue(r.dense_usable and r.bm25_usable)
        self.assertTrue(r.degraded)
        self.assertFalse(r.refuse)

    def test_schema_version_drift_with_dim_mismatch_suppresses_dense(self):
        # A schema-version drift is never MORE permissive than a bare dim
        # mismatch: wrong-shape vectors still suppress dense, BM25 still serves.
        self._build(version='13.0', embedder_dim='512')
        r = self._report()
        self.assertEqual(r.kind, 'schema-version')
        self.assertEqual((r.dense_usable, r.bm25_usable), (False, True))
        self.assertTrue(r.degraded)
        self.assertFalse(r.refuse)

    def test_schema_version_drift_with_model_mismatch_suppresses_dense(self):
        self._build(version='13.0', embedder_model='other-model')
        r = self._report()
        self.assertEqual(r.kind, 'schema-version')
        self.assertEqual((r.dense_usable, r.bm25_usable), (False, True))
        self.assertTrue(r.degraded)
        self.assertFalse(r.refuse)

    def test_partial_schema_current_version_degrades_not_healthy(self):
        # Codex #2: a CURRENT-version index missing a column the reader SELECTs
        # (a partial / interrupted migration) must NOT read healthy. It
        # degrade-serves both lanes at 'partial-schema' WARN so the doctor names
        # the fix; the searcher contains the missing-column fault into an empty
        # degraded result at query time.
        self._build(omit_columns=('source_path',))
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('partial-schema', 'warn'))
        self.assertTrue(r.dense_usable and r.bm25_usable)
        self.assertTrue(r.degraded)
        self.assertFalse(r.refuse)
        self.assertIn('source_path', r.message)

    def test_missing_core_column_refuses(self):
        # No `content` column → nothing retrievable can be built: a hard refusal
        # like a missing chunks table, distinct from a reconcilable partial layout.
        self._build(omit_columns=('content',))
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('unusable', 'fail'))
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
        # A schema NEWER than this daecore understands is not degrade-and-
        # serve like an older/unknown version — the on-disk layout of a
        # future daecore's index is not ours to assume safe to read.
        self._build(version=str(storage.SCHEMA_VERSION + 1))
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-future', 'fail'))
        self.assertFalse(r.dense_usable or r.bm25_usable)
        self.assertTrue(r.refuse)
        self.assertFalse(r.degraded)
        self.assertIn('daecore update', r.message)
        self.assertNotIn('Upgrade daecore', r.message)

    def test_multi_digit_minor_version_is_compared_component_wise(self):
        self._build(version='13.10')
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('schema-future', 'fail'))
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

    def test_legacy_columns_with_missing_fts_is_unusable(self):
        # Regression: the old legacy-columns branch returned bm25_usable=True
        # unconditionally, even when chunks_fts was absent — the searcher
        # would then hit a missing FTS table and return a silent empty result.
        self._build(legacy=True, with_fts=False)
        r = self._report()
        self.assertEqual((r.kind, r.severity), ('unusable', 'fail'))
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

    def test_legacy_columns_serves_bm25_only(self):
        self._build(legacy=True)
        r = self._report()
        self.assertEqual(r.kind, 'legacy-columns')
        self.assertEqual((r.dense_usable, r.bm25_usable), (False, True))
        self.assertTrue(r.degraded)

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
