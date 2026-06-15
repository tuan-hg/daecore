"""daecore.retrieval.indexer — atomic build + reranker import-path regressions.

Snapshot/restore helpers are tested independently of the full
embed-and-write pipeline so the suite runs without the sqlite-vec C
extension or any embedder model.
"""
import os
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_sqlite_vec()
from daecore.retrieval import indexer  # noqa: E402


class SnapshotTests(unittest.TestCase):
    """`_maybe_snapshot_existing_index` and `_restore_index_snapshot`.

    The atomic-build wrapper uses these two helpers to preserve the
    prior index across a failed rebuild. Critical invariant: a
    snapshot is created ONLY when there's something to lose
    (existing index with ≥ 1 chunk).
    """

    def _build_index_with_chunks(self, db_path: Path, n: int) -> None:
        """Hand-build a minimal chunks table + N rows."""
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute('''
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            ''')
            for i in range(n):
                conn.execute(
                    'INSERT INTO chunks (id, content, created_at, updated_at) '
                    'VALUES (?, ?, 0, 0)',
                    (f'c{i}', f'body {i}'),
                )
            conn.commit()
        finally:
            conn.close()

    def test_no_file_no_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self.assertIsNone(indexer._maybe_snapshot_existing_index(str(db)))

    def test_empty_index_no_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._build_index_with_chunks(db, n=0)
            # File exists but no rows -> nothing to lose, no snapshot.
            self.assertIsNone(indexer._maybe_snapshot_existing_index(str(db)))

    def test_chunks_present_snapshot_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._build_index_with_chunks(db, n=3)
            backup = indexer._maybe_snapshot_existing_index(str(db))
            self.assertIsNotNone(backup)
            self.assertTrue(backup.exists())
            self.assertEqual(backup.suffix, '.bak')
            # Original still on disk + intact.
            self.assertTrue(db.exists())
            conn = sqlite3.connect(str(db))
            try:
                count = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(count, 3)

    def test_restore_replaces_corrupt_with_backup(self):
        """Failure-path test: a destructive partial-rebuild gets reverted."""
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._build_index_with_chunks(db, n=5)
            backup = indexer._maybe_snapshot_existing_index(str(db))
            self.assertIsNotNone(backup)

            # Simulate a destructive partial rebuild: truncate db to 0 rows.
            conn = sqlite3.connect(str(db))
            try:
                conn.execute('DELETE FROM chunks')
                conn.commit()
            finally:
                conn.close()

            # Restore from the .bak.
            indexer._restore_index_snapshot(str(db), backup)
            self.assertFalse(backup.exists(), 'restore should consume the .bak')

            conn = sqlite3.connect(str(db))
            try:
                count = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(
                count, 5,
                'restored index must contain the original chunks, '
                'not the post-truncate state',
            )

    def test_restore_clears_stale_wal_sidecars(self):
        """A failed in-place rebuild leaves a -wal that already holds the
        corpus reset. The restore must remove that sidecar before swapping the
        snapshot in, else the stale WAL re-attaches to the restored file and
        surfaces it as empty — the exact failure that stranded a 0-chunk live
        index after a hung refresh.
        """
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._build_index_with_chunks(db, n=6)
            backup = indexer._maybe_snapshot_existing_index(str(db))
            self.assertIsNotNone(backup)

            # Simulate the failed rebuild's leftovers: a truncated db plus
            # stale WAL/SHM sidecars that belong to the destructive partial.
            conn = sqlite3.connect(str(db))
            try:
                conn.execute('DELETE FROM chunks')
                conn.commit()
            finally:
                conn.close()
            wal = Path(str(db) + '-wal')
            shm = Path(str(db) + '-shm')
            wal.write_bytes(b'stale-wal-frame')
            shm.write_bytes(b'stale-shm')

            indexer._restore_index_snapshot(str(db), backup)

            self.assertFalse(wal.exists(), 'restore must clear the stale -wal sidecar')
            self.assertFalse(shm.exists(), 'restore must clear the stale -shm sidecar')
            conn = sqlite3.connect(str(db))
            try:
                count = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(count, 6, 'restored index must hold the original chunks')


class BuildIndexAtomicityTests(unittest.TestCase):
    """Full `build_index` wrapper integration test.

    The helper-level tests above pin the snapshot / restore primitives.
    This test pins the wrapper's try/except/restore chain — the actual
    atomicity contract. A future refactor that swallows the exception,
    restores in the wrong order, or skips the snapshot would silently
    regress while the helper tests above keep passing.

    Strategy: pre-populate a fake "existing" index, stub `_collect_chunks`
    and `_build_index_core` so no real embedder or sqlite-vec is needed,
    and have the core stub TRUNCATE the chunks table and then RAISE.
    Assert: the exception propagates, the chunks survive, the `.bak`
    is consumed.
    """

    def _build_index_with_chunks(self, db_path: Path, n: int) -> None:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute('''
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            ''')
            for i in range(n):
                conn.execute(
                    'INSERT INTO chunks (id, content, created_at, updated_at) '
                    'VALUES (?, ?, 0, 0)',
                    (f'c{i}', f'body {i}'),
                )
            conn.commit()
        finally:
            conn.close()

    def _build_minimal_config(self, repo_root: Path, db_path: Path):
        from daecore.config import Config, FusionConfig, GraphConfig
        return Config(
            repo_root=repo_root,
            config_path=None,
            index_path=db_path,
            embedder_model='BAAI/bge-base-en-v1.5',
            reranker_model='jinaai/jina-reranker-v1-turbo-en',
            fusion=FusionConfig(),
            sources=(),
            graph=GraphConfig(),
        )

    def test_build_index_restores_on_core_failure(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'
            self._build_index_with_chunks(db, n=4)
            cfg = self._build_minimal_config(tmp_path, db)

            def fake_core_truncates_then_raises(config, raw, db_path_str):
                # Simulate a destructive mid-build failure: clear the
                # chunks table, then explode. The wrapper MUST catch the
                # raise and restore from the snapshot.
                c = sqlite3.connect(db_path_str)
                try:
                    c.execute('DELETE FROM chunks')
                    c.commit()
                finally:
                    c.close()
                raise RuntimeError('simulated mid-build failure')

            with (
                patch.object(indexer, '_collect_chunks', return_value=[]),
                patch.object(
                    indexer, '_build_index_core',
                    side_effect=fake_core_truncates_then_raises,
                ),
            ):
                with self.assertRaises(RuntimeError):
                    indexer.build_index(cfg)

            # The original chunks must survive — the whole atomicity contract.
            conn = sqlite3.connect(str(db))
            try:
                count = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(
                count, 4,
                'build_index wrapper must restore the prior index when '
                '_build_index_core raises mid-build',
            )

            # The .bak must be consumed by the restore — leaving it
            # behind would re-fire on the next refresh and confuse users.
            self.assertFalse(
                (db.parent / (db.name + '.bak')).exists(),
                '_restore_index_snapshot should move (not copy) the .bak '
                'back to db_path; a leftover .bak indicates the restore '
                'leg of the wrapper is broken',
            )

    def test_build_index_no_snapshot_when_no_prior_index(self):
        """First-run case: nothing to snapshot, no .bak ever created."""
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'  # does NOT exist yet
            cfg = self._build_minimal_config(tmp_path, db)

            def fake_core_succeeds(config, raw, db_path_str):
                # Pretend a successful build that creates the file.
                Path(db_path_str).touch()
                return {'chunk_count': 0}

            with (
                patch.object(indexer, '_collect_chunks', return_value=[]),
                patch.object(
                    indexer, '_build_index_core',
                    side_effect=fake_core_succeeds,
                ),
            ):
                indexer.build_index(cfg)

            # No leftover .bak from a non-existent prior index.
            self.assertFalse((db.parent / (db.name + '.bak')).exists())

    def test_build_index_records_last_index_duration_metadata(self):
        """Successful full builds persist their wall-clock duration for health."""
        from unittest.mock import patch

        from daecore import storage

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'
            cfg = self._build_minimal_config(tmp_path, db)

            def fake_core_succeeds(_config, _raw, db_path_str):
                conn = storage.open_db(db_path_str)
                try:
                    storage.init_schema(conn, embed_dim=3)
                    conn.commit()
                finally:
                    conn.close()
                return {'chunk_count': 0}

            with (
                patch.object(indexer, '_collect_chunks', return_value=[]),
                patch.object(indexer, '_enrich_chunks_after_parse', side_effect=lambda _c, raw, **_kw: raw),
                patch.object(indexer, '_build_index_core', side_effect=fake_core_succeeds),
            ):
                result = indexer.build_index(cfg)

            self.assertIn(indexer.LAST_INDEX_DURATION_MS_META, result)
            self.assertGreaterEqual(result[indexer.LAST_INDEX_DURATION_MS_META], 0.0)
            conn = storage.open_db(str(db))
            try:
                stored = storage.get_meta(conn, indexer.LAST_INDEX_DURATION_MS_META)
            finally:
                conn.close()
            self.assertIsNotNone(stored)
            self.assertGreaterEqual(float(stored), 0.0)

    def test_build_index_into_records_last_index_duration_metadata(self):
        """Out-of-place builds carry duration into the DB that will be swapped in."""
        from unittest.mock import patch

        from daecore import storage

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            live_db = tmp_path / 'live.db'
            dest_db = tmp_path / 'next.db'
            cfg = self._build_minimal_config(tmp_path, live_db)

            def fake_core_succeeds(_config, _raw, db_path_str, cache_source_path=None):
                conn = storage.open_db(db_path_str)
                try:
                    storage.init_schema(conn, embed_dim=3)
                    conn.commit()
                finally:
                    conn.close()
                return {'chunk_count': 0}

            with (
                patch.object(indexer, '_collect_chunks', return_value=[]),
                patch.object(indexer, '_enrich_chunks_after_parse', side_effect=lambda _c, raw, **_kw: raw),
                patch.object(indexer, '_build_index_core', side_effect=fake_core_succeeds),
            ):
                result = indexer.build_index_into(cfg, str(dest_db))

            self.assertIn(indexer.LAST_INDEX_DURATION_MS_META, result)
            conn = storage.open_db(str(dest_db))
            try:
                stored = storage.get_meta(conn, indexer.LAST_INDEX_DURATION_MS_META)
            finally:
                conn.close()
            self.assertIsNotNone(stored)


class EmptyRebuildGuardTests(unittest.TestCase):
    """`build_index` refuses to wipe a non-empty index with a zero-chunk
    rebuild. A typo'd source path or over-restrictive glob would
    otherwise silently replace a working index with an empty one.

    Override: `DAECORE_ALLOW_EMPTY_REBUILD=1`.
    """

    def _build_index_with_chunks(self, db_path: Path, n: int) -> None:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute('''
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            ''')
            for i in range(n):
                conn.execute(
                    'INSERT INTO chunks (id, content, created_at, updated_at) '
                    'VALUES (?, ?, 0, 0)',
                    (f'c{i}', f'body {i}'),
                )
            conn.commit()
        finally:
            conn.close()

    def _build_minimal_config(self, repo_root: Path, db_path: Path):
        from daecore.config import Config, FusionConfig, GraphConfig
        return Config(
            repo_root=repo_root,
            config_path=None,
            index_path=db_path,
            embedder_model='BAAI/bge-base-en-v1.5',
            reranker_model='jinaai/jina-reranker-v1-turbo-en',
            fusion=FusionConfig(),
            sources=(),
            graph=GraphConfig(),
        )

    def test_zero_chunks_with_existing_index_raises_and_preserves(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'
            self._build_index_with_chunks(db, n=7)
            cfg = self._build_minimal_config(tmp_path, db)

            with patch.object(indexer, '_collect_chunks', return_value=[]):
                with self.assertRaises(indexer.EmptyRebuildError):
                    indexer.build_index(cfg)

            # The original chunks must still be there.
            conn = sqlite3.connect(str(db))
            try:
                count = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(count, 7)

            # No .bak left behind — cleanup happened before raising.
            self.assertFalse((db.parent / (db.name + '.bak')).exists())

    def test_zero_chunks_with_no_existing_index_succeeds(self):
        # First-run: no prior index → zero chunks is just an empty
        # initial build, not a wipe. Allow.
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'
            cfg = self._build_minimal_config(tmp_path, db)

            def fake_core(_cfg, _raw, db_path_str):
                Path(db_path_str).touch()
                return {'chunk_count': 0}

            with (
                patch.object(indexer, '_collect_chunks', return_value=[]),
                patch.object(indexer, '_build_index_core', side_effect=fake_core),
            ):
                # Must not raise.
                indexer.build_index(cfg)

    def test_allow_empty_env_overrides_guard(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'
            self._build_index_with_chunks(db, n=3)
            cfg = self._build_minimal_config(tmp_path, db)

            def fake_core(_cfg, _raw, db_path_str):
                # Pretend the destructive rebuild "succeeded" with 0 chunks.
                return {'chunk_count': 0}

            os.environ['DAECORE_ALLOW_EMPTY_REBUILD'] = '1'
            try:
                with (
                    patch.object(indexer, '_collect_chunks', return_value=[]),
                    patch.object(indexer, '_build_index_core', side_effect=fake_core),
                ):
                    # Override engaged → no raise.
                    indexer.build_index(cfg)
            finally:
                os.environ.pop('DAECORE_ALLOW_EMPTY_REBUILD', None)


class _RecordingEmbedder:
    """Fake embedder: records the texts it was asked to embed and yields a
    distinctive vector per text so a swap is observable."""

    def __init__(self, dim: int):
        self.dim = dim
        self.seen: list[str] | None = None

    def embed(self, texts, batch_size=None, parallel=None):
        import numpy as np
        self.seen = list(texts)
        for i, _t in enumerate(self.seen):
            v = np.zeros(self.dim, dtype='float32')
            v[0] = float(i + 1)
            yield v


class _RaisingEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        raise RuntimeError('simulated in-process embed failure')
        yield  # pragma: no cover — make it a generator


class ReembedOnlyTests(unittest.TestCase):
    """`reembed_index` — re-vector existing chunks without re-parse/classify.

    Pins the embedder-swap fast path: chunks + facets + FTS are preserved,
    only `vec_chunks` + embedder meta change, and the swap is atomic
    (restored from `.bak` on failure).
    """

    def _build_minimal_config(self, repo_root: Path, db_path: Path,
                              model: str = 'BAAI/bge-base-en-v1.5'):
        from daecore.config import Config, FusionConfig, GraphConfig
        return Config(
            repo_root=repo_root,
            config_path=None,
            index_path=db_path,
            embedder_model=model,
            reranker_model='jinaai/jina-reranker-v1-turbo-en',
            fusion=FusionConfig(),
            sources=(),
            graph=GraphConfig(),
        )

    def _seed_real_index(self, db: Path, *, dim: int, n: int,
                         embedder_model: str) -> list[str]:
        """Build a real index (init_schema + insert_chunk) with N chunks at
        `dim`, stamp a facet on the first, and set embedder meta. Returns the
        chunk contents in rowid order."""
        from daecore import storage
        contents = [f'chunk body number {i}' for i in range(n)]
        conn = storage.open_db(str(db))
        try:
            storage.init_schema(conn, embed_dim=dim)
            for i, body in enumerate(contents):
                storage.insert_chunk(
                    conn,
                    chunk={
                        'id': f'id-{i}', 'source': 'lessons',
                        'source_path': f'lessons/{i}.md', 'section_path': f'S{i}',
                        'content': body,
                    },
                    embedding=[float(i)] * dim,
                    now_epoch=0,
                )
            # Stamp a facet on the first chunk to prove preservation.
            # (insert_chunk derives its own id from content+path+section, so
            # key off the stored source_path, not a synthetic id.)
            conn.execute(
                "UPDATE chunks SET content_type='trap', authority='canonical' "
                "WHERE source_path='lessons/0.md'"
            )
            # Mark one chunk as a memory row (memory_class != 'corpus') and add
            # a graph reference, so the preservation test proves reembed leaves
            # ALL non-vector state intact, not just the chunks table's facets.
            conn.execute(
                "UPDATE chunks SET memory_class='written', memory_id='mem-1' "
                "WHERE source_path='lessons/1.md'"
            )
            first_id = conn.execute(
                "SELECT id FROM chunks WHERE source_path='lessons/0.md'"
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO chunk_references "
                "(src_chunk_id, dst_source_path, ref_type, confidence) "
                "VALUES (?, 'lessons/2.md', 'path', 1.0)",
                (first_id,),
            )
            storage.set_meta(conn, 'embedder_model', embedder_model)
            storage.set_meta(conn, 'embedder_dim', str(dim))
            conn.commit()
        finally:
            conn.close()
        return contents

    def test_reembed_falls_back_to_full_when_no_index(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'  # never created
            cfg = self._build_minimal_config(Path(tmp), db)
            with patch.object(
                indexer, 'build_index', return_value={'chunk_count': 0},
            ) as bi:
                indexer.reembed_index(cfg)
            bi.assert_called_once()

    def test_reembed_preserves_chunks_facets_and_swaps_vectors(self):
        from unittest.mock import patch
        from daecore import storage
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            # Seed at dim 4 under an OLD embedder; re-embed to bge (dim 768).
            contents = self._seed_real_index(
                db, dim=4, n=5, embedder_model='old/model-sentinel',
            )
            cfg = self._build_minimal_config(Path(tmp), db)  # bge-base, dim 768
            fake = _RecordingEmbedder(dim=768)

            with (
                patch.object(indexer, 'make_embedder', return_value=fake),
                patch.object(indexer, '_reembed_content_drift', return_value=None),
            ):
                result = indexer.reembed_index(cfg)

            self.assertEqual(result['mode'], 'reembed')
            self.assertEqual(result['embedded'], 5)
            # The embedder must have re-embedded the STORED chunk content,
            # in rowid order — proves no re-parse.
            self.assertEqual(fake.seen, contents)

            conn = storage.open_db(str(db))
            try:
                self.assertEqual(storage.get_chunk_count(conn), 5)
                # Facet stamp survives (no re-classify).
                row = conn.execute(
                    "SELECT content_type, authority FROM chunks "
                    "WHERE source_path='lessons/0.md'"
                ).fetchone()
                self.assertEqual((row['content_type'], row['authority']),
                                 ('trap', 'canonical'))
                # Memory row + graph reference + FTS rows all survive — reembed
                # touches ONLY vec_chunks, never the content-derived state.
                mem = conn.execute(
                    "SELECT memory_class, memory_id FROM chunks "
                    "WHERE source_path='lessons/1.md'"
                ).fetchone()
                self.assertEqual((mem['memory_class'], mem['memory_id']),
                                 ('written', 'mem-1'))
                self.assertEqual(storage.get_reference_count(conn), 1)
                fts_n = conn.execute('SELECT COUNT(*) FROM chunks_fts').fetchone()[0]
                self.assertEqual(fts_n, 5)
                # vec_chunks recreated at the new dim, re-keyed to every chunk.
                vec_rows = conn.execute(
                    'SELECT rowid, embedding FROM vec_chunks ORDER BY rowid'
                ).fetchall()
                self.assertEqual(len(vec_rows), 5)
                # Read a vector BACK and confirm it is the NEW embedder's output
                # (not stale/garbage): the recording embedder set component 0 to
                # (position-in-rowid-order + 1), so the lowest rowid -> 1.0, and
                # the stored vector is 768-dim. A reembed that wrote correct-dim
                # garbage or kept the old vectors would fail here.
                import numpy as np
                vec0 = np.frombuffer(vec_rows[0]['embedding'], dtype='<f4')
                self.assertEqual(vec0.shape, (768,))
                self.assertAlmostEqual(float(vec0[0]), 1.0, places=5)
                self.assertAlmostEqual(float(vec0[1]), 0.0, places=5)
                # Embedder meta now reflects the swap.
                self.assertEqual(storage.get_meta(conn, 'embedder_model'),
                                 'BAAI/bge-base-en-v1.5')
                self.assertEqual(storage.get_meta(conn, 'embedder_dim'), '768')
            finally:
                conn.close()
            # Snapshot consumed on success.
            self.assertFalse((db.parent / (db.name + '.bak')).exists())

    def test_reembed_restores_on_failure(self):
        from unittest.mock import patch
        from daecore import storage
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._seed_real_index(
                db, dim=4, n=6, embedder_model='old/model-sentinel',
            )
            cfg = self._build_minimal_config(Path(tmp), db)

            with (
                patch.object(indexer, 'make_embedder',
                             return_value=_RaisingEmbedder()),
                patch.object(indexer, '_reembed_content_drift', return_value=None),
            ):
                with self.assertRaises(RuntimeError):
                    indexer.reembed_index(cfg)

            conn = storage.open_db(str(db))
            try:
                # Original index fully intact: count, embedder meta, and dim
                # are the pre-reembed values (restored from .bak).
                self.assertEqual(storage.get_chunk_count(conn), 6)
                self.assertEqual(storage.get_meta(conn, 'embedder_model'),
                                 'old/model-sentinel')
                self.assertEqual(storage.get_meta(conn, 'embedder_dim'), '4')
            finally:
                conn.close()
            self.assertFalse((db.parent / (db.name + '.bak')).exists(),
                             'restore must consume the .bak')

    def test_reembed_inner_transaction_rolls_back_vec_swap(self):
        # Isolates the vec0-transactional claim that lets reembed skip an
        # atomic file swap. Call _reembed_core DIRECTLY (no .bak wrapper) and
        # make set_meta fail AFTER recreate_vec_chunks + the vector inserts have
        # run inside the single BEGIN. The rollback must undo the DROP+CREATE+
        # INSERT so the ORIGINAL dim-4 vec_chunks survives — proving in-
        # transaction crash consistency, not just the outer snapshot net.
        from unittest.mock import patch
        from daecore import storage
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._seed_real_index(
                db, dim=4, n=6, embedder_model='old/model-sentinel',
            )
            cfg = self._build_minimal_config(Path(tmp), db)  # bge -> dim 768
            fake = _RecordingEmbedder(dim=768)

            with (
                patch.object(indexer, 'make_embedder', return_value=fake),
                patch.object(storage, 'set_meta',
                             side_effect=RuntimeError('post-swap meta failure')),
            ):
                with self.assertRaises(RuntimeError):
                    indexer._reembed_core(
                        cfg, str(db), 'BAAI/bge-base-en-v1.5', 768,
                    )

            conn = storage.open_db(str(db))
            try:
                ddl = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE name='vec_chunks'"
                ).fetchone()[0]
                self.assertIn('float[4]', ddl,
                              'rollback must restore the original dim-4 vec table')
                vec_n = conn.execute('SELECT COUNT(*) FROM vec_chunks').fetchone()[0]
                self.assertEqual(vec_n, 6, 'rollback must restore the original vec rows')
            finally:
                conn.close()

    def test_reembed_global_index_stamps_registry_signature(self):
        # The global branch must write registry_signature (what _index_is_stale
        # reads for is_global), NOT index_signature — else the next global
        # refresh sees a config-hash mismatch and discards the reembed with a
        # full rebuild. Mutation guard: an unconditional index_signature() (the
        # pre-fix form) would fail this assertion.
        import dataclasses
        from unittest.mock import patch
        from daecore import storage
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._seed_real_index(
                db, dim=4, n=4, embedder_model='old/model-sentinel',
            )
            base = self._build_minimal_config(Path(tmp), db)
            cfg = dataclasses.replace(
                base, is_global=True, registry_signature='REG-SIG-SENTINEL',
            )
            with (
                patch.object(indexer, 'make_embedder',
                             return_value=_RecordingEmbedder(dim=768)),
                patch.object(indexer, '_reembed_content_drift', return_value=None),
            ):
                indexer.reembed_index(cfg)
            conn = storage.open_db(str(db))
            try:
                self.assertEqual(
                    storage.get_meta(conn, 'config_hash'), 'REG-SIG-SENTINEL',
                    'global reembed must stamp registry_signature as config_hash',
                )
            finally:
                conn.close()

    def test_reembed_falls_back_to_full_when_source_modified(self):
        # Content-drift guard: a modified source means re-vectoring the existing
        # chunks would stamp stale text as fresh. reembed must fall back to a
        # full build (re-reads sources + swaps the embedder), NOT re-vector.
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._seed_real_index(
                db, dim=4, n=4, embedder_model='old/model-sentinel',
            )
            cfg = self._build_minimal_config(Path(tmp), db)
            with (
                patch.object(indexer, 'files_modified_since_indexed',
                             return_value=[Path('changed.md')]),
                patch.object(indexer, 'build_index',
                             return_value={'chunk_count': 99}) as bi,
                patch.object(indexer, '_reembed_core') as core,
            ):
                out = indexer.reembed_index(cfg)
            bi.assert_called_once()
            core.assert_not_called()
            self.assertEqual(out['chunk_count'], 99)

    def test_reembed_falls_back_to_full_when_source_removed(self):
        # Isolate the removed-source branch: no modified files, but the seeded
        # corpus source_paths are absent on disk (config sources=()), so the
        # corpus set-diff flags drift and reembed defers to a full build.
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._seed_real_index(
                db, dim=4, n=4, embedder_model='old/model-sentinel',
            )
            cfg = self._build_minimal_config(Path(tmp), db)  # sources=()
            with (
                patch.object(indexer, 'files_modified_since_indexed', return_value=[]),
                patch.object(indexer, 'build_index',
                             return_value={'chunk_count': 7}) as bi,
                patch.object(indexer, '_reembed_core') as core,
            ):
                indexer.reembed_index(cfg)
            bi.assert_called_once()
            core.assert_not_called()


class RerankerImportPathTests(unittest.TestCase):
    """Reranker module path uses `daecore.<name>`, not bare `<name>`.

    `searcher._init_reranker` (and adjacent paths) once used bare
    `from indexer import ...` and `from lora_reranker import ...`
    imports. That works in source-tree dev runs (where the package
    dir is on `sys.path`) and silently fails under
    `pip install daecore` (only `daecore.x` is importable). The
    reranker would never load in the wheel; users saw no exception,
    just degraded recall.

    These tests pin the import surface that ships in the wheel; they
    don't require the actual cross-encoder model to load.
    """

    def test_lora_reranker_exposes_make_reranker(self):
        from daecore.inference import lora_reranker
        self.assertTrue(hasattr(lora_reranker, 'make_reranker'))
        self.assertTrue(hasattr(lora_reranker, 'LoraOnnxReranker'))

    def test_lora_embedder_exposes_make_embedder_via_indexer(self):
        from daecore.retrieval import indexer as _indexer
        # `make_embedder` is the entry point that searcher / cli /
        # server all import. It MUST be on `daecore.retrieval.indexer` (not just on
        # bare `indexer`) for installed-package mode to work.
        self.assertTrue(hasattr(_indexer, 'make_embedder'))

    def test_searcher_imports_use_qualified_paths(self):
        """Read searcher.py source and require all internal-module
        imports use the `daecore.` prefix. Cheap regression guard against
        a future re-introduction of the bare-import bug."""
        from daecore.retrieval import searcher
        src = Path(searcher.__file__).read_text(encoding='utf-8')
        # Negative match: bare `from indexer import` or `from
        # lora_reranker import` must not appear at the top of the file.
        bad_patterns = (
            'from indexer import',
            'from lora_reranker import',
            'from lora_embedder import',
            'from storage import',
        )
        for pattern in bad_patterns:
            self.assertNotIn(
                pattern, src,
                f'searcher.py imports {pattern!r} without the daecore. '
                f'prefix; will break in installed-package mode',
            )


class LoraTokenizerSwapTests(unittest.TestCase):
    """Regression guard for the `transformers.AutoTokenizer` →
    `tokenizers.Tokenizer` swap.

    Cold-start measurement on a synced-folder Windows venv showed
    `from transformers import AutoTokenizer` taking 21+ minutes (4454
    files / 102 MB through OneDrive's filter driver), vs. ~70 ms for
    `tokenizers.Tokenizer.from_file`. Swap is correctness-preserving
    only because pad_id / pad_token / token_type_ids are read from the
    bundle's own `tokenizer.json` metadata — handles BERT-style
    `[PAD]` id=0 AND RoBERTa-style `<pad>` id=1 without hard-coding
    either. Behavior parity verified bit-identical on n=86 corpus
    chunks + reranker pair-mode pre-merge; this class locks the design
    intent so a future revert can't quietly reintroduce the 21min hang.
    """

    def test_lora_embedder_does_not_import_transformers(self):
        """Source-level guard: the runtime hot path must not pull
        transformers. Heavy import (~74s warm / ~21min cold on this
        synced-folder venv) blocks every concurrent recall on `_singleton_lock`.
        """
        from daecore.inference import lora_embedder
        src = Path(lora_embedder.__file__).read_text(encoding='utf-8')
        self.assertNotIn(
            'from transformers',
            src,
            'lora_embedder.py imports transformers; revert this — '
            'use `tokenizers.Tokenizer.from_file` instead. '
            'Cold-start regression risk is severe.',
        )
        self.assertNotIn('import transformers', src)
        # Positive: ensure the lightweight replacement IS imported.
        self.assertIn('from tokenizers import Tokenizer', src)

    def test_lora_reranker_does_not_import_transformers(self):
        from daecore.inference import lora_reranker
        src = Path(lora_reranker.__file__).read_text(encoding='utf-8')
        self.assertNotIn('from transformers', src)
        self.assertNotIn('import transformers', src)
        self.assertIn('from tokenizers import Tokenizer', src)

    def test_lora_embedder_constructs_and_embeds(self):
        """End-to-end smoke: bundle loads, embed produces 768-dim
        L2-normalized vector. Skips when the bundle isn't present
        (CI / fresh checkout)."""
        bundle = Path(__file__).resolve().parents[2] / 'models' / 'bge-base-lora'
        if not bundle.exists():
            self.skipTest(f'bundle missing: {bundle}')
        import numpy as np

        from daecore.inference.lora_embedder import LoraOnnxEmbedder
        e = LoraOnnxEmbedder()
        vecs = list(e.embed(['fix payment idempotency']))
        self.assertEqual(len(vecs), 1)
        self.assertEqual(vecs[0].shape, (768,))
        self.assertEqual(vecs[0].dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(vecs[0])), 1.0, places=4)

    def test_lora_reranker_constructs_and_reranks_pair_mode(self):
        bundle = Path(__file__).resolve().parents[2] / 'models' / 'bge-reranker-lora'
        if not bundle.exists():
            self.skipTest(f'bundle missing: {bundle}')
        from daecore.inference.lora_reranker import LoraOnnxReranker
        r = LoraOnnxReranker()
        scores = list(r.rerank(
            'payment idempotency',
            [
                'unrelated content about webhooks',
                'Idempotency-Key prevents double-charge',
            ],
        ))
        self.assertEqual(len(scores), 2)
        # Relevance ordering: idempotency-keyed passage should outrank
        # the unrelated webhook passage. Tests the pair-mode tokenization
        # produces meaningful cross-encoder scores end-to-end.
        self.assertGreater(scores[1], scores[0])


if __name__ == '__main__':
    unittest.main()
