"""daecore.retrieval.indexer — atomic build + reranker import-path regressions.

The generational build/install primitives (`daecore.storage.index_generations`)
are exercised independently of the full embed-and-write pipeline so the suite
runs without the sqlite-vec C extension or any embedder model.
"""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pytest

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_sqlite_vec()
from daecore.retrieval import indexer  # noqa: E402
from daecore.storage import index_generations as gens  # noqa: E402


def _build_index_with_chunks(db_path: Path, n: int) -> None:
    """Hand-build a minimal encrypted chunks table + N rows.

    Written through the storage boundary because the runtime accepts
    encrypted generations only — a plaintext header fails the commit-time
    verification gate. The table stays minimal: these tests exercise the
    generation install mechanics, not the chunks schema.
    """
    from daecore import storage as _storage
    conn = _storage.open_db(str(db_path))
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


def _count_chunks(db_path: Path) -> int:
    """Read a hand-built generation back through the encrypted boundary."""
    from daecore import storage as _storage
    conn = _storage.open_db(str(db_path))
    try:
        return conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
    finally:
        conn.close()


class GenerationalBuildSafetyTests(unittest.TestCase):
    """The generational replacement for the retired in-place
    snapshot/restore-on-failure mechanics (`_maybe_snapshot_existing_index`
    / `_restore_index_snapshot`, deleted from `indexer.py`).

    A build/reembed never mutates the serving file: `begin_generation`
    reserves a fresh `index.db.gen-NNNN` target, the write lands there, and
    `commit_generation` installs it with one atomic pointer-file replace
    (`daecore.storage.index_generations`). A failed build never touches the
    prior generation at all — there is nothing to restore, because nothing
    was ever overwritten in place. `_discard_generation` best-effort-removes
    the FAILED target (+ its WAL/SHM sidecars) so it doesn't accrete as an
    orphan; the janitor and the next build also sweep it.
    """

    def test_no_pointer_resolves_to_base_path(self):
        # Analog of test_no_file_no_snapshot: nothing built yet -> nothing to
        # lose, no pointer installed, resolution is a pass-through.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            self.assertEqual(gens.resolve_index_path(base), base)

    def test_first_commit_installs_pointer_without_writing_base_path(self):
        # Analog of test_chunks_present_snapshot_created (something real to
        # preserve): the build lands in a generation file and is installed by
        # pointer flip — the bare logical filename is never written at all
        # (no rename-over, no in-place mutation to protect).
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            target = gens.begin_generation(base)
            _build_index_with_chunks(target, n=3)
            gens.commit_generation(base, target)

            self.assertFalse(base.exists(), 'the bare base filename is never written')
            resolved = gens.resolve_index_path(base)
            self.assertEqual(resolved, target)
            self.assertEqual(_count_chunks(resolved), 3)

    def test_failed_build_discards_target_leaves_serving_generation_untouched(self):
        # Analog of test_restore_replaces_corrupt_with_backup, reframed: the
        # serving generation lives at a DIFFERENT path than a subsequent
        # build's target, so a destructive/partial rebuild can never land on
        # it in the first place — there is nothing to restore, only an
        # orphaned target to discard.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            gen1 = gens.begin_generation(base)
            _build_index_with_chunks(gen1, n=5)
            gens.commit_generation(base, gen1)

            gen2 = gens.begin_generation(base)
            _build_index_with_chunks(gen2, n=0)  # simulate a destructive partial build
            indexer._discard_generation(gen2)  # the failure-path cleanup

            self.assertFalse(gen2.exists(), 'the failed generation must be discarded')
            resolved = gens.resolve_index_path(base)
            self.assertEqual(
                resolved, gen1,
                'the pointer must still name the prior good generation',
            )
            self.assertEqual(
                _count_chunks(resolved), 5,
                'the serving generation must be untouched by the failed build',
            )

    def test_discard_generation_clears_stale_wal_and_shm_sidecars(self):
        # Analog of test_restore_clears_stale_wal_sidecars: a failed build can
        # leave -wal/-shm sidecars next to its (never-installed) target; the
        # discard helper must clear all three so no orphan accretes.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            target = gens.begin_generation(base)
            _build_index_with_chunks(target, n=6)
            wal = Path(str(target) + '-wal')
            shm = Path(str(target) + '-shm')
            wal.write_bytes(b'stale-wal-frame')
            shm.write_bytes(b'stale-shm')

            indexer._discard_generation(target)

            self.assertFalse(target.exists())
            self.assertFalse(wal.exists(), 'discard must clear the -wal sidecar')
            self.assertFalse(shm.exists(), 'discard must clear the -shm sidecar')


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
    only `vec_chunks` + embedder meta change, and the swap is atomic — the
    re-vector lands in a fresh generation copy installed by pointer flip, so
    a failure discards the copy and never touches the serving index.
    """

    def setUp(self):
        from unittest.mock import patch

        from tests._helpers.chunk_geometry import character_geometry

        self._geometry = character_geometry()
        geometry_patch = patch(
            'daecore.retrieval.build.identity.passage_geometry_for_config',
            return_value=self._geometry,
        )
        geometry_patch.start()
        self.addCleanup(geometry_patch.stop)

    def _build_minimal_config(self, repo_root: Path, db_path: Path,
                              model: str = 'BAAI/bge-base-en-v1.5'):
        from daecore.config import DEFAULT_RERANKER_MODEL, Config, FusionConfig
        return Config(
            repo_root=repo_root,
            config_path=None,
            index_path=db_path,
            embedder_model=model,
            reranker_model=DEFAULT_RERANKER_MODEL,
            fusion=FusionConfig(),
            sources=(),
        )

    def _seed_real_index(self, db: Path, *, dim: int, n: int,
                         embedder_model: str) -> list[str]:
        """Build a real index (init_schema + insert_chunk) with N chunks at
        `dim`, stamp a facet on the first, and set embedder meta. Returns the
        chunk contents in rowid order. Fixtures go through the shared
        projected-chunk helper because the writer accepts only fully
        projected rows."""
        from daecore import storage
        from tests._helpers.chunk_geometry import stamp_geometry_meta
        from tests._helpers.chunks import make_chunk, project_chunks
        contents = [f'chunk body number {i}' for i in range(n)]
        conn = storage.open_db(str(db))
        try:
            storage.init_schema(conn, embed_dim=dim)
            for i, body in enumerate(contents):
                chunk = make_chunk(
                    body,
                    source='lessons',
                    source_path=f'lessons/{i}.md',
                    section_path=f'S{i}',
                )
                project_chunks([chunk], source_name='lessons')
                storage.insert_chunk(
                    conn,
                    chunk=chunk,
                    embedding=[float(i)] * dim,
                    now_epoch=0,
                )
            # Stamp classifier facets on the first chunk to prove preservation.
            # (insert_chunk derives its own id from content+path+section, so
            # key off the stored source_path, not a synthetic id.)
            conn.execute(
                "UPDATE chunks SET content_type='trap', facet_confidence=0.9 "
                "WHERE source_path='lessons/0.md'"
            )
            # Re-coordinate one chunk as a store-owned memory row (memory_id
            # set, corpus-only coordinates nulled per the schema CHECK) so the
            # preservation test proves reembed leaves ALL non-vector state
            # intact, not just the corpus facets.
            conn.execute(
                "UPDATE chunks SET memory_id='mem-1', "
                "correction_revision_identity='rev-1', "
                "corpus_state=NULL, "
                "corpus_state_reason=NULL, coverage_state=NULL, "
                "coverage_gap_evidence=NULL, clock_confidence=NULL "
                "WHERE source_path='lessons/1.md'"
            )
            storage.set_meta(conn, 'embedder_model', embedder_model)
            storage.set_meta(conn, 'embedder_dim', str(dim))
            stamp_geometry_meta(conn, self._geometry)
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
                    "SELECT content_type, facet_confidence FROM chunks "
                    "WHERE source_path='lessons/0.md'"
                ).fetchone()
                self.assertEqual(row['content_type'], 'trap')
                self.assertAlmostEqual(row['facet_confidence'], 0.9)
                # Memory row + FTS rows all survive — reembed touches ONLY
                # vec_chunks, never the content-derived state.
                mem = conn.execute(
                    "SELECT memory_id, correction_revision_identity FROM chunks "
                    "WHERE source_path='lessons/1.md'"
                ).fetchone()
                self.assertEqual(
                    (mem['memory_id'], mem['correction_revision_identity']),
                    ('mem-1', 'rev-1'),
                )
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
                fingerprint = storage.get_meta(
                    conn,
                    'embedding_semantic_sha256',
                )
                self.assertIsNotNone(fingerprint)
                self.assertEqual(len(fingerprint), 64)
            finally:
                conn.close()
            # Generational install: the re-vector landed in a generation file
            # named by the pointer, and prune retired the legacy bare path.
            self.assertIsNotNone(gens.read_pointer(db))
            self.assertFalse(db.exists())

    def test_reembed_failure_leaves_serving_index_untouched(self):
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
                # are the pre-reembed values — the failed re-vector ran on a
                # generation copy that was never installed.
                self.assertEqual(storage.get_chunk_count(conn), 6)
                self.assertEqual(storage.get_meta(conn, 'embedder_model'),
                                 'old/model-sentinel')
                self.assertEqual(storage.get_meta(conn, 'embedder_dim'), '4')
            finally:
                conn.close()
            self.assertIsNone(gens.read_pointer(db),
                              'a failed reembed must not install a pointer')
            self.assertFalse(
                gens.generation_path(db, 1).exists(),
                'a failed reembed must discard its generation target',
            )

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


class FastEmbedCacheRepairTests(unittest.TestCase):
    """A dependency upgrade must recover an older partial FastEmbed cache."""

    def test_missing_tokenizer_artifact_is_downloaded_then_load_retried(self):
        model_id = 'BAAI/bge-base-en-v1.5'
        sentinel = object()

        class _FakeTextEmbedding:
            calls = 0

            @classmethod
            def list_supported_models(cls):
                return [{
                    'model': model_id,
                    'sources': {'hf': 'qdrant/bge-base-en-v1.5-onnx-q'},
                }]

            def __new__(cls, *_args, **_kwargs):
                cls.calls += 1
                if cls.calls == 1:
                    raise ValueError(
                        'Could not find special_tokens_map.json in '
                        'C:/cache/incomplete-snapshot',
                    )
                return sentinel

        with (
            tempfile.TemporaryDirectory() as cache,
            mock.patch.dict(
                os.environ,
                {'FASTEMBED_CACHE_PATH': cache, 'HF_HUB_OFFLINE': ''},
            ),
            mock.patch('fastembed.TextEmbedding', _FakeTextEmbedding),
            mock.patch('huggingface_hub.hf_hub_download') as download,
            mock.patch.object(
                indexer, '_maybe_cap_dml_batch', side_effect=lambda value, *_a, **_k: value,
            ),
            mock.patch.object(
                indexer, '_maybe_cap_cpu_batch', side_effect=lambda value, *_a, **_k: value,
            ),
        ):
            result = indexer.make_embedder(
                providers=['CPUExecutionProvider'],
                model_id=model_id,
            )

        self.assertIs(result, sentinel)
        self.assertEqual(_FakeTextEmbedding.calls, 2)
        download.assert_called_once_with(
            repo_id='qdrant/bge-base-en-v1.5-onnx-q',
            filename='special_tokens_map.json',
            cache_dir=cache,
        )

    def test_missing_onnx_artifact_is_downloaded_then_load_retried(self):
        model_id = 'BAAI/bge-base-en-v1.5'
        sentinel = object()

        class _FakeTextEmbedding:
            calls = 0

            @classmethod
            def list_supported_models(cls):
                return [{
                    'model': model_id,
                    'model_file': 'model_optimized.onnx',
                    'sources': {'hf': 'qdrant/bge-base-en-v1.5-onnx-q'},
                }]

            def __new__(cls, *_args, **_kwargs):
                cls.calls += 1
                if cls.calls == 1:
                    raise RuntimeError(
                        'NO_SUCHFILE: Load model from C:/cache/'
                        'model_optimized.onnx failed: File does not exist',
                    )
                if cls.calls == 2:
                    raise ValueError(
                        'Could not find special_tokens_map.json in '
                        'C:/cache/incomplete-snapshot',
                    )
                return sentinel

        with (
            tempfile.TemporaryDirectory() as cache,
            mock.patch.dict(
                os.environ,
                {'FASTEMBED_CACHE_PATH': cache, 'HF_HUB_OFFLINE': ''},
            ),
            mock.patch('fastembed.TextEmbedding', _FakeTextEmbedding),
            mock.patch('huggingface_hub.hf_hub_download') as download,
            mock.patch.object(
                indexer, '_maybe_cap_dml_batch', side_effect=lambda value, *_a, **_k: value,
            ),
            mock.patch.object(
                indexer, '_maybe_cap_cpu_batch', side_effect=lambda value, *_a, **_k: value,
            ),
        ):
            result = indexer.make_embedder(
                providers=['CPUExecutionProvider'],
                model_id=model_id,
            )

        self.assertIs(result, sentinel)
        self.assertEqual(_FakeTextEmbedding.calls, 3)
        self.assertEqual(download.call_count, 2)
        download.assert_has_calls([
            mock.call(
                repo_id='qdrant/bge-base-en-v1.5-onnx-q',
                filename='model_optimized.onnx',
                cache_dir=cache,
            ),
            mock.call(
                repo_id='qdrant/bge-base-en-v1.5-onnx-q',
                filename='special_tokens_map.json',
                cache_dir=cache,
            ),
        ])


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


class DmlBatchCapTests(unittest.TestCase):
    """The VRAM-tiered DirectML embed-batch cap: `_auto_dml_embed_cap`,
    `_resolve_dml_embed_cap`, `_maybe_cap_dml_batch`, `_DmlBatchCapEmbedder`.

    Invariants pinned here: the cap wraps ONLY on DirectML; the expensive VRAM
    probe is reached ONLY in auto mode (env 0) AND only on DML — never on the
    CPU query path (the /health hot-path trap); unknown VRAM falls to the
    measured-safe floor (16), never a guess-high.
    """

    _PROBE = 'daecore.inference.accelerator.detect_gpu_vram_gb'

    def test_auto_cap_unknown_vram_uses_floor(self):
        self.assertEqual(indexer._auto_dml_embed_cap(None), 16)

    def test_auto_cap_tiers_and_boundaries(self):
        cases = [
            (6.0, 16), (8.0, 16), (11.9, 16),   # <12GB and the 8GB anchor
            (12.0, 24), (15.0, 24),             # 12-16GB tier (boundary inclusive)
            (16.0, 32), (23.9, 32),             # 16-24GB tier
            (24.0, 48), (48.0, 48), (80.0, 48),  # >=24GB tier, no runaway
        ]
        for vram, expected in cases:
            with self.subTest(vram_gb=vram):
                self.assertEqual(indexer._auto_dml_embed_cap(vram), expected)

    def test_resolve_explicit_positive_wins_without_probing(self):
        with mock.patch.dict(os.environ, {'DAECORE_DML_EMBED_BATCH': '40'}), \
                mock.patch(self._PROBE) as probe:
            self.assertEqual(indexer._resolve_dml_embed_cap(), 40)
        probe.assert_not_called()  # an explicit cap must not pay the VRAM probe

    def test_resolve_negative_disables_without_probing(self):
        with mock.patch.dict(os.environ, {'DAECORE_DML_EMBED_BATCH': '-1'}), \
                mock.patch(self._PROBE) as probe:
            self.assertEqual(indexer._resolve_dml_embed_cap(), 0)  # 0 == no cap
        probe.assert_not_called()

    def test_resolve_zero_is_auto_from_detected_vram(self):
        # Free unknown -> the pure total-VRAM tier stands. A live free reading
        # only ever SHRINKS this tier (its own behavior is pinned in
        # test_residency_build_leaves); here we hold it unknown to isolate tiers.
        with mock.patch.dict(os.environ, {'DAECORE_DML_EMBED_BATCH': '0'}), \
                mock.patch(self._PROBE, return_value=24.0), \
                mock.patch.object(
                    indexer, 'probe_memory_snapshot',
                    return_value=types.SimpleNamespace(vram_free_mb=None)):
            self.assertEqual(indexer._resolve_dml_embed_cap(), 48)

    def test_cpu_path_never_wraps_or_probes(self):
        sentinel = _RecordingEmbedder(dim=4)
        with mock.patch.dict(os.environ, {'DAECORE_DML_EMBED_BATCH': '0'}), \
                mock.patch(self._PROBE) as probe:
            out = indexer._maybe_cap_dml_batch(sentinel, ['CPUExecutionProvider'])
        self.assertIs(out, sentinel)   # identity: unwrapped off DML
        probe.assert_not_called()      # hot-path safety: no VRAM probe off DML

    def test_dml_auto_wraps_with_window_scaled_tier_cap(self):
        # The auto cap is the VRAM tier SCALED for the default embedder's
        # sequence window (8GB tier 16 at the seq-512 calibration -> 8 at the
        # shipping seq-1024 default). A plain recording embedder exposes no
        # tokenizer to shape-quantize, so the wrapper stays in fixed mode.
        #
        # Expected cap (8) is hand-derived from the constants in
        # `_auto_dml_embed_cap` -- NOT by calling that function, which was
        # the prior oracle and let a broken tier/scaling formula move both
        # sides of the assertion together:
        #   base tier for 8.0 GB: below all three `_DML_EMBED_CAP_TIERS`
        #     thresholds (12/16/24 GB), so it falls through to
        #     `_DML_EMBED_CAP_FLOOR` = 16.
        #   seq_len = 1024 (gte-modernbert-base's `max_seq_len`, i.e.
        #     `DENSE_SEQUENCE_BUDGET`) > `_DML_CAP_CALIB_SEQ` (512), so the
        #     base is scaled down: (16 * 512) // 1024 == 8.
        inner = _RecordingEmbedder(dim=4)
        with mock.patch.dict(os.environ, {'DAECORE_DML_EMBED_BATCH': '0'}), \
                mock.patch(self._PROBE, return_value=8.0), \
                mock.patch.object(
                    indexer, 'probe_memory_snapshot',
                    return_value=types.SimpleNamespace(vram_free_mb=None)):
            out = indexer._maybe_cap_dml_batch(
                inner, ['DmlExecutionProvider', 'CPUExecutionProvider'])
        self.assertIsInstance(out, indexer._DmlBatchCapEmbedder)
        self.assertEqual(out._cap, 8)
        self.assertIsNone(out._cap_for_seq)  # no tokenizer -> fixed mode

    def test_dml_disabled_does_not_wrap(self):
        inner = _RecordingEmbedder(dim=4)
        with mock.patch.dict(os.environ, {'DAECORE_DML_EMBED_BATCH': '-1'}):
            out = indexer._maybe_cap_dml_batch(inner, ['DmlExecutionProvider'])
        self.assertIs(out, inner)  # disabled -> no wrap even on DML

    def test_wrapper_clamps_batch_size_then_delegates(self):
        recorded = {}

        class _Spy:
            def embed(self, texts, batch_size=None, parallel=None):
                recorded['batch_size'] = batch_size
                return iter(())

        capped = indexer._DmlBatchCapEmbedder(_Spy(), cap=16)
        list(capped.embed(['a'], batch_size=64))
        self.assertEqual(recorded['batch_size'], 16)  # 64 clamped down to cap
        list(capped.embed(['a'], batch_size=8))
        self.assertEqual(recorded['batch_size'], 8)   # below cap: passed through

    def test_wrapper_delegates_unknown_attributes(self):
        capped = indexer._DmlBatchCapEmbedder(_RecordingEmbedder(dim=7), cap=16)
        self.assertEqual(capped.dim, 7)  # __getattr__ delegates to the inner embedder


class RefreshScopeLabelTests(unittest.TestCase):
    """The --all/global build labels the 'detecting relevant files' spinner
    'all workspaces'; the single-workspace build leaves it None so the spinner
    names the workspace dir (`scope_label or root.name`). Pins the threading
    from `_resolve_workspace_config` into `_autodetect_workspace_config`.
    """

    def _fake_entry(self, root):
        from tests._authority_fixtures import write_stanzas
        write_stanzas({'ws-1': ''})  # a source-less stanza -> discovery path
        return types.SimpleNamespace(root_path=root, workspace_id='ws-1')

    def test_resolve_forwards_scope_label_to_autodetect(self):
        with tempfile.TemporaryDirectory() as tmp:  # no stanza sources -> autodetect
            with mock.patch.object(
                indexer, '_autodetect_workspace_config', return_value=None,
            ) as auto:
                indexer._resolve_workspace_config(
                    self._fake_entry(tmp), embedder_model='m',
                    embed_for_admission=True, scope_label='all workspaces',
                )
            auto.assert_called_once()
            self.assertEqual(auto.call_args.kwargs.get('scope_label'), 'all workspaces')

    def test_resolve_defaults_scope_label_to_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                indexer, '_autodetect_workspace_config', return_value=None,
            ) as auto:
                indexer._resolve_workspace_config(
                    self._fake_entry(tmp), embedder_model='m', embed_for_admission=True,
                )
            self.assertIsNone(auto.call_args.kwargs.get('scope_label'))

    def test_retired_key_in_authority_is_not_autodetected(self):
        from daecore.config import ConfigError
        from daecore.workspace.registry import WorkspaceEntry
        from tests._authority_fixtures import write_stanzas

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_stanzas(
                {'ws-retired': ''},
                top_level='[live_reindex]\nenabled = true',
            )
            entry = WorkspaceEntry(
                workspace_id='ws-retired',
                display_name='retired-sync-key',
                root_path=str(root),
            )

            with mock.patch.object(
                indexer,
                '_autodetect_workspace_config',
                side_effect=AssertionError('retired-key config must not fall back'),
            ), self.assertRaisesRegex(ConfigError, 'delete live_reindex.enabled'):
                indexer._resolve_workspace_config(entry, embedder_model='m')


class DiscoveryInventoryPublicationTests(unittest.TestCase):
    """A build may publish only the candidate snapshot admission evaluated."""

    def test_authoritative_build_refuses_a_missing_admission_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = types.SimpleNamespace(
                repo_root=Path(tmp),
                discovery_inventory=None,
                discovery_snapshot_required=True,
            )

            with self.assertRaises(indexer.DiscoveryInputsChangedError):
                indexer._validated_discovery_inventory(config)

    def test_late_candidate_after_admission_refuses_publication(self):
        from daecore.auto_init.walker import capture_discovery_inventory

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            (docs / 'admitted.md').write_text('# Admitted\n', encoding='utf-8')
            frozen = capture_discovery_inventory(root)
            config = types.SimpleNamespace(
                repo_root=root,
                discovery_inventory=frozen,
            )

            (docs / 'late.md').write_text('# Late arrival\n', encoding='utf-8')

            with self.assertRaises(indexer.DiscoveryInputsChangedError):
                indexer._validated_discovery_inventory(config)

    def test_parser_consumes_the_same_frozen_bytes_as_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            guide = docs / 'guide.md'
            original = (
                '---\ntype: decision\n---\n# Original\n\n'
                'Operator-authored procedure from snapshot A.\n'
            )
            transient = (
                '---\ntype: trap\n---\n# Transient\n\n'
                'Content B must never enter the candidate index.\n'
            )
            guide.write_text(original, encoding='utf-8')
            config = indexer._autodetect_workspace_config(
                root,
                embed_for_admission=True,
            )
            self.assertIsNotNone(config)
            snapshot_store = config.discovery_content_snapshot_store
            self.assertIsNotNone(snapshot_store)
            snapshot_paths = snapshot_store.source_mapping(root)
            self.assertTrue(snapshot_paths)
            self.assertTrue(all(path.is_file() for path in snapshot_paths.values()))

            real_collect = indexer._collect_source_chunks

            def mutate_during_collection(cfg, source):
                guide.write_text(transient, encoding='utf-8')
                return real_collect(cfg, source)

            with mock.patch.object(
                indexer,
                '_collect_source_chunks',
                side_effect=mutate_during_collection,
            ):
                chunks = indexer._collect_chunks(config)
            frontmatter, head = indexer._doc_frontmatter(
                config,
                'docs/guide.md',
                {},
            )
            config = indexer._release_discovery_content_snapshot(config)
            self.assertTrue(snapshot_store.closed)
            guide.write_text(original, encoding='utf-8')

            rendered = '\n'.join(chunk['content'] for chunk in chunks)
            self.assertIn('Operator-authored procedure from snapshot A', rendered)
            self.assertNotIn('Content B must never enter', rendered)
            self.assertEqual(frontmatter.get('type'), 'decision')
            self.assertIn('Operator-authored procedure from snapshot A', head)
            with self.assertRaises(indexer.DiscoveryInputsChangedError):
                indexer._collect_chunks(config)
            indexer._validated_discovery_inventory(config)

    def test_declared_rejected_candidate_also_parses_from_disk_snapshot(self):
        from daecore.workspace.registry import WorkspaceEntry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            events = docs / 'events.jsonl'
            original = '\n'.join(
                json.dumps({'message': f'ORIGINAL_SNAPSHOT_{i}', 'value': i})
                for i in range(20)
            )
            transient = '\n'.join(
                json.dumps({'message': f'TRANSIENT_BUILD_BYTES_{i}', 'value': i})
                for i in range(20)
            )
            events.write_text(original, encoding='utf-8')
            from tests._authority_fixtures import write_stanzas
            write_stanzas({
                'ws-declaredrejected': (
                    '[[workspace."ws-declaredrejected".sources]]\n'
                    'name = "events"\n'
                    'path = "docs/events.jsonl"'
                ),
            })
            entry = WorkspaceEntry(
                workspace_id='ws-declaredrejected',
                display_name='declared-rejected',
                root_path=str(root),
            )
            config = indexer._resolve_workspace_config(
                entry,
                embedder_model='test-model',
                embed_for_admission=True,
            )
            self.assertIsNotNone(config)

            real_collect = indexer._collect_source_chunks

            def mutate_during_collection(cfg, source):
                events.write_text(transient, encoding='utf-8')
                return real_collect(cfg, source)

            with mock.patch.object(
                indexer,
                '_collect_source_chunks',
                side_effect=mutate_during_collection,
            ):
                chunks = indexer._collect_chunks(config)
            config = indexer._release_discovery_content_snapshot(config)
            events.write_text(original, encoding='utf-8')

            rendered = '\n'.join(chunk['content'] for chunk in chunks)
            self.assertIn('ORIGINAL_SNAPSHOT', rendered)
            self.assertNotIn('TRANSIENT_BUILD_BYTES', rendered)
            indexer._validated_discovery_inventory(config)

    def test_late_glob_match_cannot_enter_frozen_source_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            (docs / 'a.md').write_text('# A\n\nApproved source.\n', encoding='utf-8')
            late = docs / 'late.md'
            config = indexer._autodetect_workspace_config(
                root,
                embed_for_admission=True,
            )
            self.assertIsNotNone(config)
            real_collect = indexer._collect_source_chunks

            def add_late_during_collection(cfg, source):
                late.write_text(
                    '# Late\n\nLATE_TRANSIENT_BYTES\n',
                    encoding='utf-8',
                )
                return real_collect(cfg, source)

            with mock.patch.object(
                indexer,
                '_collect_source_chunks',
                side_effect=add_late_during_collection,
            ):
                chunks = indexer._collect_chunks(config)
            late.unlink()
            try:
                rendered = '\n'.join(chunk['content'] for chunk in chunks)
                self.assertNotIn('LATE_TRANSIENT_BYTES', rendered)
                indexer._validated_build_source_plan(config)
            finally:
                indexer._release_discovery_content_snapshot(config)
            indexer._validated_discovery_inventory(config)

    def test_hot_path_resolution_does_not_retain_candidate_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            (docs / 'guide.md').write_text('# Guide\n\nStable notes.\n', encoding='utf-8')

            config = indexer._autodetect_workspace_config(
                root,
                embed_for_admission=False,
            )

            self.assertIsNotNone(config)
            self.assertIsNone(config.discovery_content_snapshot_store)

    def test_declared_non_walker_source_is_snapshotted(self):
        from daecore.workspace.registry import WorkspaceEntry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skipped = root / 'tests'
            skipped.mkdir()
            note = skipped / 'note.md'
            original = '# Original\n\nDECLARED_NON_WALKER_A\n'
            transient = '# Transient\n\nDECLARED_NON_WALKER_B\n'
            note.write_text(original, encoding='utf-8')
            from tests._authority_fixtures import write_stanzas
            write_stanzas({
                'ws-declarednonwalker': (
                    '[[workspace."ws-declarednonwalker".sources]]\n'
                    'name = "declared"\n'
                    'path = "tests/note.md"'
                ),
            })
            entry = WorkspaceEntry(
                workspace_id='ws-declarednonwalker',
                display_name='declared-non-walker',
                root_path=str(root),
            )
            config = indexer._resolve_workspace_config(
                entry,
                embedder_model='test-model',
                embed_for_admission=True,
            )
            self.assertIsNotNone(config)
            real_collect = indexer._collect_source_chunks

            def mutate_during_collection(cfg, source):
                note.write_text(transient, encoding='utf-8')
                return real_collect(cfg, source)

            with mock.patch.object(
                indexer,
                '_collect_source_chunks',
                side_effect=mutate_during_collection,
            ):
                chunks = indexer._collect_chunks(config)
            note.write_text(original, encoding='utf-8')
            try:
                rendered = '\n'.join(chunk['content'] for chunk in chunks)
                self.assertIn('DECLARED_NON_WALKER_A', rendered)
                self.assertNotIn('DECLARED_NON_WALKER_B', rendered)
                indexer._validated_build_source_plan(config)
            finally:
                indexer._release_discovery_content_snapshot(config)
            indexer._validated_discovery_inventory(config)

    def test_overlapping_declared_sources_share_one_inventory_entry(self):
        from daecore.workspace.registry import WorkspaceEntry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            (docs / 'shared.md').write_text('# Shared\n\nOne file.\n', encoding='utf-8')
            from tests._authority_fixtures import write_stanzas
            write_stanzas({
                'ws-overlap': (
                    '[[workspace."ws-overlap".sources]]\n'
                    'name = "first"\npath = "docs/shared.md"\n'
                    '[[workspace."ws-overlap".sources]]\n'
                    'name = "second"\npath = "docs/shared.md"'
                ),
            })
            entry = WorkspaceEntry(
                workspace_id='ws-overlap',
                display_name='overlap',
                root_path=str(root),
            )
            config = indexer._resolve_workspace_config(
                entry,
                embedder_model='test-model',
                embed_for_admission=True,
            )
            self.assertIsNotNone(config)

            self.assertEqual(
                len(config.discovery_content_snapshot_store.source_inventory),
                1,
            )
            indexer._validated_build_source_plan(config)
            indexer._release_discovery_content_snapshot(config)


class ConcurrentWriterSafetyTests(unittest.TestCase):
    """The generational replacement for `_atomic_swap_index` (deleted from
    `indexer.py`), which handled a rename-over-the-serving-file design: on
    Windows, a serving daemon holding the target open would block the rename,
    so the old code stopped the daemon under an update lock and retried: a
    workaround for a failure class the generational design retires entirely.

    A build/reembed installs by writing a NEW generation file and flipping
    the pointer — the serving file is a DIFFERENT path and is never opened
    for write, so a concurrent reader (a live daemon's searcher connection)
    holding the OLD generation open can never block, and never needs to be
    stopped/restarted, for the new generation to install successfully.
    """

    def test_commit_survives_a_concurrent_reader_holding_the_serving_generation_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            gen1 = gens.begin_generation(base)
            _build_index_with_chunks(gen1, n=2)
            gens.commit_generation(base, gen1)

            # Stand-in for a live daemon's searcher connection: held open for
            # the ENTIRE next build+install below.
            from daecore import storage as _storage
            reader = _storage.open_db(str(gen1))
            try:
                gen2 = gens.begin_generation(base)
                _build_index_with_chunks(gen2, n=4)
                gens.commit_generation(base, gen2)  # must not raise or touch gen1

                # The reader's already-open handle is unaffected: still its
                # own generation's original row count, not truncated/replaced.
                count = reader.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
                self.assertEqual(
                    count, 2, "the concurrent reader's open file must be untouched",
                )
            finally:
                reader.close()

            resolved = gens.resolve_index_path(base)
            self.assertEqual(resolved, gens.generation_path(base, 2))
            self.assertTrue(gen1.exists(), 'the prior generation survives one build cycle')

    def test_new_generation_install_never_renames_or_deletes_the_prior_file(self):
        # Analog of test_swap_succeeds_without_touching_the_daemon: the happy
        # path never touches anything but the target file and the pointer.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            gen1 = gens.begin_generation(base)
            _build_index_with_chunks(gen1, n=1)
            gens.commit_generation(base, gen1)
            gen1_bytes_before = gen1.read_bytes()

            gen2 = gens.begin_generation(base)
            _build_index_with_chunks(gen2, n=1)
            gens.commit_generation(base, gen2)

            self.assertTrue(gen1.exists(), 'install must not delete the prior generation')
            self.assertEqual(
                gen1.read_bytes(), gen1_bytes_before,
                'install must not rewrite the prior generation file',
            )


class _OomThenRecoverEmbedder:
    """Fake inner embedder: any batch larger than `ceiling` raises the ORT
    arena-failure shape; smaller batches embed (returning the texts)."""

    def __init__(self, ceiling: int):
        self.ceiling = ceiling
        self.calls: list[int] = []

    def embed(self, texts, batch_size: int = 64, parallel=None):
        self.calls.append(len(texts))
        if len(texts) > self.ceiling:
            raise RuntimeError(
                '[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status '
                'code returned while running MemcpyToHost node. BFCArena '
                'Failed to allocate memory for requested buffer of size 301989888'
            )
        yield from texts


class CudaOomBackoffTests(unittest.TestCase):
    """`_CudaOomBackoffEmbedder` — run-time recovery for CUDA arena failures."""

    def test_halves_batch_and_preserves_order(self):
        from daecore.retrieval import indexer as ix

        inner = _OomThenRecoverEmbedder(ceiling=16)
        wrapped = ix._CudaOomBackoffEmbedder(inner)
        texts = [f't{i}' for i in range(40)]
        out = list(wrapped.embed(texts, batch_size=64))
        self.assertEqual(out, texts)
        # The configured size halves 64->32->16: the 40-text group fails,
        # the 32-slice fails, then every group runs at or under the ceiling
        # and the shrunken size persists for the rest of the pass.
        self.assertEqual(inner.calls[:2], [40, 32])
        self.assertTrue(all(size <= 16 for size in inner.calls[2:]))

    def test_foreign_error_propagates_unchanged(self):
        from daecore.retrieval import indexer as ix

        class _Broken:
            def embed(self, texts, batch_size: int = 64, parallel=None):
                raise ValueError('tokenizer exploded')
                yield  # pragma: no cover - makes this a generator function

        wrapped = ix._CudaOomBackoffEmbedder(_Broken())
        with self.assertRaises(ValueError):
            list(wrapped.embed(['a', 'b'], batch_size=2))

    def test_batch_one_failure_raises_with_remediation(self):
        from daecore.retrieval import indexer as ix

        inner = _OomThenRecoverEmbedder(ceiling=0)  # every batch fails
        wrapped = ix._CudaOomBackoffEmbedder(inner)
        with self.assertRaises(RuntimeError) as caught:
            list(wrapped.embed(['only'], batch_size=1))
        self.assertIn('accelerator', str(caught.exception))

    def test_wrapper_applies_only_on_cuda_head(self):
        from daecore.retrieval import indexer as ix

        sentinel = object()
        self.assertIs(
            ix._maybe_wrap_cuda_oom_backoff(
                sentinel, ['DmlExecutionProvider', 'CPUExecutionProvider'],
            ),
            sentinel,
        )
        wrapped = ix._maybe_wrap_cuda_oom_backoff(
            sentinel, ['CUDAExecutionProvider', 'CPUExecutionProvider'],
        )
        self.assertIsInstance(wrapped, ix._CudaOomBackoffEmbedder)


class EmbedProviderFilterTests(unittest.TestCase):
    """`_embed_providers_for_model` — registry exclusions on the embed path."""

    def test_registered_model_demotes_cuda_to_cpu(self):
        from daecore.retrieval import indexer as ix

        filtered = ix._embed_providers_for_model(
            'Alibaba-NLP/gte-modernbert-base',
            ['CUDAExecutionProvider', 'CPUExecutionProvider'],
        )
        self.assertEqual(filtered, ['CPUExecutionProvider'])

    def test_unspecced_model_keeps_cuda(self):
        from daecore.retrieval import indexer as ix

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.assertEqual(
            ix._embed_providers_for_model('daecore/bge-base-lora', providers),
            providers,
        )


if __name__ == '__main__':
    unittest.main()
