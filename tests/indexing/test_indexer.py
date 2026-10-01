"""Atomic global builds and reranker import-path regressions.

The generational build/install primitives (`daecore.storage.index_generations`)
are exercised independently of the full embed-and-write pipeline so the suite
runs with deterministic embedding doubles and real vector storage.
"""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pytest

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


from daecore import storage  # noqa: E402
from daecore.retrieval import (  # noqa: E402
    embedders,  # noqa: E402
    freshness,  # noqa: E402
    workspace_resolution,  # noqa: E402
)
from daecore.retrieval.build import (  # noqa: E402
    discovery,  # noqa: E402
    global_build,  # noqa: E402
    reembed,  # noqa: E402
)
from daecore.retrieval.build import ingest as build_ingest  # noqa: E402
from daecore.storage import index_generations as gens  # noqa: E402
from tests._helpers.evidence_ids import mem_ref  # noqa: E402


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
    / `_restore_index_snapshot`, since deleted).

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
            global_build._discard_generation(gen2)  # the failure-path cleanup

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

            global_build._discard_generation(target)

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


def _stored_vector_bytes(conn):
    rows = conn.execute('SELECT rowid, embedding_ref FROM vec_chunks ORDER BY rowid').fetchall()
    return list(zip((row[0] for row in rows), conn.payloads.read(row[1] for row in rows), strict=True))


class ReembedOnlyTests(unittest.TestCase):
    """`reembed_index` — re-vector existing chunks without re-parse/classify.

    Pins the embedder-swap fast path: chunks + facets + FTS are preserved,
    only `vec_chunks` + embedder meta change, and the swap is atomic — the
    re-vector lands in a fresh generation copy installed by pointer flip, so
    a failure retains resumable work and never touches the serving index.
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
        # These tests control geometry and model outputs. Give the identity
        # reader deterministic local bytes so re-embedding never downloads a
        # real model before reaching the behavior under test.
        bundle = tempfile.TemporaryDirectory()
        self.addCleanup(bundle.cleanup)
        bundle_path = Path(bundle.name)
        (bundle_path / 'model.onnx').write_bytes(b'controlled re-embedding model')
        bundle_patch = patch(
            'daecore.retrieval.build.identity.stage_embedder_bundle',
            return_value=bundle_path,
        )
        bundle_patch.start()
        self.addCleanup(bundle_patch.stop)

    def _build_minimal_config(self, repo_root: Path, db_path: Path,
                              model: str = 'daecore/embeddinggemma-300m-memory-ft-v2'):
        from daecore.config import DEFAULT_RERANKER_MODEL, Config
        return Config(
            repo_root=repo_root,
            config_path=None,
            index_path=db_path,
            embedder_model=model,
            reranker_model=DEFAULT_RERANKER_MODEL,
            sources=(),
        )

    def _seed_real_index(self, db: Path, *, dim: int, n: int,
                         embedder_model: str) -> list[str]:
        """Build a real index (init_schema + insert_chunk) with N chunks at
        `dim`, stamp a facet on the first, and set embedder meta. Returns the
        chunk contents in rowid order. Fixtures use the shared projected-chunk
        helper because the writer accepts only fully projected rows."""
        from daecore import storage
        from tests._helpers.chunk_geometry import stamp_build_contract_meta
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
                f"UPDATE chunks SET memory_id='{mem_ref('1')}', "
                "correction_revision_identity='rev-1', "
                "corpus_state=NULL, corpus_state_reason=NULL "
                "WHERE source_path='lessons/1.md'"
            )
            storage.set_meta(conn, 'embedder_model', embedder_model)
            storage.set_meta(conn, 'embedder_dim', str(dim))
            storage.set_meta(conn, 'rebuild_nonce', 'test-seed')
            stamp_build_contract_meta(conn, self._geometry)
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
                global_build, 'build_index', return_value={'chunk_count': 0},
            ) as bi:
                reembed.reembed_index(cfg)
            bi.assert_called_once()

    def test_reembed_preserves_chunks_facets_and_swaps_vectors(self):
        from unittest.mock import patch

        from daecore import storage
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            # Seed at dim 4 under an old embedder; replace with 768-dimensional vectors.
            contents = self._seed_real_index(
                db, dim=4, n=5, embedder_model='old/model-sentinel',
            )
            cfg = self._build_minimal_config(Path(tmp), db)
            fake = _RecordingEmbedder(dim=768)

            with (
                patch.object(embedders, 'make_embedder', return_value=fake),
                patch.object(freshness, '_reembed_content_drift', return_value=None),
            ):
                result = reembed.reembed_index(cfg)

            self.assertEqual(result['mode'], 'reembed')
            self.assertEqual(result['embedded'], 5)
            # Stored text is embedded once, including the memory-only atom.
            self.assertCountEqual(fake.seen, contents)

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
                    (mem_ref('1'), 'rev-1'),
                )
                fts_n = conn.execute('SELECT COUNT(*) FROM lexical_documents').fetchone()[0]
                self.assertEqual(fts_n, 5)
                # Verify every output against its text, independently of batch order.
                import numpy as np

                from daecore.storage.vector_encoding import unpack_embedding
                vec_rows = conn.execute(
                    'SELECT a.text_sha256, v.embedding_ref FROM search_atoms a '
                    'JOIN vec_chunks v ON v.rowid=a.atom_id'
                ).fetchall()
                self.assertEqual(len(vec_rows), 5)
                from daecore.storage.index_payloads import read_texts

                texts = read_texts(conn, (row[0] for row in vec_rows))
                blobs = conn.payloads.read(row[1] for row in vec_rows)
                for text, blob in zip(texts, blobs, strict=True):
                    actual = unpack_embedding(blob)
                    expected = np.zeros(768, dtype=np.float32)
                    expected[0] = fake.seen.index(text) + 1
                    np.testing.assert_array_equal(actual, expected)
                # Embedder meta now reflects the swap.
                self.assertEqual(storage.get_meta(conn, 'embedder_model'),
                                 'daecore/embeddinggemma-300m-memory-ft-v2')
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
                patch.object(embedders, 'make_embedder',
                             return_value=_RaisingEmbedder()),
                patch.object(freshness, '_reembed_content_drift', return_value=None),
            ):
                with self.assertRaises(RuntimeError):
                    reembed.reembed_index(cfg)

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
            self.assertTrue(
                gens.generation_path(db, 1).exists(),
                'a failed reembed must retain its unpublished progress',
            )

    def test_reembed_refuses_orphan_text_and_preserves_previous_vectors(self):
        from unittest.mock import patch

        from daecore import storage
        from daecore.storage.search_atoms import exact_text_sha256

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._seed_real_index(db, dim=4, n=2, embedder_model='old/model-sentinel')
            conn = storage.open_db(str(db))
            try:
                before = _stored_vector_bytes(conn)
                atom, digest = conn.payloads.text_atom('orphan text')
                assert digest == exact_text_sha256('orphan text')
                conn.execute('INSERT INTO search_atoms(atom_id,text_sha256_bytes,content_length) VALUES (?, ?, ?)',
                             (atom, bytes.fromhex(digest), len('orphan text')))
                conn.commit()
            finally:
                conn.close()
            cfg = self._build_minimal_config(Path(tmp), db)
            fake = _RecordingEmbedder(dim=768)
            with (
                patch.object(embedders, 'make_embedder', return_value=fake) as load,
                patch.object(freshness, '_reembed_content_drift', return_value=None),
            ):
                with self.assertRaisesRegex(ValueError, 'no canonical occurrence'):
                    reembed.reembed_index(cfg)
                load.assert_not_called()
            conn = storage.open_db(str(db))
            try:
                after = _stored_vector_bytes(conn)
                self.assertEqual(after, before)
                self.assertEqual(storage.get_meta(conn, 'embedder_model'), 'old/model-sentinel')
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
                patch.object(embedders, 'make_embedder',
                             return_value=_RecordingEmbedder(dim=768)),
                patch.object(freshness, '_reembed_content_drift', return_value=None),
            ):
                reembed.reembed_index(cfg)
            conn = storage.open_db(str(db))
            try:
                self.assertEqual(
                    storage.get_meta(conn, 'config_hash'), 'REG-SIG-SENTINEL',
                    'global reembed must stamp registry_signature as config_hash',
                )
            finally:
                conn.close()

    def test_reembed_falls_back_to_full_on_content_drift(self):
        # Content-drift guard: a re-embed re-vectors the existing chunks, so a
        # changed corpus means it would stamp stale text as fresh. reembed must
        # fall back to a full build (re-reads sources + swaps the embedder),
        # NOT re-vector. The drift verdicts themselves are pinned by
        # tests/indexing/test_reembed_content_drift.py.
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'index.db'
            self._seed_real_index(
                db, dim=4, n=4, embedder_model='old/model-sentinel',
            )
            cfg = self._build_minimal_config(Path(tmp), db)
            with (
                patch.object(freshness, '_reembed_content_drift',
                             return_value='1 source file(s) changed since the last build'),
                patch.object(global_build, 'build_index',
                             return_value={'chunk_count': 99}) as bi,
                patch.object(reembed, '_reembed_core') as core,
            ):
                out = reembed.reembed_index(cfg)
            bi.assert_called_once()
            core.assert_not_called()
            self.assertEqual(out['chunk_count'], 99)


class RerankerImportPathTests(unittest.TestCase):
    """Reranker module path uses `daecore.<name>`, not bare `<name>`.

    `searcher.prepare_reranker` (and adjacent paths) once used bare
    `from indexer import ...` and `from lora_reranker import ...`
    imports. That works in source-tree dev runs (where the package
    dir is on `sys.path`) and silently fails under
    `pip install daecore` (only `daecore.x` is importable). The
    reranker would never load in the wheel; users saw no exception,
    just degraded recall.

    These tests pin the import surface that ships in the wheel; they
    don't require the actual cross-encoder model to load.
    """

    def test_managed_reranker_exposes_factory(self):
        from daecore.inference import lora_reranker
        self.assertTrue(hasattr(lora_reranker, 'make_reranker'))
        self.assertTrue(hasattr(lora_reranker, 'LoraOnnxReranker'))

    def test_managed_embedder_exposes_factory(self):
        from daecore.retrieval import embedders
        # `make_embedder` is the entry point that searcher / cli /
        # server all import. It MUST be on `daecore.retrieval.embedders` (not just on
        # bare `embedders`) for installed-package mode to work.
        self.assertTrue(hasattr(embedders, 'make_embedder'))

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


class ManagedRerankerTokenizerTests(unittest.TestCase):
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

    def test_managed_reranker_does_not_import_transformers(self):
        from daecore.inference import lora_reranker
        src = Path(lora_reranker.__file__).read_text(encoding='utf-8')
        self.assertNotIn('from transformers', src)
        self.assertNotIn('import transformers', src)
        self.assertIn('from tokenizers import Tokenizer', src)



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
                workspace_resolution, '_autodetect_workspace_config', return_value=None,
            ) as auto:
                workspace_resolution._resolve_workspace_config(
                    self._fake_entry(tmp), embedder_model='m',
                    embed_for_admission=True, scope_label='all workspaces',
                )
            auto.assert_called_once()
            self.assertEqual(auto.call_args.kwargs.get('scope_label'), 'all workspaces')

    def test_resolve_defaults_scope_label_to_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                workspace_resolution, '_autodetect_workspace_config', return_value=None,
            ) as auto:
                workspace_resolution._resolve_workspace_config(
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
                workspace_resolution,
                '_autodetect_workspace_config',
                side_effect=AssertionError('retired-key config must not fall back'),
            ), self.assertRaisesRegex(ConfigError, 'delete live_reindex.enabled'):
                workspace_resolution._resolve_workspace_config(entry, embedder_model='m')


class DiscoveredAdmissionBandTests(unittest.TestCase):
    """An embedder without qualified Stage-3 bands is a configuration fault, not a retry."""

    def test_unqualified_embedder_is_not_relabelled_as_a_transient_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = types.SimpleNamespace(
                repo_root=Path(tmp),
                embedder_model='unqualified/embedder',
                admission_report=types.SimpleNamespace(discovery_inventory=object()),
            )
            with self.assertRaisesRegex(ValueError, 'no qualified Stage-3 admission bands'):
                build_ingest._reconcile_discovered_admission(config, 'docs/a.md', present=True)


class DiscoveryInventoryPublicationTests(unittest.TestCase):
    """A build may publish only the candidate snapshot admission evaluated."""

    def test_authoritative_build_refuses_a_missing_admission_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = types.SimpleNamespace(
                repo_root=Path(tmp),
                discovery_inventory=None,
                discovery_snapshot_required=True,
            )

            with self.assertRaises(discovery.DiscoveryInputsChangedError):
                discovery._validated_discovery_inventory(config)

    def test_late_candidate_after_admission_refuses_publication(self):
        from daecore.admission.discovery import capture_discovery_inventory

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

            with self.assertRaises(discovery.DiscoveryInputsChangedError):
                discovery._validated_discovery_inventory(config)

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
            config = workspace_resolution._autodetect_workspace_config(
                root,
                embed_for_admission=True,
            )
            self.assertIsNotNone(config)
            snapshot_store = config.discovery_content_snapshot_store
            self.assertIsNotNone(snapshot_store)
            snapshot_paths = snapshot_store.source_mapping(root)
            self.assertTrue(snapshot_paths)
            self.assertTrue(all(path.is_file() for path in snapshot_paths.values()))

            real_collect = build_ingest._collect_source_chunks

            def mutate_during_collection(cfg, source):
                guide.write_text(transient, encoding='utf-8')
                return real_collect(cfg, source)

            with mock.patch.object(
                build_ingest,
                '_collect_source_chunks',
                side_effect=mutate_during_collection,
            ):
                chunks = build_ingest._collect_chunks(config)
            frontmatter, head = build_ingest._doc_frontmatter(
                config,
                'docs/guide.md',
                {},
            )
            config = discovery._release_discovery_content_snapshot(config)
            self.assertTrue(snapshot_store.closed)
            guide.write_text(original, encoding='utf-8')

            rendered = '\n'.join(chunk['content'] for chunk in chunks)
            self.assertIn('Operator-authored procedure from snapshot A', rendered)
            self.assertNotIn('Content B must never enter', rendered)
            self.assertEqual(frontmatter.get('type'), 'decision')
            self.assertIn('Operator-authored procedure from snapshot A', head)
            with self.assertRaises(discovery.DiscoveryInputsChangedError):
                build_ingest._collect_chunks(config)
            discovery._validated_discovery_inventory(config)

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
            # Run the admission/snapshot path with deterministic vectors. This
            # test proves byte custody, not the released model's relevance.
            with mock.patch.object(embedders, 'make_admission_embedder', return_value=_RecordingEmbedder(3)):
                config = workspace_resolution._resolve_workspace_config(
                    entry,
                    embedder_model=storage.EMBED_MODEL,
                    embed_for_admission=True,
                )
            self.assertIsNotNone(config)

            real_collect = build_ingest._collect_source_chunks

            def mutate_during_collection(cfg, source):
                events.write_text(transient, encoding='utf-8')
                return real_collect(cfg, source)

            with mock.patch.object(
                build_ingest,
                '_collect_source_chunks',
                side_effect=mutate_during_collection,
            ):
                chunks = build_ingest._collect_chunks(config)
            config = discovery._release_discovery_content_snapshot(config)
            events.write_text(original, encoding='utf-8')

            rendered = '\n'.join(chunk['content'] for chunk in chunks)
            self.assertIn('ORIGINAL_SNAPSHOT', rendered)
            self.assertNotIn('TRANSIENT_BUILD_BYTES', rendered)
            discovery._validated_discovery_inventory(config)

    def test_late_glob_match_cannot_enter_frozen_source_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            (docs / 'a.md').write_text('# A\n\nApproved source.\n', encoding='utf-8')
            late = docs / 'late.md'
            config = workspace_resolution._autodetect_workspace_config(
                root,
                embed_for_admission=True,
            )
            self.assertIsNotNone(config)
            real_collect = build_ingest._collect_source_chunks

            def add_late_during_collection(cfg, source):
                late.write_text(
                    '# Late\n\nLATE_TRANSIENT_BYTES\n',
                    encoding='utf-8',
                )
                return real_collect(cfg, source)

            with mock.patch.object(
                build_ingest,
                '_collect_source_chunks',
                side_effect=add_late_during_collection,
            ):
                chunks = build_ingest._collect_chunks(config)
            late.unlink()
            try:
                rendered = '\n'.join(chunk['content'] for chunk in chunks)
                self.assertNotIn('LATE_TRANSIENT_BYTES', rendered)
                discovery._validated_build_source_plan(config)
            finally:
                discovery._release_discovery_content_snapshot(config)
            discovery._validated_discovery_inventory(config)

    def test_hot_path_resolution_does_not_retain_candidate_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            (docs / 'guide.md').write_text('# Guide\n\nStable notes.\n', encoding='utf-8')

            config = workspace_resolution._autodetect_workspace_config(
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
            config = workspace_resolution._resolve_workspace_config(
                entry,
                embedder_model=storage.EMBED_MODEL,
                embed_for_admission=True,
            )
            self.assertIsNotNone(config)
            real_collect = build_ingest._collect_source_chunks

            def mutate_during_collection(cfg, source):
                note.write_text(transient, encoding='utf-8')
                return real_collect(cfg, source)

            with mock.patch.object(
                build_ingest,
                '_collect_source_chunks',
                side_effect=mutate_during_collection,
            ):
                chunks = build_ingest._collect_chunks(config)
            note.write_text(original, encoding='utf-8')
            try:
                rendered = '\n'.join(chunk['content'] for chunk in chunks)
                self.assertIn('DECLARED_NON_WALKER_A', rendered)
                self.assertNotIn('DECLARED_NON_WALKER_B', rendered)
                discovery._validated_build_source_plan(config)
            finally:
                discovery._release_discovery_content_snapshot(config)
            discovery._validated_discovery_inventory(config)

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
            config = workspace_resolution._resolve_workspace_config(
                entry,
                embedder_model=storage.EMBED_MODEL,
                embed_for_admission=True,
            )
            self.assertIsNotNone(config)

            self.assertEqual(
                len(config.discovery_content_snapshot_store.source_inventory),
                1,
            )
            discovery._validated_build_source_plan(config)
            discovery._release_discovery_content_snapshot(config)


class ConcurrentWriterSafetyTests(unittest.TestCase):
    """The generational replacement for `_atomic_swap_index` (since
    deleted), which handled a rename-over-the-serving-file design: on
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


class EmbedProviderFilterTests(unittest.TestCase):
    """`_embed_providers_for_model` — registry exclusions on the embed path."""

    def test_registered_model_keeps_qualified_cuda(self):
        from daecore.retrieval import embedders

        filtered = embedders._embed_providers_for_model(
            'daecore/embeddinggemma-300m-memory-ft-v2',
            ['CUDAExecutionProvider', 'CPUExecutionProvider'],
        )
        self.assertEqual(filtered, ['CUDAExecutionProvider', 'CPUExecutionProvider'])

    def test_unspecced_model_keeps_cuda(self):
        from daecore.retrieval import embedders

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.assertEqual(
            embedders._embed_providers_for_model('daecore/bge-base-lora', providers),
            providers,
        )


if __name__ == '__main__':
    unittest.main()
