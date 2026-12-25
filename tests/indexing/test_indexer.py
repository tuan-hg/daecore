"""Atomic global builds and reranker import-path regressions.

The generational build/install primitives (`daecore.storage.index.generations`)
are exercised independently of the full embed-and-write pipeline so the suite
runs with deterministic embedding doubles and real vector storage.
"""
import tempfile
from pathlib import Path

import pytest

from daecore.retrieval import embedders
from daecore.retrieval.build import global_build
from daecore.storage.index import pointer
from daecore.storage.index.generations import candidates, publication

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def _build_index_with_chunks(db_path: Path, n: int) -> None:
    """Hand-build a minimal encrypted chunks table + N rows.

    Written through the storage boundary because the runtime accepts
    encrypted generations only — a plaintext header fails the commit-time
    verification gate. The table stays minimal: these tests exercise the
    generation install mechanics, not the chunks schema.
    """
    from daecore.storage.index import connections
    conn = connections.open_db(str(db_path))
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
    from daecore.storage.index import connections
    conn = connections.open_db(str(db_path))
    try:
        return conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
    finally:
        conn.close()


class GenerationalBuildSafetyTests:
    """The generational replacement for the retired in-place
    snapshot/restore-on-failure mechanics (`_maybe_snapshot_existing_index`
    / `_restore_index_snapshot`, since deleted).

    A build never mutates the serving file: `begin_generation`
    reserves a fresh `index.db.gen-NNNN` target, the write lands there, and
    `commit_generation` installs it with one atomic pointer-file replace
    (`daecore.storage.index.generations.publication`). A failed build never touches the
    prior generation at all — there is nothing to restore, because nothing
    was ever overwritten in place. `discard_generation` best-effort-removes
    the FAILED target (+ its WAL/SHM sidecars) so it doesn't accrete as an
    orphan; the janitor and the next build also sweep it.
    """

    def test_no_pointer_resolves_to_base_path(self):
        # Analog of test_no_file_no_snapshot: nothing built yet -> nothing to
        # lose, no pointer installed, resolution is a pass-through.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            assert pointer.resolve_index_path(base) == base

    def test_first_commit_installs_pointer_without_writing_base_path(self):
        # Analog of test_chunks_present_snapshot_created (something real to
        # preserve): the build lands in a generation file and is installed by
        # pointer flip — the bare logical filename is never written at all
        # (no rename-over, no in-place mutation to protect).
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            target = candidates.begin_generation(base)
            _build_index_with_chunks(target, n=3)
            publication.commit_generation(base, target)

            assert not base.exists(), 'the bare base filename is never written'
            resolved = pointer.resolve_index_path(base)
            assert resolved == target
            assert _count_chunks(resolved) == 3

    def test_failed_build_discards_target_leaves_serving_generation_untouched(self):
        # Analog of test_restore_replaces_corrupt_with_backup, reframed: the
        # serving generation lives at a DIFFERENT path than a subsequent
        # build's target, so a destructive/partial rebuild can never land on
        # it in the first place — there is nothing to restore, only an
        # orphaned target to discard.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            gen1 = candidates.begin_generation(base)
            _build_index_with_chunks(gen1, n=5)
            publication.commit_generation(base, gen1)

            gen2 = candidates.begin_generation(base)
            _build_index_with_chunks(gen2, n=0)  # simulate a destructive partial build
            global_build.discard_generation(gen2)  # the failure-path cleanup

            assert not gen2.exists(), 'the failed generation must be discarded'
            resolved = pointer.resolve_index_path(base)
            assert resolved == gen1, 'the pointer must still name the prior good generation'
            assert _count_chunks(resolved) == 5, 'the serving generation must be untouched by the failed build'

    def test_discard_generation_clears_stale_wal_and_shm_sidecars(self):
        # Analog of test_restore_clears_stale_wal_sidecars: a failed build can
        # leave -wal/-shm sidecars next to its (never-installed) target; the
        # discard helper must clear all three so no orphan accretes.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            target = candidates.begin_generation(base)
            _build_index_with_chunks(target, n=6)
            wal = Path(str(target) + '-wal')
            shm = Path(str(target) + '-shm')
            wal.write_bytes(b'stale-wal-frame')
            shm.write_bytes(b'stale-shm')

            global_build.discard_generation(target)

            assert not target.exists()
            assert not wal.exists(), 'discard must clear the -wal sidecar'
            assert not shm.exists(), 'discard must clear the -shm sidecar'






class RerankerImportPathTests:
    """Reranker module path uses `daecore.<name>`, not bare `<name>`.

    The searcher's reranker load (and adjacent paths) once used bare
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
        from daecore.inference.roles import lora_reranker
        assert hasattr(lora_reranker, 'make_reranker')
        assert hasattr(lora_reranker, 'LoraOnnxReranker')

    def test_managed_embedder_exposes_factory(self):
        # `make_embedder` is the entry point that searcher / cli /
        # server all import. It MUST be on `daecore.retrieval.embedders` (not just on
        # bare `embedders`) for installed-package mode to work.
        assert hasattr(embedders, 'make_embedder')

    def test_retrieval_imports_use_qualified_paths(self):
        """Read the searcher and reranker lifetime sources and require all
        internal-module imports use the `daecore.` prefix. Cheap regression
        guard against a future re-introduction of the bare-import bug."""
        from daecore.retrieval import reranking, searcher
        src = ''.join(Path(module.__file__).read_text(encoding='utf-8') for module in (searcher, reranking))
        # Negative match: bare `from indexer import` or `from
        # lora_reranker import` must not appear at the top of the file.
        bad_patterns = (
            'from indexer import',
            'from lora_reranker import',
            'from lora_embedder import',
            'from storage import',
        )
        for pattern in bad_patterns:
            assert pattern not in src, (f'retrieval imports {pattern!r} without the daecore. '
                f'prefix; will break in installed-package mode')


class ManagedRerankerTokenizerTests:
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
        from daecore.inference.roles import lora_reranker
        src = Path(lora_reranker.__file__).read_text(encoding='utf-8')
        assert 'from transformers' not in src
        assert 'import transformers' not in src
        assert 'from tokenizers import Tokenizer' in src






class ConcurrentWriterSafetyTests:
    """The generational replacement for `_atomic_swap_index` (since
    deleted), which handled a rename-over-the-serving-file design: on
    Windows, a serving daemon holding the target open would block the rename,
    so the old code stopped the daemon under an update lock and retried: a
    workaround for a failure class the generational design retires entirely.

    A build installs by writing a NEW generation file and flipping
    the pointer — the serving file is a DIFFERENT path and is never opened
    for write, so a concurrent reader (a live daemon's searcher connection)
    holding the OLD generation open can never block, and never needs to be
    stopped/restarted, for the new generation to install successfully.
    """

    def test_commit_survives_a_concurrent_reader_holding_the_serving_generation_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            gen1 = candidates.begin_generation(base)
            _build_index_with_chunks(gen1, n=2)
            publication.commit_generation(base, gen1)

            # Stand-in for a live daemon's searcher connection: held open for
            # the ENTIRE next build+install below.
            from daecore.storage.index import connections
            reader = connections.open_db(str(gen1))
            try:
                gen2 = candidates.begin_generation(base)
                _build_index_with_chunks(gen2, n=4)
                publication.commit_generation(base, gen2)  # must not raise or touch gen1

                # The reader's already-open handle is unaffected: still its
                # own generation's original row count, not truncated/replaced.
                count = reader.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
                assert count == 2, "the concurrent reader's open file must be untouched"
            finally:
                reader.close()

            resolved = pointer.resolve_index_path(base)
            assert resolved == pointer.generation_path(base, 2)
            assert gen1.exists(), 'the prior generation survives one build cycle'

    def test_new_generation_install_never_renames_or_deletes_the_prior_file(self):
        # Analog of test_swap_succeeds_without_touching_the_daemon: the happy
        # path never touches anything but the target file and the pointer.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'index.db'
            gen1 = candidates.begin_generation(base)
            _build_index_with_chunks(gen1, n=1)
            publication.commit_generation(base, gen1)
            gen1_bytes_before = gen1.read_bytes()

            gen2 = candidates.begin_generation(base)
            _build_index_with_chunks(gen2, n=1)
            publication.commit_generation(base, gen2)

            assert gen1.exists(), 'install must not delete the prior generation'
            assert gen1.read_bytes() == gen1_bytes_before, 'install must not rewrite the prior generation file'


class EmbedProviderFilterTests:
    """`embed_providers_for_model` — registry exclusions on the embed path."""

    def test_registered_model_keeps_qualified_cuda(self):

        filtered = embedders.embed_providers_for_model(
            'daecore/embeddinggemma-300m-memory-ft-v2',
            ['CUDAExecutionProvider', 'CPUExecutionProvider'],
        )
        assert filtered == ['CUDAExecutionProvider', 'CPUExecutionProvider']

    def test_unspecced_model_keeps_cuda(self):

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        assert embedders.embed_providers_for_model('daecore/bge-base-lora', providers) == providers
