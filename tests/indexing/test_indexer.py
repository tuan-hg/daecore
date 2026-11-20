"""Atomic global builds and reranker import-path regressions.

The generational build/install primitives (`daecore.storage.index.generations`)
are exercised independently of the full embed-and-write pipeline so the suite
runs with deterministic embedding doubles and real vector storage.
"""
import json
import tempfile
import types
from pathlib import Path
from unittest import mock

import pytest

from daecore.retrieval import (
    embedders,
    workspace_resolution,
)
from daecore.retrieval.build import (
    discovery,
    global_build,
)
from daecore.retrieval.build import ingest as build_ingest
from daecore.retrieval.build import source as build_source
from daecore.retrieval.workspace_admission import AdmissionPass, WorkspaceAdmission
from daecore.storage.index import generations as gens
from daecore.storage.index import model_policy, pointer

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
    (`daecore.storage.index.generations`). A failed build never touches the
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
            target = gens.begin_generation(base)
            _build_index_with_chunks(target, n=3)
            gens.commit_generation(base, target)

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
            gen1 = gens.begin_generation(base)
            _build_index_with_chunks(gen1, n=5)
            gens.commit_generation(base, gen1)

            gen2 = gens.begin_generation(base)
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
            target = gens.begin_generation(base)
            _build_index_with_chunks(target, n=6)
            wal = Path(str(target) + '-wal')
            shm = Path(str(target) + '-shm')
            wal.write_bytes(b'stale-wal-frame')
            shm.write_bytes(b'stale-shm')

            global_build.discard_generation(target)

            assert not target.exists()
            assert not wal.exists(), 'discard must clear the -wal sidecar'
            assert not shm.exists(), 'discard must clear the -shm sidecar'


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
        from daecore.retrieval import embedders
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


class RefreshScopeLabelTests:
    """The --all/global build labels the 'detecting relevant files' spinner
    'all workspaces'; the single-workspace build leaves it None so the spinner
    names the workspace dir (`scope_label or root.name`). Pins the threading
    from `resolve_workspace_config` into `autodetect_workspace_config`.
    """

    def _fake_entry(self, root):
        from tests._authority_fixtures import write_stanzas
        write_stanzas({'ws-1': ''})  # a source-less stanza -> discovery path
        return types.SimpleNamespace(root_path=root, workspace_id='ws-1')

    def test_resolve_forwards_scope_label_to_autodetect(self):
        with tempfile.TemporaryDirectory() as tmp:  # no stanza sources -> autodetect
            with mock.patch.object(
                workspace_resolution, 'autodetect_workspace_config', return_value=None,
            ) as auto:
                workspace_resolution.resolve_workspace_config(
                    self._fake_entry(tmp), embedder_model='m',
                    embed_for_admission=True, scope_label='all workspaces',
                )
            auto.assert_called_once()
            assert auto.call_args.kwargs.get('scope_label') == 'all workspaces'

    def test_resolve_defaults_scope_label_to_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                workspace_resolution, 'autodetect_workspace_config', return_value=None,
            ) as auto:
                workspace_resolution.resolve_workspace_config(
                    self._fake_entry(tmp), embedder_model='m', embed_for_admission=True,
                )
            assert auto.call_args.kwargs.get('scope_label') is None

    def test_an_invalid_authority_is_not_autodetected(self):
        from daecore.config import ConfigError
        from daecore.workspace.registry import WorkspaceEntry
        from tests._authority_fixtures import write_stanzas

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_stanzas(
                {'ws-invalid': ''},
                top_level='[daemon]\nkeep_runing = true',
            )
            entry = WorkspaceEntry(
                workspace_id='ws-invalid',
                display_name='misspelt-setting',
                root_path=str(root),
            )

            with mock.patch.object(
                workspace_resolution,
                'autodetect_workspace_config',
                side_effect=AssertionError('an invalid config must not fall back'),
            ), pytest.raises(ConfigError, match='did you mean daemon.keep_running'):
                workspace_resolution.resolve_workspace_config(entry, embedder_model='m')


class DiscoveredAdmissionBandTests:
    """An embedder without qualified Stage-3 bands is a configuration fault, not a retry."""

    def test_unqualified_embedder_is_not_relabelled_as_a_transient_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = types.SimpleNamespace(
                repo_root=Path(tmp),
                embedder_model='unqualified/embedder',
                admission_report=types.SimpleNamespace(discovery_inventory=object()),
            )
            with pytest.raises(ValueError, match='no qualified Stage-3 admission bands'):
                build_ingest.reconcile_discovered_admission(config, 'docs/a.md', present=True)


class DiscoveryInventoryPublicationTests:
    """A build may publish only the candidate snapshot admission evaluated."""

    def test_authoritative_build_refuses_a_missing_admission_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = types.SimpleNamespace(
                repo_root=Path(tmp),
                discovery_inventory=None,
                discovery_snapshot_required=True,
            )

            with pytest.raises(discovery.DiscoveryInputsChangedError):
                discovery.validated_discovery_inventory(config)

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

            with pytest.raises(discovery.DiscoveryInputsChangedError):
                discovery.validated_discovery_inventory(config)

    def test_parser_consumes_the_same_frozen_bytes_as_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            guide = docs / 'guide.md'
            original = (
                '---\ndate: 2026-01-01\n---\n# Original\n\n'
                'Operator-authored procedure from snapshot A.\n'
            )
            transient = (
                '---\ndate: 2026-02-02\n---\n# Transient\n\n'
                'Content B must never enter the candidate index.\n'
            )
            guide.write_text(original, encoding='utf-8')
            config = workspace_resolution.autodetect_workspace_config(
                WorkspaceAdmission(root, model_policy.EMBED_MODEL),
                admission_pass=AdmissionPass(embed=True),
            )
            assert config is not None
            snapshot_store = config.discovery_content_snapshot_store
            assert snapshot_store is not None
            snapshot_paths = snapshot_store.source_mapping(root)
            assert snapshot_paths
            assert all(path.is_file() for path in snapshot_paths.values())

            snapshot = config.discovery_content_snapshot_store
            source_mapping = snapshot.source_mapping

            def mutate_during_collection(root):
                guide.write_text(transient, encoding='utf-8')
                return source_mapping(root)

            with mock.patch.object(
                snapshot,
                'source_mapping',
                side_effect=mutate_during_collection,
            ):
                chunks = build_ingest.collect_chunks(config)
            frontmatter, head = build_source.doc_frontmatter(
                config,
                'docs/guide.md',
                {},
            )
            config = discovery.release_discovery_content_snapshot(config)
            assert snapshot_store.closed
            guide.write_text(original, encoding='utf-8')

            rendered = '\n'.join(chunk['content'] for chunk in chunks)
            assert 'Operator-authored procedure from snapshot A' in rendered
            assert 'Content B must never enter' not in rendered
            assert frontmatter.get('date') == '2026-01-01'
            assert 'Operator-authored procedure from snapshot A' in head
            with pytest.raises(discovery.DiscoveryInputsChangedError):
                build_ingest.collect_chunks(config)
            discovery.validated_discovery_inventory(config)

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
                config = workspace_resolution.resolve_workspace_config(
                    entry,
                    embedder_model=model_policy.EMBED_MODEL,
                    embed_for_admission=True,
                )
            assert config is not None

            snapshot = config.discovery_content_snapshot_store
            source_mapping = snapshot.source_mapping

            def mutate_during_collection(root):
                events.write_text(transient, encoding='utf-8')
                return source_mapping(root)

            with mock.patch.object(
                snapshot,
                'source_mapping',
                side_effect=mutate_during_collection,
            ):
                chunks = build_ingest.collect_chunks(config)
            config = discovery.release_discovery_content_snapshot(config)
            events.write_text(original, encoding='utf-8')

            rendered = '\n'.join(chunk['content'] for chunk in chunks)
            assert 'ORIGINAL_SNAPSHOT' in rendered
            assert 'TRANSIENT_BUILD_BYTES' not in rendered
            discovery.validated_discovery_inventory(config)

    def test_late_glob_match_cannot_enter_frozen_source_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            (docs / 'a.md').write_text('# A\n\nApproved source.\n', encoding='utf-8')
            late = docs / 'late.md'
            config = workspace_resolution.autodetect_workspace_config(
                WorkspaceAdmission(root, model_policy.EMBED_MODEL),
                admission_pass=AdmissionPass(embed=True),
            )
            assert config is not None
            snapshot = config.discovery_content_snapshot_store
            source_mapping = snapshot.source_mapping

            def add_late_during_collection(root):
                late.write_text(
                    '# Late\n\nLATE_TRANSIENT_BYTES\n',
                    encoding='utf-8',
                )
                return source_mapping(root)

            with mock.patch.object(
                snapshot,
                'source_mapping',
                side_effect=add_late_during_collection,
            ):
                chunks = build_ingest.collect_chunks(config)
            late.unlink()
            try:
                rendered = '\n'.join(chunk['content'] for chunk in chunks)
                assert 'LATE_TRANSIENT_BYTES' not in rendered
                discovery.validated_build_source_plan(config)
            finally:
                discovery.release_discovery_content_snapshot(config)
            discovery.validated_discovery_inventory(config)

    def test_hot_path_resolution_does_not_retain_candidate_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / 'docs'
            docs.mkdir()
            (docs / 'guide.md').write_text('# Guide\n\nStable notes.\n', encoding='utf-8')

            config = workspace_resolution.autodetect_workspace_config(
                WorkspaceAdmission(root, model_policy.EMBED_MODEL),
            )

            assert config is not None
            assert config.discovery_content_snapshot_store is None

    def test_declared_non_walker_source_is_snapshotted(self):
        from daecore.workspace.registry import WorkspaceEntry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # A folder the shipped ignore lines exclude, so only the declaration reaches the note.
            skipped = root / 'vendor'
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
                    'path = "vendor/note.md"'
                ),
            })
            entry = WorkspaceEntry(
                workspace_id='ws-declarednonwalker',
                display_name='declared-non-walker',
                root_path=str(root),
            )
            config = workspace_resolution.resolve_workspace_config(
                entry,
                embedder_model=model_policy.EMBED_MODEL,
                embed_for_admission=True,
            )
            assert config is not None
            snapshot = config.discovery_content_snapshot_store
            source_mapping = snapshot.source_mapping

            def mutate_during_collection(root):
                note.write_text(transient, encoding='utf-8')
                return source_mapping(root)

            with mock.patch.object(
                snapshot,
                'source_mapping',
                side_effect=mutate_during_collection,
            ):
                chunks = build_ingest.collect_chunks(config)
            note.write_text(original, encoding='utf-8')
            try:
                rendered = '\n'.join(chunk['content'] for chunk in chunks)
                assert 'DECLARED_NON_WALKER_A' in rendered
                assert 'DECLARED_NON_WALKER_B' not in rendered
                discovery.validated_build_source_plan(config)
            finally:
                discovery.release_discovery_content_snapshot(config)
            discovery.validated_discovery_inventory(config)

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
            config = workspace_resolution.resolve_workspace_config(
                entry,
                embedder_model=model_policy.EMBED_MODEL,
                embed_for_admission=True,
            )
            assert config is not None

            assert len(config.discovery_content_snapshot_store.source_inventory) == 1
            discovery.validated_build_source_plan(config)
            discovery.release_discovery_content_snapshot(config)

    def test_a_declared_source_changing_during_the_publication_check_is_drift(self):
        from daecore.file_read import FileChangedError
        from daecore.workspace.registry import WorkspaceEntry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'tests').mkdir()
            (root / 'tests' / 'note.md').write_text('# Note\n\nDeclared evidence.\n', encoding='utf-8')
            from tests._authority_fixtures import write_stanzas
            write_stanzas({
                'ws-declaredchanging': (
                    '[[workspace."ws-declaredchanging".sources]]\n'
                    'name = "declared"\n'
                    'path = "tests/note.md"'
                ),
            })
            entry = WorkspaceEntry(
                workspace_id='ws-declaredchanging',
                display_name='declared-changing',
                root_path=str(root),
            )
            config = workspace_resolution.resolve_workspace_config(
                entry,
                embedder_model=model_policy.EMBED_MODEL,
                embed_for_admission=True,
            )
            assert config is not None
            try:
                # Publication notes drift and keeps the build.
                for error in (FileChangedError('input changed while it was read'), FileNotFoundError('removed')):
                    with mock.patch('daecore.source_capture.capture_source', side_effect=error):
                        with pytest.raises(discovery.DiscoveryInputsDriftedError):
                            discovery.validated_build_source_plan(config)
                # A missing private copy is not drift: the build's own input is gone.
                for copy in config.discovery_content_snapshot_store.source_mapping(root).values():
                    copy.unlink()
                with pytest.raises(discovery.DiscoveryInputsChangedError) as refused:
                    discovery.validated_build_source_plan(config)
                assert not isinstance(refused.value, discovery.DiscoveryInputsDriftedError)
            finally:
                discovery.release_discovery_content_snapshot(config)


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
            gen1 = gens.begin_generation(base)
            _build_index_with_chunks(gen1, n=2)
            gens.commit_generation(base, gen1)

            # Stand-in for a live daemon's searcher connection: held open for
            # the ENTIRE next build+install below.
            from daecore.storage.index import connections
            reader = connections.open_db(str(gen1))
            try:
                gen2 = gens.begin_generation(base)
                _build_index_with_chunks(gen2, n=4)
                gens.commit_generation(base, gen2)  # must not raise or touch gen1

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
            gen1 = gens.begin_generation(base)
            _build_index_with_chunks(gen1, n=1)
            gens.commit_generation(base, gen1)
            gen1_bytes_before = gen1.read_bytes()

            gen2 = gens.begin_generation(base)
            _build_index_with_chunks(gen2, n=1)
            gens.commit_generation(base, gen2)

            assert gen1.exists(), 'install must not delete the prior generation'
            assert gen1.read_bytes() == gen1_bytes_before, 'install must not rewrite the prior generation file'


class EmbedProviderFilterTests:
    """`embed_providers_for_model` — registry exclusions on the embed path."""

    def test_registered_model_keeps_qualified_cuda(self):
        from daecore.retrieval import embedders

        filtered = embedders.embed_providers_for_model(
            'daecore/embeddinggemma-300m-memory-ft-v2',
            ['CUDAExecutionProvider', 'CPUExecutionProvider'],
        )
        assert filtered == ['CUDAExecutionProvider', 'CPUExecutionProvider']

    def test_unspecced_model_keeps_cuda(self):
        from daecore.retrieval import embedders

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        assert embedders.embed_providers_for_model('daecore/bge-base-lora', providers) == providers
