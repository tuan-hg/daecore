"""Check publication recovery, search integrity and ownership of memory outbox obligations."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.retrieval import embedders, rebuild
from daecore.storage.index import connections, metadata
from daecore.storage.index import generations as gens_mod
from daecore.storage.index.pointer import read_pointer
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
)
from tests._helpers.workspace_registry import register_workspace

pytestmark = pytest.mark.usefixtures(
    # Index builds reach guarded writers that refuse without an admitted operation.
    'index_and_store_write_authority',
    'isolated_daecore_home',
    'model_free_release',
)

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def close(self):
        """Publication fixtures own no native model allocation."""


def _make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")


def _entry(wsid: str, root: Path, name: str) -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
        added_at="2026-06-13T00:00:00Z",
    )


def _sync_stanzas() -> None:
    """One declared-docs stanza per registered workspace."""
    from daecore.workspace.registry import load_registry as _load_registry
    from tests._authority_fixtures import (
        docs_source_stanza,
        sync_authority_with_registry,
    )
    sync_authority_with_registry({
        entry.workspace_id: docs_source_stanza(entry.workspace_id)
        for entry in _load_registry().workspaces
    })


def _write_doc(root: Path, name: str, body: str) -> Path:
    path = root / "docs" / name
    path.write_text(body, encoding="utf-8")
    return path


def _one_workspace(tmp_path) -> tuple:
    root = tmp_path / "repo-a"
    _make_workspace(
        root,
        doc_name="a.md",
        body="# Alpha\n\nThe alpha document with enough body content for the "
             "section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    return root, load_config(repo_root=root)


def _build(cfg, *, after_flip=None, allow_empty=False, **kwargs):
    """Build globally, optionally acting in the POST-flip window.

    ``after_flip`` runs the instant the pointer names the new generation and
    before post-flip reconciliation observes it -- the window a crash or a late
    edit occupies. ``allow_empty`` sets the operator override that authorizes a
    build to reduce a populated index to nothing.
    """
    real_commit = gens_mod.commit_generation

    def _wrapped_commit(base, built, **commit_kwargs):
        # Forward the production call shape verbatim (encryption_key included)
        # so the wrapper never masks a commit-boundary signature change.
        pointer = real_commit(base, built, **commit_kwargs)
        if after_flip is not None:
            after_flip()
        return pointer

    with mock.patch.dict(os.environ), \
            mock.patch.object(
                embedders, "make_embedder", return_value=_FakeEmbedder()
            ), \
            mock.patch.object(gens_mod, "commit_generation", _wrapped_commit):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        if allow_empty:
            os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
        else:
            os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
        return rebuild.build_global_index(cfg, load_registry(), **kwargs)


def _retrieval_inspection(cfg):
    """Inspect the served generation through Doctor's production owner."""
    from daecore.retrieval.assurance_provider import (
        inspect_retrieval_generation_full,
    )
    from daecore.security.key_material import resolve_master

    master = resolve_master()
    return inspect_retrieval_generation_full(cfg, master.key)


def test_wordless_sample_still_checks_dense_search(tmp_path):
    root, cfg = _one_workspace(tmp_path)
    _write_doc(root, "a.md", "a b c d e f g h i j k l m n o p q r s t u v w x y z\n" * 3)
    _build(cfg)
    report = _retrieval_inspection(cfg)
    assert report.chunk_count > 0
    assert report.functional_probe_faults == 0
    assert report.functional_probes == 1


@pytest.mark.parametrize('damage', ['pending', 'missing_state', 'component'])
def test_full_inspection_counts_keyword_damage_and_finishes_other_checks(tmp_path, damage):
    _root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    conn = connections.open_db(cfg.index_path)
    try:
        if damage == 'pending':
            conn.execute('INSERT INTO lexical_pending SELECT atom_id,text_sha256,0 FROM search_atoms LIMIT 1')
        elif damage == 'missing_state':
            conn.execute('DELETE FROM lexical_state')
        else:
            for name, page, length in conn.execute("SELECT name,page,length FROM lexical_pages WHERE name LIKE '%.term'").fetchall():
                ref = conn.payloads.stage(bytes(length))
                conn.execute('UPDATE lexical_pages SET reference=? WHERE name=? AND page=?', (ref, name, page))
            conn.payloads.flush()
        # Simulate committed damage outside the owning publication hook.
        conn.execute('COMMIT')
    finally:
        conn.close()
    report = _retrieval_inspection(cfg)
    assert report.fts_faults >= 1
    assert report.chunk_count > 0 and report.ledger_workspaces > 0
    assert report.config_hash_faults == 0
    assert report.functional_probe_faults >= 1
    # Incomplete keyword coverage makes the daemon refuse; corrupt pages surface only here.
    assert report.index_faults == int(damage != 'component')


@pytest.mark.parametrize('depth', ['quick', 'full'])
@pytest.mark.parametrize('fault', ['embedding-identity', 'embedder-model', 'payload-binding'])
def test_doctor_reports_a_generation_the_installed_models_cannot_serve(tmp_path, depth, fault):
    """A generation serving refuses as an index fault is the same fault to Doctor."""
    from daecore.retrieval.assurance_provider import inspect_retrieval_generation
    from daecore.security.key_material import resolve_master

    _root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    conn = connections.open_db(cfg.index_path)
    try:
        if fault == 'payload-binding':
            conn.execute('DELETE FROM shared_payloads')
        else:
            metadata.set_meta(conn, *{'embedding-identity': ('embed_compat_contract', 'another.release.v1'),
                                      'embedder-model': ('embedder_model', 'another-embedder')}[fault])
        conn.commit()
    finally:
        conn.close()
    report = _retrieval_inspection(cfg) if depth == 'full' else inspect_retrieval_generation(cfg, resolve_master().key)
    assert report.index_faults == 1
    assert (report.payload_faults == 1) is (fault == 'payload-binding')
    # A layout that still reads keeps every other full check running.
    assert (report.chunk_count is not None) is (depth == 'full' and fault != 'payload-binding')


def test_a_corpus_only_build_does_not_create_an_empty_memory_store(tmp_path):
    from daecore.paths import store_on_disk
    from daecore.reconcile import plan_current

    _root, cfg = _one_workspace(tmp_path)

    _build(cfg)

    assert store_on_disk() is False
    # A fresh build owes no migration, and planning one never provisions an
    # empty memory authority.
    assert plan_current(cfg) == ()
    assert store_on_disk() is False


def test_completion_leaves_real_outbox_obligations_untouched(tmp_path):
    # Completion owns the generation handoff. The projection worker owns acknowledgments.
    from contextlib import closing

    from daecore.memory.store import MemoryStore

    _root, cfg = _one_workspace(tmp_path)
    store = MemoryStore(cfg)
    store.remember(
        "Durable note: the projection outbox is the worker's ledger, never the "
        "corpus reconcile's to drain.",
    )
    store.close()
    observed: dict[str, int] = {}

    def _snapshot_outbox() -> int:
        with closing(MemoryStore(cfg)) as reader:
            return int(reader.read_identity_snapshot()["projection_outbox_count"])

    _build(cfg, after_flip=lambda: observed.update(before=_snapshot_outbox()))

    assert "before" in observed, "the post-flip window must have been entered"
    assert observed["before"] > 0, (
        "the oracle is only meaningful with a pending obligation to consume; "
        f"observed {observed['before']}"
    )
    assert _snapshot_outbox() == observed["before"], (
        "post-flip completion must never consume a canonical projection "
        "obligation"
    )



def test_doctor_reports_a_switch_that_still_owes_completion(tmp_path, monkeypatch):
    from daecore.testing import crashpoints

    _root, config = _one_workspace(tmp_path)
    real_crashpoint = crashpoints.crashpoint

    def stop(name, *args, **kwargs):
        if name == 'ledger-publication-switched':
            raise InterruptedError('stopped after switching')
        return real_crashpoint(name, *args, **kwargs)

    with monkeypatch.context() as during:
        during.setattr(crashpoints, 'crashpoint', stop)
        with pytest.raises(InterruptedError, match='stopped after switching'):
            _build(config)
    published = read_pointer(config.index_path)
    assert _retrieval_inspection(config).publication_faults == 1
    assert rebuild.complete_interrupted_publication(config, load_registry()).complete
    assert read_pointer(config.index_path) == published
    assert _retrieval_inspection(config).publication_faults == 0
