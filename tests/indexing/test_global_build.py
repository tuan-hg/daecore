"""End-to-end build of the shared global multi-workspace index.

Exercises `build_global_index` over encrypted vector storage with a patched
deterministic embedder + no classifier (unit builds must never load a real
model). The load-bearing invariant: a full rebuild reconstructs every
registered workspace, so absorbing B can never drop A.
"""
from __future__ import annotations

import json
import os
import re
import sys
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.inference.roles import classifier as classifier_role
from daecore.retrieval import embedders, freshness, ingest_governor, rebuild, workspace_resolution
from daecore.retrieval.build import discovery as discovery_module
from daecore.retrieval.build import global_build
from daecore.storage.index import connections, metadata
from daecore.storage.index.generations import GenerationCandidateExistsError
from daecore.storage.index.pointer import generation_path, read_pointer
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream
from tests.indexing.build.equivalence import assert_semantic_equivalent

pytestmark = pytest.mark.usefixtures(
    # Run every test in this module under the registered store+index write capability; index builds
    # and store seeding reach guarded writers that refuse without an admitted operation.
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


def _chunks_by_workspace(index_path: Path) -> dict[str, int]:
    # build_global_index installs generationally (index.db.gen-NNNN + pointer
    # flip) and encrypts fresh installs. The storage boundary resolves both the
    # pointer and the installation-global index key.
    conn = connections.open_db(index_path)
    try:
        return {
            wsid: n
            for wsid, n in conn.execute(
                "SELECT workspace_id, COUNT(*) FROM chunks "
                "WHERE memory_id IS NULL GROUP BY workspace_id"
            )
        }
    finally:
        conn.close()


def _build_global(global_config, registry, *, cold=False, make_embedder=None, **options):
    make_embedder = make_embedder or mock.Mock(return_value=_FakeEmbedder())
    with mock.patch.dict(os.environ), mock.patch.object(embedders, "make_embedder", make_embedder):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        return rebuild.build_global_index(global_config, registry, cold=cold, **options)


def _single_workspace(tmp_path, documents):
    root = tmp_path / "repo-a"
    for name, body in documents.items():
        _make_workspace(root, doc_name=name, body=body)
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    return load_config(repo_root=root)


@pytest.mark.parametrize('caller', ['foreground', 'workspace', 'daemon', 'maintenance'])
def test_build_callers_enter_once_under_the_generation_lease(tmp_path, monkeypatch, caller):
    from daecore.inference.model import registry as model_registry
    from daecore.inference.residency import ResidencyMode
    from daecore.retrieval import rebuild, resource_posture
    from daecore.server.lifecycle import ServingContext
    from daecore.storage.index import file_ledger, generations

    config = _single_workspace(tmp_path, {'a.md': '# A\n\nA decision and its reasons.\n'})
    base = config.index_path
    _build_global(config, load_registry())
    served = read_pointer(base)
    real_lease = generations.generation_lease
    with real_lease(base), closing(connections.open_db(served.path)) as conn:
        file_ledger.mark(conn, 'ws-a', {'docs/a.md': 'read'}, '2026-11-25T12:00:00Z')
        conn.commit()
        pending = file_ledger.read_file(conn, 'ws-a', 'docs/a.md')
        assert pending.pending == 'read'

    acquire = mock.Mock(wraps=real_lease)
    monkeypatch.setattr(generations, 'generation_lease', acquire)
    leased_build = rebuild.rebuild_index_leased
    scopes = []

    def build_under_lease(*args, workspace=None, **options):
        with pytest.raises(generations.GenerationLeaseHeldError), real_lease(base):
            pytest.fail('the caller entered the build without its lease')
        scopes.append(workspace.workspace_id if workspace is not None else None)
        return leased_build(*args, workspace=workspace, **options)

    monkeypatch.setattr(rebuild, 'rebuild_index_leased', build_under_lease)
    before_publish = mock.Mock()
    if caller == 'daemon':
        monkeypatch.setattr(model_registry, 'register_embed_model', lambda _model: None)
        monkeypatch.setattr(resource_posture, 'decide_daemon_build_residency',
                            lambda _config: mock.Mock(mode=ResidencyMode.SEQUENTIAL))

    def run():
        if caller == 'daemon':
            with ServingContext(config) as serving:
                return serving.index_rebuilds.rebuild()
        if caller == 'maintenance':
            return rebuild.rebuild_in_maintenance(config, before_publish=before_publish)
        return rebuild.rebuild_index(config, load_registry(), workspace_id='ws-a' if caller == 'workspace' else None)

    with real_lease(base):
        if caller == 'daemon':
            assert run() is False
        else:
            with pytest.raises(generations.GenerationLeaseHeldError):
                run()
        acquire.assert_called_once_with(base)
        assert scopes == []
        before_publish.assert_not_called()
        assert read_pointer(base) == served
        with closing(connections.open_db_readonly(served.path)) as conn:
            assert file_ledger.read_file(conn, 'ws-a', 'docs/a.md') == pending

    acquire.reset_mock()
    result = run()
    if caller == 'daemon':
        assert result is True
    else:
        assert 'publication_incomplete' not in result
    acquire.assert_called_once_with(base)
    assert scopes == ['ws-a' if caller == 'workspace' else None]
    published = read_pointer(base)
    assert published.generation == served.generation + 1
    if caller == 'maintenance':
        before_publish.assert_called_once_with(published.path)


def test_global_build_persists_the_canonical_freshness_signature(tmp_path):
    repo = tmp_path / "repo"
    _make_workspace(
        repo,
        doc_name="fresh.md",
        body="# Fresh\n\nA complete global build must read as fresh immediately.\n",
    )
    register_workspace(_entry("ws-fresh", repo, "repo"))
    _sync_stanzas()
    cfg = load_config(repo_root=repo)

    _build_global(cfg, load_registry())

    conn = connections.open_db(cfg.index_path)
    try:
        assert metadata.get_meta(conn, "config_hash") == cfg.registry_signature
        assert metadata.get_meta(conn, "resumable_build_receipt") is None
        build_metrics = json.loads(
            metadata.get_meta(conn, "last_candidate_build_metrics") or "null"
        )
        assert build_metrics["schema_version"] == (
            "daecore.candidate-build-metrics.v3"
        )
        assert build_metrics["candidate_adopted"] is False
        # No private CHECKPOINT table survives publication. `build_publication`
        # is deliberately exempt: it is publication-lifecycle state, kept out of
        # finalize's drop list so a crash after the pointer flip is detectable
        # from the served generation's own incomplete phase.
        assert conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name LIKE 'build_%' "
            "AND name != 'build_publication'"
        ).fetchone()[0] == 0
        assert metadata.get_meta(conn, "publication_evidence") is not None
    finally:
        conn.close()
    assert freshness.index_is_stale(cfg) is False


def _sync_refreshes() -> list[tuple[bool, str | None]]:
    """The refreshes one `daecore sync` catch-up asks for, without running them."""
    from daecore.sync.catchup import catch_up_all

    refreshed = []
    lanes = catch_up_all(
        refresh=lambda entry: refreshed.append(
            (entry is None, None if entry is None else entry.workspace_id),
        ) or 0,
    )
    assert all(lane.ok for lane in lanes if lane.family == "corpus")
    return refreshed


def test_sync_refreshes_only_the_workspace_edited_since_the_build(tmp_path):
    roots = {}
    for wsid, name in (("ws-a", "alpha"), ("ws-b", "beta")):
        roots[wsid] = tmp_path / name
        _make_workspace(roots[wsid], doc_name=f"{name}.md", body=f"# {name}\n\nThe {name} workspace's document.\n")
        register_workspace(_entry(wsid, roots[wsid], name))
    _sync_stanzas()
    _build_global(load_config(repo_root=roots["ws-a"]), load_registry())

    assert _sync_refreshes() == []
    edited = roots["ws-b"] / "docs" / "beta.md"
    edited.write_text("# beta\n\nEdited after the build.\n", encoding="utf-8")
    later = edited.stat().st_mtime + 5
    os.utime(edited, (later, later))
    assert _sync_refreshes() == [(False, "ws-b")]


@pytest.mark.parametrize("change", [
    "new-folder-document", "backdated-edit", "declared-only-edit", "parser-rules", "chunking-rules",
    "source-settings", "stale-index",
])
def test_sync_notices_what_a_whole_build_would_change(tmp_path, monkeypatch, change):
    from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry

    repo = tmp_path / "repo"
    _make_workspace(repo, doc_name="a.md", body="# A\n\nExisting source content.\n")
    register_workspace(_entry("ws-a", repo, "repo"))
    if change == "declared-only-edit":
        # Without discovery, the declared sources alone decide what is indexed.
        sync_authority_with_registry({
            "ws-a": docs_source_stanza("ws-a") + '\n[workspace."ws-a".discovery]\ncascade = false\n',
        })
    else:
        _sync_stanzas()
    _build_global(load_config(repo_root=repo), load_registry())
    assert _sync_refreshes() == []

    edited = repo / "docs" / "a.md"
    if change in {"backdated-edit", "declared-only-edit"}:
        stamp = edited.stat().st_mtime
        edited.write_text("# A\n\nEdited after the build.\n", encoding="utf-8")
        # A backdated edit keeps its old time; only its content shows the change.
        when = stamp if change == "backdated-edit" else stamp + 5
        os.utime(edited, (when, when))
    elif change == "stale-index":
        monkeypatch.setattr(freshness, "index_is_stale", lambda _config: True)
    elif change == "new-folder-document":
        # Outside every declared source; discovery admits it on a whole build.
        (repo / "design").mkdir()
        (repo / "design" / "new.md").write_text(
            "# Architecture\n\n## Reliability\n\nThe design keeps a durable receipt before replacing data.\n",
            encoding="utf-8",
        )
    elif change == "parser-rules":
        from daecore import parsers

        monkeypatch.setattr(parsers, "PARSER_CONTRACT_VERSION", parsers.PARSER_CONTRACT_VERSION + 1)
    elif change == "chunking-rules":
        from daecore.chunking import contract

        monkeypatch.setattr(contract, "CHUNKING_CONTRACT_VERSION", contract.CHUNKING_CONTRACT_VERSION + 1)
    else:
        sync_authority_with_registry({"ws-a": docs_source_stanza("ws-a", name="renamed_documents")})

    assert _sync_refreshes() == [(False, "ws-a")]


@BROKEN_STREAM_ERRORS
def test_a_dead_stderr_never_hides_a_stale_index(tmp_path, monkeypatch, stream_error):
    # Daemon warm-up runs this check, and it notes the changed configuration on
    # stderr; losing that note must not fail the check.
    repo = tmp_path / "repo"
    _make_workspace(repo, doc_name="a.md", body="# A\n\nIndexed before the next workspace arrived.\n")
    register_workspace(_entry("ws-a", repo, "repo"))
    _sync_stanzas()
    _build_global(load_config(repo_root=repo), load_registry())
    other = tmp_path / "other"
    _make_workspace(other, doc_name="b.md", body="# B\n\nRegistered after the build.\n")
    register_workspace(_entry("ws-b", other, "other"))
    _sync_stanzas()
    config = load_config(repo_root=repo)

    monkeypatch.setattr(sys, "stderr", BrokenStream(stream_error))
    assert freshness.index_is_stale(config) is True


@pytest.mark.parametrize("declared,keep_guide", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("suffix", [".txt", ".jsonl", ".html", ".htm"])
def test_format_policy_change_withdraws_discovery_but_keeps_declared_sources(
    tmp_path, monkeypatch, declared, keep_guide, suffix,
):
    from daecore import document_formats, eligibility
    from daecore.server.watch_routing import corpus_event_route
    from tests._authority_fixtures import sync_authority_with_registry

    repo = tmp_path / "repo"
    repo.mkdir()
    record = '{"decision": "Keep the verified rollback package until the release is healthy."}\n'
    if suffix == ".txt":
        record = "Decision\n\nKeep the verified rollback package until the release is healthy.\n"
    elif suffix in {".html", ".htm"}:
        record = '<html><body><h1>Decision</h1><p>Keep the verified rollback package until the release is healthy.</p></body></html>'
    discovered = repo / f"automatic{suffix}"
    configured = repo / f"configured{suffix.upper()}"
    discovered.write_text(record, encoding="utf-8")
    configured.write_text(record, encoding="utf-8")
    if keep_guide:
        (repo / "guide.md").write_text(
            "# Guide\n\nKeep a verified rollback package until the release is healthy.\n",
            encoding="utf-8",
        )
    entry = _entry("ws-records", repo, "records")
    register_workspace(entry)
    sync_authority_with_registry({"ws-records": (
        f'[[workspace."ws-records".sources]]\nname = "records"\npath = "{configured.name}"\n'
        if declared else ""
    )})

    def indexed_rows(config):
        conn = connections.open_db(config.index_path)
        try:
            return {
                (row["source_path"], row["origin"]): row["id"]
                for row in conn.execute(
                    "SELECT id, source_path, origin FROM chunks WHERE memory_id IS NULL"
                )
            }
        finally:
            conn.close()

    # Build a genuine generation selected by the former discovery rule.
    with monkeypatch.context() as previous_policy:
        old_suffixes = document_formats.CONVENTION_DOCUMENT_SUFFIXES | {suffix}
        previous_policy.setattr(document_formats, "CONVENTION_DOCUMENT_SUFFIXES", old_suffixes)
        previous_policy.setattr(eligibility, "CONVENTION_DOCUMENT_SUFFIXES", old_suffixes)
        old_config = load_config(repo_root=repo)
        _build_global(old_config, load_registry())
        before = indexed_rows(old_config)
        assert (discovered.name, "discovered") in before
        assert (configured.name, "declared" if declared else "discovered") in before

    config = load_config(repo_root=repo)
    assert config.registry_signature != old_config.registry_signature
    assert freshness.index_is_stale(config) is True
    resolved = workspace_resolution.resolve_workspace_config(
        entry, embedder_model=config.embedder_model,
        manifest_index_path=config.index_path,
    )
    assert resolved is not None
    assert discovered.resolve() not in discovery_module.collect_source_files(resolved)
    if declared:
        assert configured.resolve() in discovery_module.collect_source_files(resolved)
        assert corpus_event_route(resolved, configured) == "declared"

    if not declared and not keep_guide:
        with pytest.raises(discovery_module.EmptyRebuildError, match="refusing to wipe it"):
            _build_global(config, load_registry())
        assert indexed_rows(config) == before
        monkeypatch.setenv("DAECORE_ALLOW_EMPTY_REBUILD", "1")

    _build_global(config, load_registry())
    after = indexed_rows(config)
    retained_paths = ({"guide.md"} if keep_guide else set()) | (
        {configured.name} if declared else set()
    )
    assert after == {key: value for key, value in before.items() if key[0] in retained_paths}
    assert discovered.is_file() and configured.is_file()
    assert corpus_event_route(resolved, discovered) is None
    assert freshness.index_is_stale(config) is False
    if declared:
        configured.unlink()
        # After a deletion, the sealed parser receipt still routes the event
        # even though this format no longer belongs to the discovery suffix set.
        assert corpus_event_route(resolved, configured) == "declared"


def test_duplicate_passages_count_model_work_once_and_preserve_every_source(tmp_path, monkeypatch, capsys):
    repo = tmp_path / 'repo'
    content = '# Deployment\n\nValidate the package before publication and retain the previous release for recovery.\n'
    for number in range(6):
        _make_workspace(repo, doc_name=f'copy-{number}.md', body=content)
    register_workspace(_entry('ws-copies', repo, 'repo'))
    _sync_stanzas()
    cfg = load_config(repo_root=repo)
    embedded = []

    class CountingEmbedder(_FakeEmbedder):
        def embed(self, texts, batch_size=None, parallel=None):
            texts = list(texts)
            embedded.extend(texts)
            return super().embed(texts, batch_size=batch_size, parallel=parallel)

    monkeypatch.setattr(embedders, 'make_embedder', lambda *_a, **_kw: CountingEmbedder())
    first = rebuild.build_global_index(cfg, load_registry())
    assert len(embedded) == 1
    assert first['metrics']['vectors_embedded'] == 1
    assert first['metrics']['vectors_reused_candidate'] == 0
    assert '1 to embed' in capsys.readouterr().err
    conn = connections.open_db(cfg.index_path)
    try:
        assert conn.execute('SELECT count(*) FROM chunks WHERE memory_id IS NULL').fetchone()[0] == 6
        assert conn.execute('SELECT count(*) FROM chunk_vectors').fetchone()[0] == 6
    finally:
        conn.close()
    # A full source rebuild can reuse the single vector for all six occurrences.
    second = rebuild.build_global_index(cfg, load_registry())
    assert len(embedded) == 1
    assert second['metrics']['vectors_embedded'] == 0
    assert second['metrics']['vectors_reused_candidate'] + second['metrics']['vectors_reused_serving'] == 1
    assert '0 to embed' in capsys.readouterr().err


def test_global_build_projects_memory_with_zero_corpus_workspaces(tmp_path):
    """The global build core supports the memory-only installation state."""
    from daecore.memory.store import MemoryStore

    cfg = load_config()
    store = MemoryStore(cfg)
    record = store.remember("Durable memory before any corpus workspace is absorbed.").record
    store.close()

    result = _build_global(cfg, load_registry())

    assert load_registry().workspaces == ()
    assert result["chunk_count"] == 1
    conn = connections.open_db(cfg.index_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id = ?",
            (record.id,),
        ).fetchone()[0] == 1
        assert metadata.get_meta(conn, "schema_version") is not None
        assert metadata.get_meta(conn, "embedder_fingerprint") is not None
    finally:
        conn.close()


def test_global_build_refuses_incomplete_discovery_before_model_work(tmp_path):
    from daecore.admission.discovery import DiscoveryInventory

    repo = tmp_path / "repo"
    _make_workspace(
        repo,
        doc_name="guard.md",
        body="# Guard\n\nAn incomplete admission snapshot must fail before inference.\n",
    )
    register_workspace(_entry("ws-guard", repo, "repo"))
    _sync_stanzas()
    cfg = load_config(repo_root=repo)
    incomplete = replace(
        cfg,
        workspace_id="ws-guard",
        discovery_inventory=DiscoveryInventory(
            candidates=(),
            ignore_sha256=None,
            complete=False,
            error="FileExistsError",
        ),
        discovery_snapshot_required=True,
    )

    with mock.patch.object(
        workspace_resolution, "resolve_workspace_config", return_value=incomplete,
    ), mock.patch.object(classifier_role, "load_default") as classifier:
        with pytest.raises(
            discovery_module.DiscoveryInputsChangedError,
            match="FileExistsError",
        ):
            _build_global(cfg, load_registry())

    classifier.assert_not_called()


def test_global_build_excludes_unavailable_root_and_preserves_healthy_corpus(tmp_path):
    first = tmp_path / "repo-a"
    second = tmp_path / "repo-b"
    _make_workspace(
        first,
        doc_name="a.md",
        body="# Alpha\n\nKnowledge from the first registered workspace.\n",
    )
    _make_workspace(
        second,
        doc_name="b.md",
        body="# Bravo\n\nKnowledge from the second registered workspace.\n",
    )
    register_workspace(_entry("ws-a", first, "repo-a"))
    register_workspace(_entry("ws-b", second, "repo-b"))
    _sync_stanzas()
    cfg = load_config(repo_root=first)
    _build_global(cfg, load_registry())
    before = _chunks_by_workspace(cfg.index_path)
    pointer_before = read_pointer(cfg.index_path)
    assert before.get("ws-b", 0) >= 1

    second.rename(tmp_path / "repo-b-unavailable")

    result = _build_global(cfg, load_registry())
    assert 'publication_incomplete' not in result
    assert 'ws-b' in result['unavailable_workspaces']
    assert read_pointer(cfg.index_path) != pointer_before
    assert _chunks_by_workspace(cfg.index_path) == {'ws-a': before['ws-a']}
    assert load_registry().get('ws-b').availability != 'available'


def test_a_survives_b_absorb(tmp_path):
    a, b = tmp_path / "repo-a", tmp_path / "repo-b"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    _make_workspace(
        b, doc_name="b.md",
        body="# Bravo\n\nThe bravo workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )

    register_workspace(_entry("ws-a", a, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=a)
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-a", 0) >= 1

    # Absorb B: a full rebuild from the registry-with-B. A must survive.
    register_workspace(_entry("ws-b", b, "repo-b"))
    _sync_stanzas()
    _build_global(cfg, load_registry())
    by_wsid = _chunks_by_workspace(cfg.index_path)
    assert by_wsid.get("ws-a", 0) >= 1, "A's chunks must survive B's absorb"
    assert by_wsid.get("ws-b", 0) >= 1


def test_identical_docs_across_workspaces_do_not_collide(tmp_path):
    a, b = tmp_path / "repo-a", tmp_path / "repo-b"
    body = "# Same\n\nIdentical README content across both repos.\n"
    _make_workspace(a, doc_name="README.md", body=body)
    _make_workspace(b, doc_name="README.md", body=body)
    register_workspace(_entry("ws-a", a, "repo-a"))
    register_workspace(_entry("ws-b", b, "repo-b"))

    _sync_stanzas()
    cfg = load_config(repo_root=a)
    _build_global(cfg, load_registry())
    by_wsid = _chunks_by_workspace(cfg.index_path)
    # Workspace-scoped chunk_id keeps both identical docs instead of collapsing
    # them to one row (a content-only id would collide).
    assert by_wsid.get("ws-a", 0) >= 1
    assert by_wsid.get("ws-b", 0) >= 1


def test_no_registry_is_global_not_single_repo(tmp_path):
    # Global-only: with no absorbed workspaces the config is STILL global -- the
    # single-repo / per-repo-index mode is gone. is_global True, signature set.
    a = tmp_path / "solo"
    _make_workspace(a, doc_name="x.md", body="# X\n\nSolo content.\n")
    assert load_registry().workspaces == ()
    _sync_stanzas()
    cfg = load_config(repo_root=a)
    assert cfg.is_global is True
    assert cfg.registry_signature is not None


def test_warm_global_rebuild_reuses_memory_vectors_without_classification(tmp_path):
    from daecore.memory.store import MemoryStore

    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="freeform.md",
        body="# Notes\n\n" + (
            "Some free-form notes about a decision reached during the meeting, "
            "with enough substantive detail to preserve as canonical context. " * 80
        ) + "\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=a)
    assert cfg.is_global is True

    # A memory record exercises the memory-embed cache half.
    store = MemoryStore(cfg)
    mem_text = ("Durable note: webhook retries need idempotency keys to avoid "
                "duplicate ledger writes.")
    store.remember(mem_text)

    seen: list[str] = []

    class _RecordingEmbedder(_FakeEmbedder):
        def embed(self, texts, batch_size=None, parallel=None):
            seen.extend(texts)
            return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def _build(*, cold=False):
        with mock.patch.dict(os.environ), \
             mock.patch.object(embedders, "make_embedder",
                               return_value=_RecordingEmbedder()), \
             mock.patch.object(classifier_role, "load_default",
                               side_effect=AssertionError("classifier loaded")):
            os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
            return rebuild.build_global_index(cfg, load_registry(), cold=cold)

    # The first build embeds memory content without classifier work.
    _build()
    assert mem_text in seen, "cold global build must embed the memory content"
    rows = _chunks_by_workspace(cfg.index_path)
    assert rows.get("ws-a", 0) >= 1
    conn = connections.open_db(cfg.index_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM chunk_parents WHERE workspace_id='ws-a'"
        ).fetchone()[0] > 0
    finally:
        conn.close()

    # Warm build (no content change): the memory vector cache must hit.
    seen.clear()
    _build()
    assert mem_text not in seen, (
        "warm global rebuild must reuse the cached memory vector, not re-embed it"
    )
    # Explicit cold mode keeps the serving generation available for identity
    # and safety checks, but no inference result may cross into the candidate.
    seen.clear()
    cold = _build(cold=True)
    assert mem_text in seen, "cold mode must re-embed generated memory"
    assert cold["cached"] == 0
    assert cold["mode"] == "cold"


def test_clamp_change_invalidates_warm_cache_but_same_geometry_still_reuses(
    tmp_path, monkeypatch,
):
    # Regression for the self-defeating staleness detector (Tier-1 finding): a
    # dense sequence-budget/clamp change (embedder model id + dim UNCHANGED)
    # flips `index_signature()` (it folds `embedder_max_seq` -- see
    # test_index_signature_geometry.py), so the index correctly reads STALE.
    # But the warm vector reuse used to key ONLY on model-id/dim, so a
    # PLAIN rebuild (`build_global_index`, the `daecore refresh` entry point)
    # warm-reused the old-clamp vectors for every
    # unchanged chunk, then unconditionally overwrote `config_hash` to the new
    # signature -- silently re-hiding the drift and permanently mixing
    # truncation geometries on the deep tail. This pins:
    #   1. a clamp-only change forces every existing chunk back through the
    #      embedder on the very next PLAIN rebuild (no more silent reuse);
    #   2. a rebuild at the SAME clamp still warm-reuses -- the shipped
    #      warm-rebuild perf optimization must not regress.
    # The patch below moves the clamp the build's readers take from the config
    # interface; `index_signature()`'s own fold is pinned in that other file.
    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=a)

    seen: list[str] = []

    class _RecordingEmbedder(_FakeEmbedder):
        def embed(self, texts, batch_size=None, parallel=None):
            seen.extend(texts)
            return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def _build():
        with mock.patch.dict(os.environ), mock.patch.object(
            embedders, "make_embedder", return_value=_RecordingEmbedder()
        ):
            os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
            return rebuild.build_global_index(cfg, load_registry())

    # Cold build at clamp=512 (no live index yet -- nothing to warm-reuse from).
    monkeypatch.setattr("daecore.config.effective_embedder_max_seq", lambda _m: 512)
    result_cold = _build()
    assert result_cold["cached"] == 0
    assert result_cold["embedded"] >= 1
    cold_embedded = result_cold["embedded"]
    assert any("Alpha" in t for t in seen), "cold build must embed the real content"

    # --- Control: a SAME-geometry rebuild must still warm-reuse (no regression
    # of the shipped warm-rebuild optimization). ---
    seen.clear()
    result_same = _build()
    assert result_same["embedded"] == 0, (
        "a same-geometry rebuild must not re-embed any unchanged chunk"
    )
    assert result_same["cached"] >= 1, (
        "a same-geometry rebuild must warm-reuse the existing vectors"
    )
    assert seen == [], "a same-geometry rebuild must never invoke the embedder"

    # --- The fix under test: a clamp-ONLY change (embedder model id + dim
    # unchanged) must fully invalidate the warm cache on the next PLAIN
    # rebuild, not silently reuse the old-clamp vectors. ---
    monkeypatch.setattr("daecore.config.effective_embedder_max_seq", lambda _m: 1024)
    seen.clear()
    result_clamped = _build()
    assert result_clamped["cached"] == 0, (
        "a dense sequence-budget/clamp change must fully invalidate the warm "
        "embedding cache -- reusing old-clamp vectors here is exactly the "
        "self-defeating staleness-detector bug this test pins"
    )
    assert result_clamped["embedded"] == cold_embedded, (
        "every previously-embedded chunk must be RE-EMBEDDED at the new clamp"
    )
    assert any("Alpha" in t for t in seen), (
        "the embedder must actually run over the pre-existing content again, "
        "not just report a re-embed count"
    )


# ---------------------------------------------------------------------------
# Build-core contracts re-homed from the deleted single-repo `_build_index_core`.
# These pinned snapshot/restore + empty-guard on the old in-place core; the
# SOLE core (`build_global_index`) now uses the generational
# build-then-pointer-flip install (`daecore.storage.index.generations`),
# strictly safer than a temp-build + rename-swap, so the same contracts —
# "a failed or empty rebuild never destroys a working index" — are re-pinned
# here on the global path.
# ---------------------------------------------------------------------------


def test_build_global_raise_mid_build_leaves_live_index_untouched(tmp_path):
    # Atomicity: a mid-build failure (embedder raises) must NOT touch the
    # serving generation. The global core builds into a fresh GENERATION file
    # (index.db.gen-NNNN) and only installs it via an atomic pointer flip on
    # success (daecore.storage.index.generations); a failure discards the
    # generation and never writes the serving file at all, so the serving
    # generation is byte-identical and the pointer still names it.
    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=a)

    # Seed a populated live index via a clean build.
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-a", 0) >= 1
    ptr_before = read_pointer(cfg.index_path)
    assert ptr_before is not None
    live_bytes = ptr_before.path.read_bytes()

    class _RaisingEmbedder(_FakeEmbedder):
        def embed(self, texts, batch_size=None, parallel=None):
            raise RuntimeError("simulated mid-build embed failure")

    # Edit the doc so the warm cache misses → the embedder is invoked → raises.
    (a / "docs" / "a.md").write_text(
        "# Alpha v2\n\nCompletely different body content so no cached embedding "
        "is reused and the embedder must run, then explode mid-build.\n",
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=_RaisingEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        with pytest.raises(RuntimeError):
            rebuild.build_global_index(cfg, load_registry())

    # The pointer must still name the pre-failure generation, byte-identical —
    # the failed build's target was never installed.
    ptr_after = read_pointer(cfg.index_path)
    assert ptr_after is not None
    assert ptr_after.generation == ptr_before.generation, (
        "a mid-build failure must leave the serving generation installed unchanged"
    )
    assert ptr_after.path.read_bytes() == live_bytes, (
        "a mid-build failure must leave the serving generation byte-identical"
    )
    # The unserved candidate remains as durable resumable work. It is not an
    # orphan: the pointer still protects readers, and the next exact-contract
    # build adopts it rather than paying completed parsing work again.
    candidate = generation_path(cfg.index_path, ptr_before.generation + 1)
    assert candidate.exists()

    resumed = _build_global(cfg, load_registry())
    assert resumed["metrics"]["candidate_adopted"] is True
    ptr_resumed = read_pointer(cfg.index_path)
    assert ptr_resumed is not None
    assert ptr_resumed.generation == ptr_before.generation + 1

    clean_cfg = replace(cfg, index_path=tmp_path / "clean" / "index.db")
    _build_global(clean_cfg, load_registry())
    clean_pointer = read_pointer(clean_cfg.index_path)
    assert clean_pointer is not None
    assert_semantic_equivalent(ptr_resumed.path, clean_pointer.path)


def test_source_preparation_cancel_stops_at_durable_boundary_and_resumes(
    tmp_path,
    monkeypatch,
):
    from daecore.retrieval.build import pipeline
    from daecore.retrieval.build.vectors import BuildCancelled

    root = tmp_path / "repo-a"
    _make_workspace(
        root,
        doc_name="a.md",
        body="# Alpha\n\nSource preparation cancellation must remain resumable.\n",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=root)
    real_guard = pipeline.defer_first_sigint

    @contextmanager
    def _requested_guard():
        yield lambda: True

    monkeypatch.setattr(pipeline, "defer_first_sigint", _requested_guard)
    with pytest.raises(BuildCancelled, match="durable source batch"):
        _build_global(cfg, load_registry())

    assert read_pointer(cfg.index_path) is None
    candidate = generation_path(cfg.index_path, 1)
    assert candidate.exists()

    monkeypatch.setattr(pipeline, "defer_first_sigint", real_guard)
    resumed = _build_global(cfg, load_registry())

    assert resumed["metrics"]["candidate_adopted"] is True
    assert read_pointer(cfg.index_path) is not None


def test_a_build_stopped_between_windows_leaves_no_frozen_input_plan_behind(tmp_path, monkeypatch):
    """A walk suspended at a window still holds its plan, which refuses every other read in this process."""
    from daecore import parsers
    from daecore.retrieval.build import pipeline
    from daecore.retrieval.build.vectors import BuildCancelled

    root = tmp_path / "repo-a"
    for name in ("a.md", "b.md", "c.md"):
        _make_workspace(root, doc_name=name, body=f"# {name}\n\nDistinct words so {name} earns its own passage.\n")
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=root)
    committed = []
    stage_chunk_batch = pipeline.stage_chunk_batch

    def stage_then_note(*args, **kwargs):
        result = stage_chunk_batch(*args, **kwargs)
        committed.append(True)
        return result

    @contextmanager
    def stop_after_first_window():
        yield lambda: bool(committed)

    with monkeypatch.context() as stopping:
        stopping.setattr(pipeline, "stage_chunk_batch", stage_then_note)
        stopping.setattr(pipeline, "defer_first_sigint", stop_after_first_window)
        # Holding the failure keeps the stopped frames alive, as a caller that logs it would.
        with pytest.raises(BuildCancelled, match="durable source batch") as stopped:
            _build_global(cfg, load_registry())

    parsers.resolve_source_path(root / "docs" / "written-later.md")
    resumed = _build_global(cfg, load_registry())

    assert stopped.value is not None
    assert resumed["metrics"]["candidate_adopted"] is True
    assert _chunks_by_workspace(cfg.index_path) == {"ws-a": 3}


def test_a_long_run_of_files_without_passages_keeps_its_evidence_bounded(tmp_path, monkeypatch):
    """Files that yield no window never reach a chunk batch, so their report entries need their own flush."""
    from daecore.retrieval.build import pipeline

    cfg = _single_workspace(tmp_path, {
        **{f"empty-{index}.md": "" for index in range(4)},
        "real.md": "# Real\n\nOne passage keeps the workspace populated.\n",
    })
    flushed = []
    stage_entries = pipeline.stage_ingestion_entry_batch

    def counted(conn, entries, **options):
        flushed.append(len(entries))
        return stage_entries(conn, entries, **options)

    monkeypatch.setattr(pipeline, "_INGESTION_ENTRY_BATCH", 2)
    monkeypatch.setattr(pipeline, "stage_ingestion_entry_batch", counted)
    _build_global(cfg, load_registry())

    assert len(flushed) >= 4
    assert max(flushed) <= 2


def test_a_cancel_is_seen_as_soon_as_a_file_finishes(tmp_path, monkeypatch):
    """A file with no passages has no window to stop at, so its own completion must stop the walk."""
    from daecore.retrieval.build import pipeline
    from daecore.retrieval.build import source as build_source
    from daecore.retrieval.build.vectors import BuildCancelled

    cfg = _single_workspace(tmp_path, {"a-empty.md": "", "b-empty.md": "", "c.md": "# C\n\nNever reached.\n"})
    finished = []
    parsed = []
    walk = pipeline.iter_workspace_chunk_windows
    parse = build_source.parse_source_path

    def noting_completion(config, **options):
        completed = options["on_completed"]

        def note(*args):
            finished.append(True)
            completed(*args)

        return walk(config, **{**options, "on_completed": note})

    def noting_parse(source, path, repo_root):
        parsed.append(Path(path).name)
        return parse(source, path, repo_root)

    @contextmanager
    def stop_once_a_file_finishes():
        yield lambda: bool(finished)

    monkeypatch.setattr(pipeline, "iter_workspace_chunk_windows", noting_completion)
    monkeypatch.setattr(build_source, "parse_source_path", noting_parse)
    monkeypatch.setattr(pipeline, "defer_first_sigint", stop_once_a_file_finishes)
    with pytest.raises(BuildCancelled, match="durable source batch"):
        _build_global(cfg, load_registry())

    assert parsed == ["a-empty.md"]


def test_only_a_build_that_opted_in_steps_aside_for_a_manual_refresh(tmp_path, monkeypatch):
    """One operator command must never cancel another, while automatic work gives way to it."""
    from daecore.retrieval.build import pipeline
    from daecore.retrieval.build.vectors import BuildCancelled

    cfg = _single_workspace(tmp_path, {"a.md": "# A\n\nWords for an index.\n"})
    monkeypatch.setattr(pipeline, "manual_build_priority_requested_by_other", lambda: True)

    with pytest.raises(BuildCancelled, match="durable source batch"):
        _build_global(cfg, load_registry(), yield_to_manual_priority=True)

    assert _build_global(cfg, load_registry())["chunk_count"] == 1


def test_a_rebuild_with_nothing_to_embed_never_builds_an_embedder(tmp_path):
    """Loading a model is the slowest step of a build, and an unchanged corpus has no use for one."""
    cfg = _single_workspace(tmp_path, {"a.md": "# A\n\nWords that stay embedded.\n"})
    _build_global(cfg, load_registry())
    make_embedder = mock.Mock(side_effect=AssertionError("nothing needed an embedder"))

    _build_global(cfg, load_registry(), make_embedder=make_embedder)

    make_embedder.assert_not_called()


def test_memory_projection_reuses_the_embedder_the_corpus_loaded(tmp_path, monkeypatch):
    """One build loads its model once; a second load would hold two copies of it in memory."""
    from daecore.retrieval.build import pipeline

    cfg = _single_workspace(tmp_path, {"a.md": "# A\n\nWords that need embedding.\n"})
    corpus_embedders, memory_embedders = [], []
    embed_missing_vectors = pipeline.embed_missing_vectors
    project_memories = pipeline._project_memories

    def noting_the_corpus(conn, embedder, **options):
        corpus_embedders.append(embedder)
        return embed_missing_vectors(conn, embedder, **options)

    def noting_memory(conn, **options):
        memory_embedders.append(options["embedder"])
        return project_memories(conn, **options)

    monkeypatch.setattr(pipeline, "embed_missing_vectors", noting_the_corpus)
    monkeypatch.setattr(pipeline, "_project_memories", noting_memory)

    _build_global(cfg, load_registry())

    assert len(corpus_embedders) == 1
    assert memory_embedders == corpus_embedders


def test_cold_global_rebuild_retires_a_resumable_candidate(tmp_path):
    root = tmp_path / "repo-a"
    _make_workspace(
        root,
        doc_name="a.md",
        body="# Alpha\n\nContent for a resumable candidate that cold mode must retire.\n",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=root)
    _build_global(cfg, load_registry())
    pointer = read_pointer(cfg.index_path)
    assert pointer is not None

    def _retain_candidate(_target):
        raise RuntimeError("retain completed candidate")

    with mock.patch.dict(os.environ), mock.patch.object(
        embedders,
        "make_embedder",
        return_value=_FakeEmbedder(),
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        with pytest.raises(RuntimeError, match="retain completed candidate"):
            rebuild.build_global_index(
                cfg,
                load_registry(),
                precommit_validator=_retain_candidate,
            )

    candidate = generation_path(cfg.index_path, pointer.generation + 1)
    assert candidate.exists()

    result = _build_global(cfg, load_registry(), cold=True)

    assert result["mode"] == "cold"
    assert result["cached"] == 0
    assert result["metrics"]["candidate_adopted"] is False
    assert result["metrics"]["quarantined_files"] >= 1


def test_resumable_build_uses_one_governor_and_truthful_phase_progress(
    tmp_path,
    monkeypatch,
    capsys,
):
    from daecore.retrieval.build import pipeline

    root = tmp_path / "repo-a"
    _make_workspace(
        root,
        doc_name="a.md",
        body="# Alpha\n\nFree-form alpha notes with enough body to classify.\n",
    )
    (root / "docs" / "b.md").write_text(
        "# Bravo\n\nFree-form bravo notes with enough body to classify.\n",
        encoding="utf-8",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=root)
    monkeypatch.setattr(pipeline, "ROW_WINDOW_GROUPS", 1)
    governors = []

    class _Governor:
        def __init__(self, max_batch, *, note_fn=None):
            self.max_batch = max_batch
            self.note_fn = note_fn
            self.before_calls = 0
            governors.append(self)

        def before_batch(self):
            self.before_calls += 1
            return self.max_batch

    monkeypatch.setattr(ingest_governor, "IngestRamGovernor", _Governor)
    with mock.patch.object(embedders, "make_embedder", return_value=_FakeEmbedder()), \
         mock.patch.object(classifier_role, "load_default", side_effect=AssertionError("classifier loaded")):
        rebuild.build_global_index(cfg, load_registry())

    captured = capsys.readouterr().err.lower()
    assert len(governors) == 1
    assert governors[0].before_calls >= 1
    # A build never classifies; labeling happens later, in the background.
    assert "classif" not in captured
    assert "building candidate" not in captured
    assert "opening candidate" in captured
    assert "preparing source files" in captured
    assert "matching reusable vectors" in captured
    assert "2 corpus chunks" in captured
    # The physical text count is shown; internal ETA weights must never
    # become the user-facing count again.
    assert re.search(r"embedding texts \S \d+\.\d+s \S 2 / 2\b", captured), captured
    assert "embedding vectors" not in captured


def test_warm_build_does_not_construct_embedder_when_every_vector_is_reused(
    tmp_path,
):
    root = tmp_path / "repo-a"
    _make_workspace(
        root,
        doc_name="a.md",
        body="# Alpha\n\nStable content whose vector is warm on the next build.\n",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=root)
    _build_global(cfg, load_registry())

    with mock.patch.dict(os.environ), mock.patch.object(
        embedders,
        "make_embedder",
        side_effect=AssertionError("warm build constructed the embedder"),
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        result = rebuild.build_global_index(cfg, load_registry())

    assert result["embedded"] == 0
    assert result["cached"] >= 1


def test_build_global_zero_chunks_over_populated_raises_and_preserves(tmp_path):
    # Empty-rebuild guard: a rebuild that yields 0 chunks over a populated index
    # must raise EmptyRebuildError and leave the live index intact.
    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=a)
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-a", 0) >= 1
    ptr_before = read_pointer(cfg.index_path)
    assert ptr_before is not None
    live_bytes = ptr_before.path.read_bytes()

    # Empty the workspace's sources so the rebuild parses 0 chunks.
    (a / "docs" / "a.md").unlink()

    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
        with pytest.raises(discovery_module.EmptyRebuildError):
            rebuild.build_global_index(cfg, load_registry())

    ptr_after = read_pointer(cfg.index_path)
    assert ptr_after is not None
    assert ptr_after.generation == ptr_before.generation
    assert ptr_after.path.read_bytes() == live_bytes, (
        "a 0-chunk rebuild must not wipe a populated index"
    )


def test_resumed_candidate_rechecks_declared_source_data_loss_guard(tmp_path):
    root = tmp_path / "repo-a"
    _make_workspace(
        root,
        doc_name="keep.md",
        body="# Keep\n\nThe surviving markdown source keeps this workspace non-empty.\n",
    )
    legacy = root / "legacy"
    legacy.mkdir()
    (legacy / "knowledge.rst").write_text(
        "# Legacy\n\nPreviously indexed non-discovery knowledge.\n",
        encoding="utf-8",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    from tests._authority_fixtures import (
        docs_source_stanza,
        sync_authority_with_registry,
    )
    sync_authority_with_registry({
        "ws-a": (
            docs_source_stanza("ws-a")
            + "\n"
            + docs_source_stanza(
                "ws-a", name="legacy", path="legacy", files=("*.rst",),
            )
        ),
    })
    cfg = load_config(repo_root=root)
    _build_global(cfg, load_registry())
    pointer_before = read_pointer(cfg.index_path)
    assert pointer_before is not None
    (legacy / "knowledge.rst").unlink()

    def fail_after_candidate(_target):
        raise RuntimeError("retain completed candidate")

    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
        with pytest.raises(RuntimeError, match="retain completed candidate"):
            rebuild.build_global_index(
                cfg,
                load_registry(),
                precommit_validator=fail_after_candidate,
            )

    candidate = generation_path(cfg.index_path, pointer_before.generation + 1)
    assert candidate.exists()

    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
        with pytest.raises(discovery_module.EmptyRebuildError, match="now match 0 files"):
            rebuild.build_global_index(cfg, load_registry())

    pointer_after = read_pointer(cfg.index_path)
    assert pointer_after is not None
    assert pointer_after.generation == pointer_before.generation


def test_scoped_refresh_preserves_an_interrupted_global_candidate(tmp_path):
    first = tmp_path / "repo-a"
    second = tmp_path / "repo-b"
    _make_workspace(
        first,
        doc_name="a.md",
        body="# A\n\nAlpha knowledge with enough context for scoped admission.\n",
    )
    _make_workspace(
        second,
        doc_name="b.md",
        body="# B\n\nBravo knowledge with enough context for scoped admission.\n",
    )
    register_workspace(_entry("ws-a", first, "repo-a"))
    register_workspace(_entry("ws-b", second, "repo-b"))
    _sync_stanzas()
    cfg = load_config(repo_root=first)
    _build_global(cfg, load_registry())
    pointer = read_pointer(cfg.index_path)
    assert pointer is not None

    with mock.patch.object(embedders, "make_embedder", return_value=_FakeEmbedder()), \
         pytest.raises(RuntimeError, match="retain candidate"):
        rebuild.build_global_index(
            cfg,
            load_registry(),
            precommit_validator=lambda _path: (_ for _ in ()).throw(
                RuntimeError("retain candidate")
            ),
        )

    candidate = generation_path(cfg.index_path, pointer.generation + 1)
    before = candidate.read_bytes()
    with pytest.raises(GenerationCandidateExistsError, match="unserved index candidate"):
        rebuild.build_workspace_index(cfg, load_registry(), "ws-a")
    assert candidate.read_bytes() == before


def test_build_global_zero_chunks_allowed_with_override(tmp_path):
    # DAECORE_ALLOW_EMPTY_REBUILD=1 lets a 0-chunk rebuild swap in over a
    # populated index (explicit operator opt-out).
    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=a)
    _build_global(cfg, load_registry())
    conn = connections.open_db(cfg.index_path)
    try:
        withdrawn_id = str(conn.execute(
            "SELECT id FROM chunks WHERE memory_id IS NULL LIMIT 1"
        ).fetchone()['id'])
    finally:
        conn.close()

    from datetime import UTC, datetime

    from daecore.memory.store import MemoryStore
    from daecore.time_utils import format_time

    at = datetime.now(UTC)
    history = MemoryStore(cfg)
    try:
        history.record_return(
            response_id='receipt-full-source-withdrawal',
            occurrence={
                'schema_version': 1,
                'occurrence_id': 'occ-full-source-withdrawal',
                'created_at': format_time(at),
            },
            links=[{
                'memory_id': withdrawn_id,
                'revision_identity': None,
                'kind': 'source_projection',
                'final_rank': 1,
                'score_kind': 'hybrid_fused',
            }],
            now=at,
        )
    finally:
        history.close()
    (a / "docs" / "a.md").unlink()

    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
        result = rebuild.build_global_index(cfg, load_registry())
    assert result["chunk_count"] == 0
    history = MemoryStore(cfg, create=False)
    try:
        assert history.delivered_query('occ-full-source-withdrawal') is not None
    finally:
        history.close()
    from tests._helpers.query_withdrawal import (
        drain_query_withdrawals,
        pending_query_withdrawal_ids,
    )

    assert withdrawn_id in pending_query_withdrawal_ids(cfg)
    assert drain_query_withdrawals(cfg) == 1
    history = MemoryStore(cfg, create=False)
    try:
        assert history.delivered_query('occ-full-source-withdrawal') is None
    finally:
        history.close()


def test_a_full_build_journals_exactly_the_passages_it_no_longer_holds(tmp_path):
    from tests._helpers.query_withdrawal import pending_query_withdrawal_ids

    names = ('a.md', 'b.md', 'c.md', 'd.md', 'e.md')
    cfg = _single_workspace(tmp_path, {name: f'# {name}\n\nThe {name} note, with enough words to index on its own.\n'
                                       for name in names})
    _build_global(cfg, load_registry())
    conn = connections.open_db(cfg.index_path)
    try:
        held = {name: {str(row['id']) for row in conn.execute(
            'SELECT id FROM chunks WHERE memory_id IS NULL AND source_path = ?', (f'docs/{name}',))} for name in names}
    finally:
        conn.close()
    assert all(held.values())

    _build_global(cfg, load_registry())
    assert pending_query_withdrawal_ids(cfg) == set()
    for name in ('b.md', 'd.md'):
        (tmp_path / 'repo-a' / 'docs' / name).unlink()
    _build_global(cfg, load_registry())
    assert pending_query_withdrawal_ids(cfg) == held['b.md'] | held['d.md']


def test_global_build_has_one_shipping_corpus_kernel() -> None:
    assert not hasattr(global_build, "_build_global_index_core")
    assert not hasattr(global_build, "build_index_into")


def test_the_build_core_records_its_duration(tmp_path):
    # The build core records last-index duration metadata for health.
    from daecore.storage.index import connections, metadata

    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    _sync_stanzas()
    cfg = load_config(repo_root=a)
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        result = rebuild.build_global_index(cfg, load_registry())
    assert global_build.LAST_INDEX_DURATION_MS_META in result
    conn = connections.open_db(str(cfg.index_path))
    try:
        stored = metadata.get_meta(conn, global_build.LAST_INDEX_DURATION_MS_META)
    finally:
        conn.close()
    assert stored is not None
