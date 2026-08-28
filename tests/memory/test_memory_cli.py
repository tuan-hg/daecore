"""Current CLI coverage for classifier re-stamping.

General memory-command rendering lives in ``tests/cli/test_cli_memory_output.py``.
This module keeps only the permanent memory/corpus reclassification contract.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli.memory_commands.reclassify import cmd_reclassify
from daecore.memory import TierMode
from daecore.memory.schema import memory_id
from daecore.memory.store import MemoryStore
from tests._helpers.memory_state import set_exact_record_state

FACETS = ("trap", "decision", "constraint", "mechanism", "procedure")


@pytest.fixture(autouse=True)
def _isolate_daemon_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        "daemon_endpoint_alive",
        lambda *_args, **_kwargs: False,
    )


class _Classifier:
    version = "test-classifier-current"
    tau_version = "test-tau-current"

    def classify(self, content):
        return self.classify_batch([content])[0]

    def classify_batch(self, texts, on_progress=None):
        from daecore.inference.classifier import FacetStamps

        posteriors = {facet: 0.02 for facet in FACETS}
        posteriors["constraint"] = 0.91
        results = [
            FacetStamps(
                content_types=("constraint",),
                posteriors=dict(posteriors),
                classifier_version=self.version,
                tau_version=self.tau_version,
            )
            for _ in texts
        ]
        if on_progress is not None:
            on_progress(len(texts), len(texts))
        return results


def _args(tmp_path: Path, monkeypatch, *, all_workspaces: bool = False):
    from tests._authority_fixtures import write_authority

    authority_home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(authority_home))
    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", "1")
    authority_home.mkdir(parents=True)
    write_authority(authority_home)
    return SimpleNamespace(
        dry_run=False,
        all_workspaces=all_workspaces,
    )


def _config(args):
    from daecore.cli.common import _load_config

    return _load_config(args)


def _register_local_workspace(tmp_path: Path) -> None:
    """Register the corpus root used by scoped reclassification tests."""
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._authority_fixtures import (
        docs_source_stanza,
        sync_authority_with_registry,
    )

    register_workspace(WorkspaceEntry(
        workspace_id="ws-local",
        display_name="local",
        root_path=str(tmp_path),
    ))
    sync_authority_with_registry({
        "ws-local": docs_source_stanza("ws-local"),
    })


def test_scoped_reclassify_refuses_a_disabled_workspace_before_loading_config(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore.workspace.registry import set_workspace_disabled

    args = _args(tmp_path, monkeypatch)
    _register_local_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    set_workspace_disabled("ws-local", True)
    monkeypatch.setattr(
        "daecore.cli.memory_commands._load_config",
        lambda _args: pytest.fail("disabled reclassification loaded config"),
    )

    code = cmd_reclassify(args)

    assert code == 5
    rendered = capsys.readouterr().err
    assert "Workspace is disabled" in rendered
    assert "daecore enable local" in rendered


def test_scoped_reclassify_names_registry_corruption_before_loading_config(
    tmp_path, monkeypatch, capsys,
) -> None:
    args = _args(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry_cached",
        lambda: (_ for _ in ()).throw(ValueError("registry is malformed")),
    )
    monkeypatch.setattr(
        "daecore.cli.memory_commands._load_config",
        lambda _args: pytest.fail("corrupt registry reached config loading"),
    )

    code = cmd_reclassify(args)

    assert code == 1
    rendered = capsys.readouterr().err
    assert "workspace registry unreadable" in rendered
    assert "registry is malformed" in rendered


def _seed_unstamped(
    args,
    *,
    label: str,
    declared_type: str = "decision",
    workspace_id: str | None = None,
) -> str:
    from daecore.memory.schema import MemoryRecord

    content = f"Record {label} chose Postgres for the ledger."
    record_id = memory_id(content)
    store = MemoryStore(_config(args))
    try:
        set_exact_record_state(store, [MemoryRecord(
            id=record_id,
            content=content,
            tier_mode=TierMode.PINNED_LONG,
            content_types=[declared_type],
            declared_types=[declared_type],
            workspace_id=workspace_id,
        )])
    finally:
        store.close()
    return record_id


def _read_record(args, record_id: str):
    store = MemoryStore(_config(args), create=False)
    try:
        return store.get(record_id)
    finally:
        store.close()


def _ensure_empty_store(args) -> None:
    store = MemoryStore(_config(args))
    try:
        store.list_records(include_inactive=True)
    finally:
        store.close()


def _install_classifier(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.inference.classifier.load_default",
        lambda *_args, **_kwargs: _Classifier(),
    )


def test_reclassify_replaces_routing_stamp_and_preserves_declared_provenance(
    tmp_path, monkeypatch,
) -> None:
    args = _args(tmp_path, monkeypatch, all_workspaces=True)
    record_id = _seed_unstamped(args, label="unstamped")
    _install_classifier(monkeypatch)

    assert cmd_reclassify(args) == 0
    assert cmd_reclassify(args) == 0

    record = _read_record(args, record_id)
    assert record.content_types == ["constraint"]
    assert record.content_type == "constraint"
    assert record.declared_types == ["decision"]
    assert record.classifier_version == _Classifier.version
    assert record.facet_posteriors["constraint"] == pytest.approx(0.91)


def test_bare_reclassify_still_updates_global_memory_across_attributions(
    tmp_path, monkeypatch,
) -> None:
    args = _args(tmp_path, monkeypatch)
    record_ids = [
        _seed_unstamped(args, label=label, workspace_id=workspace_id)
        for label, workspace_id in (
            ("local", "ws-local"),
            ("foreign", "ws-foreign"),
            ("unattributed", None),
        )
    ]
    _install_classifier(monkeypatch)
    _register_local_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert cmd_reclassify(args) == 0

    for record_id in record_ids:
        assert _read_record(args, record_id).classifier_version == _Classifier.version


def test_reclassify_dry_run_mutates_neither_memory_nor_corpus(tmp_path, monkeypatch) -> None:
    args = _args(tmp_path, monkeypatch, all_workspaces=True)
    args.dry_run = True
    record_id = _seed_unstamped(args, label="dry_run")
    chunk_id = _seed_corpus_chunk(
        args,
        source_path="docs/dry-run.md",
        content="Dry-run corpus content.",
    )
    _install_classifier(monkeypatch)

    assert cmd_reclassify(args) == 0

    record = _read_record(args, record_id)
    row = _read_chunk(args, chunk_id)
    assert record.classifier_version is None
    assert record.content_types == ["decision"]
    assert row["classifier_version"] is None
    assert row["content_types"] == '["observation"]'


def test_reclassify_refuses_without_classifier_before_mutation(tmp_path, monkeypatch) -> None:
    args = _args(tmp_path, monkeypatch, all_workspaces=True)
    record_id = _seed_unstamped(args, label="no_classifier")
    monkeypatch.setattr(
        "daecore.inference.classifier.load_default",
        lambda *_args, **_kwargs: None,
    )

    assert cmd_reclassify(args) == 1
    assert _read_record(args, record_id).classifier_version is None


def _seed_corpus_chunk(
    args,
    *,
    source_path: str,
    content: str,
    workspace_id: str | None = None,
) -> str:
    import time

    from daecore import storage
    from daecore.config.schema import SourceConfig
    from daecore.retrieval.projection import CorpusProjector
    from daecore.storage.schema import PROJECTION_IDENTITY_SCHEMA

    config = _config(args)
    workspace_id = workspace_id or "ws-test"
    chunk = {
        "source": "docs",
        "source_path": source_path,
        "section_path": None,
        "content": content,
        "content_type": "observation",
        "content_types": ["observation"],
        "workspace_id": workspace_id,
    }
    CorpusProjector(
        projection_version=PROJECTION_IDENTITY_SCHEMA,
        observed_at="2026-07-22T00:00:00+00:00",
        served_from="2026-07-22T00:00:00+00:00",
    ).project_source([chunk], SourceConfig(name="docs", path="docs"))
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn, embed_dim=storage.EMBED_DIM)
        storage.insert_chunk(
            conn,
            chunk=chunk,
            embedding=[0.0] * storage.EMBED_DIM,
            now_epoch=int(time.time()),
        )
        conn.commit()
    finally:
        conn.close()
    return storage.chunk_id(
        content,
        source_path,
        None,
        workspace_id=workspace_id,
    )


def _allow_current_test_workspace_configs(args, monkeypatch) -> None:
    from dataclasses import replace

    from daecore.cli import memory_commands
    from daecore.config.schema import SourceConfig

    config = replace(
        _config(args),
        sources=(SourceConfig(name="docs", path="docs"),),
    )
    monkeypatch.setattr(
        memory_commands,
        "_resolve_corpus_reclassify_configs",
        lambda _config, rows: {
            str(row["workspace_id"]): config
            for row in rows
            if row.get("workspace_id") is not None
        },
    )


def _read_chunk(args, chunk_id: str):
    from daecore import storage

    conn = storage.open_db(_config(args).index_path)
    try:
        return conn.execute(
            "SELECT chunks.*, vec_chunks.embedding AS vec_embedding "
            "FROM chunks JOIN vec_chunks ON chunks.rowid = vec_chunks.rowid "
            "WHERE chunks.id = ?",
            (chunk_id,),
        ).fetchone()
    finally:
        conn.close()


def _index_meta(args, key: str):
    from daecore import storage

    conn = storage.open_db(_config(args).index_path)
    try:
        return storage.get_meta(conn, key)
    finally:
        conn.close()


def test_global_reclassify_restamps_corpus_without_reembedding_and_anchors_both_sides(
    tmp_path, monkeypatch,
) -> None:
    from daecore.inference.classifier import CLASSIFIER_BUNDLE
    from daecore.memory.facet_restamp import read_store_meta

    args = _args(tmp_path, monkeypatch, all_workspaces=True)
    chunk_id = _seed_corpus_chunk(
        args,
        source_path="docs/choice.md",
        content="The ledger uses Postgres.",
    )
    record_id = _seed_unstamped(args, label="with_corpus")
    embedding_before = _read_chunk(args, chunk_id)["vec_embedding"]
    _install_classifier(monkeypatch)
    _allow_current_test_workspace_configs(args, monkeypatch)

    assert cmd_reclassify(args) == 0

    row = _read_chunk(args, chunk_id)
    assert row["content_types"] == '["constraint"]'
    assert row["content_type"] == "constraint"
    # Per-row provenance carries the LIVE classifier's tag...
    assert row["classifier_version"] == _Classifier.version
    assert row["vec_embedding"] == embedding_before
    assert _read_record(args, record_id).classifier_version == _Classifier.version
    # ...while the GLOBAL anchors speak the reconcile registry's package
    # vocabulary: `plan_reconciliations` compares them against
    # `CLASSIFIER_BUNDLE.classifier_version`, so anchoring the live tag left
    # a populated store re-planning `reclassify --all` forever.
    assert _index_meta(args, "classifier_version") == CLASSIFIER_BUNDLE.classifier_version
    store = MemoryStore(_config(args), create=False)
    try:
        assert read_store_meta(store)["classifier_version"] == (
            CLASSIFIER_BUNDLE.classifier_version
        )
    finally:
        store.close()


def test_all_workspace_corpus_restamp_uses_each_workspace_config(tmp_path, monkeypatch) -> None:
    from daecore.cli import memory_commands

    args = _args(tmp_path, monkeypatch, all_workspaces=True)
    first_id = _seed_corpus_chunk(
        args,
        source_path="docs/a.md",
        content="First workspace.",
        workspace_id="ws-a",
    )
    second_id = _seed_corpus_chunk(
        args,
        source_path="docs/b.md",
        content="Second workspace.",
        workspace_id="ws-b",
    )
    config = _config(args)
    rows, _ = memory_commands._corpus_reclassify_scope(
        config,
        all_ws=True,
        workspace_id=None,
    )
    seen: dict[str, str] = {}

    def _capture(workspace_config, group, **_kwargs):
        seen[group[0]["workspace_id"]] = workspace_config.label
        for chunk in group:
            chunk.update(
                content_type="constraint",
                content_types=["constraint"],
                facet_confidence=0.91,
                corpus_date=None,
                facet_posteriors={"constraint": 0.91},
                classifier_version=_Classifier.version,
                tau_version=_Classifier.tau_version,
                zone="docs",
            )

    monkeypatch.setattr(
        "daecore.retrieval.indexer._classify_and_stamp_facets",
        _capture,
    )
    memory_commands._restamp_corpus_chunks(
        config,
        rows,
        classifier=_Classifier(),
        workspace_configs={
            "ws-a": SimpleNamespace(label="config-a"),
            "ws-b": SimpleNamespace(label="config-b"),
        },
    )

    assert {row["id"] for row in rows} == {first_id, second_id}
    assert seen == {"ws-a": "config-a", "ws-b": "config-b"}


def test_corpus_only_reclassify_skips_phantom_store_backup(
    tmp_path, monkeypatch, capsys,
) -> None:
    args = _args(tmp_path, monkeypatch, all_workspaces=True)
    _ensure_empty_store(args)
    chunk_id = _seed_corpus_chunk(
        args,
        source_path="docs/corpus-only.md",
        content="Corpus-only content.",
    )
    _install_classifier(monkeypatch)
    _allow_current_test_workspace_configs(args, monkeypatch)

    assert cmd_reclassify(args) == 0

    output = capsys.readouterr().out
    assert _read_chunk(args, chunk_id)["classifier_version"] == _Classifier.version
    assert "no memory records in scope" in output
    assert "backup: skipped" in output
    assert not (_config(args).memory_root.parent / "backups").exists()


def test_scoped_reclassify_updates_only_selected_corpus_workspace(
    tmp_path, monkeypatch,
) -> None:
    args = _args(tmp_path, monkeypatch)
    _ensure_empty_store(args)
    local_id = _seed_corpus_chunk(
        args,
        source_path="docs/local.md",
        content="Local content.",
        workspace_id="ws-local",
    )
    foreign_id = _seed_corpus_chunk(
        args,
        source_path="docs/foreign.md",
        content="Foreign content.",
        workspace_id="ws-foreign",
    )
    _install_classifier(monkeypatch)
    _register_local_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert cmd_reclassify(args) == 0

    assert _read_chunk(args, local_id)["classifier_version"] == _Classifier.version
    assert _read_chunk(args, foreign_id)["classifier_version"] is None
    assert _index_meta(args, "classifier_version") is None
