from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.auto_init.walker import DiscoveryContentSnapshotStore
from daecore.retrieval.build import identity as build_identity
from daecore.retrieval.build.identity import (
    BuildIdentityError,
    induction_artifacts_from_configs,
    select_build_classifier,
    semantic_contract_for_build,
    source_revision_from_configs,
)


def test_source_revision_uses_frozen_bytes_and_per_source_membership(
    tmp_path: Path,
) -> None:
    first = tmp_path / "docs" / "first.md"
    second = tmp_path / "rules.txt"
    first.parent.mkdir()
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")
    store = DiscoveryContentSnapshotStore()
    try:
        store.freeze_source_plan(
            tmp_path,
            {"docs": (first,), "rules": (second,)},
        )
        config = SimpleNamespace(
            workspace_id="ws-a",
            discovery_content_snapshot_store=store,
            sources=(SimpleNamespace(name="docs"), SimpleNamespace(name="rules")),
        )

        revision = source_revision_from_configs([config])

        assert [(item.source_name, item.normalized_path) for item in revision.items] == [
            ("docs", "docs/first.md"),
            ("rules", "rules.txt"),
        ]
        assert revision.items[0].content_sha256 == hashlib.sha256(b"first").hexdigest()
        assert revision.items[1].content_sha256 == hashlib.sha256(b"second").hexdigest()
        assert revision.workspace_postures[0].workspace_id == "ws-a"
        assert revision.workspace_postures[0].include_auto is False
    finally:
        store.close()


def test_source_revision_requires_effective_posture_for_auto_sources(
    tmp_path: Path,
) -> None:
    source = tmp_path / "auto.md"
    source.write_text("auto", encoding="utf-8")
    store = DiscoveryContentSnapshotStore()
    try:
        store.freeze_source_plan(tmp_path, {"auto": (source,)})
        config = SimpleNamespace(
            workspace_id="ws-auto",
            discovery_content_snapshot_store=store,
            sources=(SimpleNamespace(name="auto", parser="auto"),),
        )

        with pytest.raises(ValueError, match="effective scanner posture"):
            source_revision_from_configs([config])

        revision = source_revision_from_configs(
            [config],
            include_auto_by_workspace={"ws-auto": True},
        )
        assert revision.workspace_postures[0].include_auto is True
    finally:
        store.close()


def test_semantic_contract_hashes_model_and_tokenizer_bytes(tmp_path: Path) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    (bundle / "model.onnx").write_bytes(b"model-v1")
    tokenizer = bundle / "tokenizer.json"
    tokenizer.write_bytes(b"tokenizer-v1")
    config = SimpleNamespace(
        embedder_model="Alibaba-NLP/gte-modernbert-base",
    )

    first = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        classifier=None,
        encrypted_index=True,
        embedder_bundle_path=bundle,
    )
    tokenizer.write_bytes(b"tokenizer-v2")
    second = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        classifier=None,
        encrypted_index=True,
        embedder_bundle_path=bundle,
    )

    assert first.resolved_config_sha256 == "0" * 64
    assert first.encrypted_index is True
    assert first.embedder_artifacts[0].name == "model.onnx"
    assert first.tokenizer_artifacts[0].name == "tokenizer.json"
    assert first.sha256 != second.sha256


def test_semantic_contract_binds_workspace_induction_sidecars(tmp_path: Path) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    (bundle / "model.onnx").write_bytes(b"model")
    repo = tmp_path / "repo"
    sidecar = repo / ".daecore" / "induced-rules.json"
    sidecar.parent.mkdir(parents=True)
    sidecar.write_bytes(b'{"version":1}')
    workspace = SimpleNamespace(workspace_id="ws-a", repo_root=repo)
    config = SimpleNamespace(
        embedder_model="Alibaba-NLP/gte-modernbert-base",
    )

    first = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        classifier=None,
        encrypted_index=True,
        embedder_bundle_path=bundle,
        parser_artifacts=induction_artifacts_from_configs([workspace]),
    )
    sidecar.write_bytes(b'{"version":2}')
    second = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        classifier=None,
        encrypted_index=True,
        embedder_bundle_path=bundle,
        parser_artifacts=induction_artifacts_from_configs([workspace]),
    )

    assert first.parser_artifacts != second.parser_artifacts
    assert first.sha256 != second.sha256


def test_config_signature_ignores_metadata_only_sidecar_touch(tmp_path: Path) -> None:
    from daecore.config import Config, FusionConfig, GraphConfig

    sidecar = tmp_path / ".daecore" / "induced-rules.json"
    sidecar.parent.mkdir()
    sidecar.write_bytes(b'{"version":1}')
    config = Config(
        repo_root=tmp_path,
        config_path=None,
        index_path=tmp_path / "index.db",
        embedder_model="native-test-model",
        reranker_model="native-test-reranker",
        fusion=FusionConfig(),
        sources=(),
        graph=GraphConfig(),
    )

    before = config.index_signature(full=True)
    stat = sidecar.stat()
    os.utime(sidecar, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    assert config.index_signature(full=True) == before


def test_scanner_posture_changes_source_revision_identity(tmp_path: Path) -> None:
    source = tmp_path / "auto.md"
    source.write_text("auto", encoding="utf-8")
    store = DiscoveryContentSnapshotStore()
    try:
        store.freeze_source_plan(tmp_path, {"auto": (source,)})
        config = SimpleNamespace(
            workspace_id="ws-auto",
            discovery_content_snapshot_store=store,
            sources=(SimpleNamespace(name="auto", parser="auto"),),
        )
        override = source_revision_from_configs(
            [config],
            include_auto_by_workspace={"ws-auto": False},
        )
        healthy = source_revision_from_configs(
            [config],
            include_auto_by_workspace={"ws-auto": True},
        )

        assert override.sha256 != healthy.sha256
    finally:
        store.close()


def test_semantic_contract_does_not_hash_arbitrary_source_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    (bundle / "model.onnx").write_bytes(b"model")
    config = SimpleNamespace(
        embedder_model="Alibaba-NLP/gte-modernbert-base",
    )
    original_digest = build_identity._file_sha256

    def _digest(version: str):
        def _for_path(path: Path) -> str:
            if path.suffix == ".py":
                return hashlib.sha256(version.encode("utf-8")).hexdigest()
            return original_digest(path)

        return _for_path

    monkeypatch.setattr(build_identity, "_file_sha256", _digest("v1"))
    first = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        classifier=None,
        encrypted_index=True,
        embedder_bundle_path=bundle,
    )
    monkeypatch.setattr(build_identity, "_file_sha256", _digest("v2"))
    second = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        classifier=None,
        encrypted_index=True,
        embedder_bundle_path=bundle,
    )

    assert first.sha256 == second.sha256


def test_semantic_contract_binds_explicit_embedding_contract_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    (bundle / "model.onnx").write_bytes(b"model")
    config = SimpleNamespace(embedder_model="Alibaba-NLP/gte-modernbert-base")
    import daecore.inference

    monkeypatch.setattr(daecore.inference, "EMBEDDING_CONTRACT_VERSION", 1)
    first = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        classifier=None,
        encrypted_index=True,
        embedder_bundle_path=bundle,
    )
    monkeypatch.setattr(daecore.inference, "EMBEDDING_CONTRACT_VERSION", 2)
    second = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        classifier=None,
        encrypted_index=True,
        embedder_bundle_path=bundle,
    )

    assert first.embedding_sha256 != second.embedding_sha256
    assert first.sha256 != second.sha256


def test_stage_embedder_bundle_does_not_construct_inference_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.inference import model_registry

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    monkeypatch.setattr(
        model_registry,
        "register_embed_model",
        lambda _model_id: str(bundle),
    )

    assert build_identity.stage_embedder_bundle("registered/model") == bundle


def test_classifier_selection_accepts_one_exact_identity(tmp_path: Path) -> None:
    model_dir = tmp_path / "classifier"
    model_dir.mkdir()
    first = SimpleNamespace(
        version="classifier-v1",
        tau_version="tau-v1",
        model_dir=model_dir,
    )
    second = SimpleNamespace(
        version="classifier-v1",
        tau_version="tau-v1",
        model_dir=model_dir / ".." / "classifier",
    )

    assert select_build_classifier([None, first, second]) is first


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", "classifier-v2"),
        ("tau_version", "tau-v2"),
        ("model_dir", "other-classifier"),
    ],
)
def test_classifier_selection_rejects_mixed_identities(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    model_dir = tmp_path / "classifier"
    model_dir.mkdir()
    baseline = {
        "version": "classifier-v1",
        "tau_version": "tau-v1",
        "model_dir": model_dir,
    }
    changed = dict(baseline)
    changed[field] = tmp_path / value if field == "model_dir" else value

    with pytest.raises(BuildIdentityError, match="different classifier identities"):
        select_build_classifier(
            [SimpleNamespace(**baseline), SimpleNamespace(**changed)]
        )
