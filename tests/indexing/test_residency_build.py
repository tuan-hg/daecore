"""Residency decisions and model lifetime inside the index build kernel."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.inference import residency
from daecore.inference.roles import classifier as classifier_role
from daecore.operations.contract import Posture
from daecore.retrieval import embedders, rebuild
from daecore.retrieval.build import residency as build_residency
from daecore.storage.index import connections, metadata
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
)
from tests._helpers.memory_capacity import build_memory
from tests._helpers.workspace_registry import register_workspace

# Every build here runs under the projection-outbox capability (LIVE posture), the production
# surface that both mutates the store and replaces index generations — the same posture that makes
# the gate escalate.
pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')

_DIM = 768
_EXHAUSTED = build_memory(device=0)
_MID = build_memory(device=4 << 30)
_ROOMY = build_memory()
_CPU_CONSTRAINED = build_memory(host=None, cpu=True)
_RAM_STARVED = build_memory(host=2 << 30)


@pytest.fixture(autouse=True)
def _accelerated_embedder(monkeypatch, controlled_embedder_assets):
    monkeypatch.setattr(
        embedders, "embedder_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


class _StubTokenizer:
    def __init__(self):
        self.truncation = None

    def enable_truncation(self, *, max_length):
        self.truncation = {"max_length": max_length}

    def to_str(self):
        return "{}"

    @classmethod
    def from_str(cls, _payload):
        return cls()

    def no_truncation(self):
        self.truncation = None

    def no_padding(self):
        return None

    def encode(self, text, *, add_special_tokens=False):
        ids = list(range(1, len(str(text).split()) + 1))
        if add_special_tokens:
            ids = [101, *ids, 102]
        return SimpleNamespace(ids=ids)

    @staticmethod
    def num_special_tokens_to_add(_is_pair):
        return 2


class _StubEmbedder:
    def __init__(self):
        self.model = SimpleNamespace(tokenizer=_StubTokenizer())
        self.closed = False

    def embed(self, texts, batch_size=None, parallel=None):
        assert not self.closed
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def close(self):
        self.closed = True


def _make_workspace(root, *, doc="a.md", body=None):
    root.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc).write_text(
        body or "# Alpha\n\nWorkspace body with enough text to index a real chunk.\n",
        encoding="utf-8",
    )


def _entry(wsid, root, name):
    return WorkspaceEntry(
        workspace_id=wsid, display_name=name, root_path=str(root),
        added_at="2026-07-01T00:00:00Z",
    )


def _meta(index_path, key):
    conn = connections.open_db(index_path)
    try:
        return metadata.get_meta(conn, key)
    finally:
        conn.close()


def _register_one(tmp_path):
    root = tmp_path / "repo-a"
    _make_workspace(root)
    register_workspace(_entry("ws-a", root, "repo-a"))
    from tests._authority_fixtures import (
        docs_source_stanza,
        sync_authority_with_registry,
    )
    sync_authority_with_registry({"ws-a": docs_source_stanza("ws-a")})
    return load_config(repo_root=root)


# --------------------------------------------------------------------------
# Gate: OFFLINE + live raises before any model session
# --------------------------------------------------------------------------
def test_offline_required_live_raises_before_any_session(tmp_path, monkeypatch):
    # THE oracle: with an offline decision under a live posture, the build must
    # raise ResidencyEscalationRequired before workspace resolution — so neither
    # the admission embedder nor the classifier session can load. make_embedder
    # and the public classifier loader are booby-trapped: if the gate let execution
    # reach them the test would see AssertionError, not the escalation.
    cfg = _register_one(tmp_path)
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: _EXHAUSTED)
    monkeypatch.setattr(
        embedders, "make_embedder",
        mock.Mock(side_effect=AssertionError("embedder loaded before the gate")),
    )
    monkeypatch.setattr(
        classifier_role, "load_default",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("classifier session loaded before the gate")
        ),
    )
    with pytest.raises(residency.ResidencyEscalationRequired):
        rebuild.build_global_index(cfg, load_registry())


def test_gate_offline_but_fenced_still_refuses_when_nothing_fits(tmp_path, monkeypatch):
    # Fencing removes the daemon's competing residency; it cannot create memory.
    # The kernel therefore preserves the admission verdict instead of gambling
    # on an under-budget model load that can freeze the host.
    monkeypatch.delenv("DAECORE_RESIDENCY", raising=False)
    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db")
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: _EXHAUSTED)
    fake_ctx = SimpleNamespace(
        descriptor=SimpleNamespace(minimum_posture=Posture.OFFLINE)
    )
    monkeypatch.setattr(
        "daecore.operations.runtime.current_operation_context", lambda: fake_ctx,
    )
    with pytest.raises(residency.ResidencyEscalationRequired) as excinfo:
        build_residency.residency_gate(cfg, residency.BuildClass.FULL)
    assert excinfo.value.decision.mode is residency.ResidencyMode.OFFLINE_REQUIRED


def test_gate_fenced_nothing_fits_refuses_without_loading_models(
    tmp_path, monkeypatch,
):
    # The corrected decider can rule offline-required because host RAM covers NO
    # rung of the ladder (_RAM_STARVED: budget 452 MiB < the 1536 MiB floor).
    # An offline operation must fail cleanly before loading either model.
    for name in (
        "DAECORE_RESIDENCY", "DAECORE_RAM_RESERVE_MB",
    ):
        monkeypatch.delenv(name, raising=False)
    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db")
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: _RAM_STARVED)
    fake_ctx = SimpleNamespace(
        descriptor=SimpleNamespace(minimum_posture=Posture.OFFLINE)
    )
    monkeypatch.setattr(
        "daecore.operations.runtime.current_operation_context", lambda: fake_ctx,
    )
    with pytest.raises(residency.ResidencyEscalationRequired) as excinfo:
        build_residency.residency_gate(cfg, residency.BuildClass.FULL)
    assert excinfo.value.decision.rule == "memory-insufficient"


def test_gate_fenced_with_a_fitting_mode_stays_unannotated(tmp_path, monkeypatch):
    # A fenced posture alone must not manufacture pressure: when the decider
    # finds a fitting mode, the gate returns that decision untouched — no floor
    # substitution, no mid_build annotation. A false annotation here would WARN
    # the doctor on every healthy fenced build and drain the signal. Killing
    # mutation: annotating on posture instead of on the offline verdict.
    for name in (
        "DAECORE_RESIDENCY", "DAECORE_RAM_RESERVE_MB",
    ):
        monkeypatch.delenv(name, raising=False)
    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db")
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: _MID)
    fake_ctx = SimpleNamespace(
        descriptor=SimpleNamespace(minimum_posture=Posture.OFFLINE)
    )
    monkeypatch.setattr(
        "daecore.operations.runtime.current_operation_context", lambda: fake_ctx,
    )
    decision = build_residency.residency_gate(cfg, residency.BuildClass.FULL)
    assert decision.mode is residency.ResidencyMode.SEQUENTIAL
    assert decision.rule == "sequential-fit"
    assert "mid_build" not in decision.to_payload()


def test_gate_live_offline_raises_and_carries_the_decision(tmp_path, monkeypatch):
    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db")
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: _EXHAUSTED)
    fake_ctx = SimpleNamespace(
        descriptor=SimpleNamespace(minimum_posture=Posture.LIVE)
    )
    monkeypatch.setattr(
        "daecore.operations.runtime.current_operation_context", lambda: fake_ctx,
    )
    with pytest.raises(residency.ResidencyEscalationRequired) as excinfo:
        build_residency.residency_gate(cfg, residency.BuildClass.FULL)
    assert excinfo.value.decision.mode is residency.ResidencyMode.OFFLINE_REQUIRED


def _build_recording_events(cfg, monkeypatch, *, snapshot, release_error=False):
    events: list = []

    def _fake_make(providers=None, model_id=None, cpu_batch_cap=None):
        events.append("embed_construct")

        class _E(_StubEmbedder):
            def embed(self, texts, batch_size=None, parallel=None):
                events.append("embed")
                return super().embed(texts, batch_size=batch_size, parallel=parallel)

            def close(self):
                super().close()
                events.append('embed_release')
                if release_error:
                    raise RuntimeError('embedding release failed')

        return _E()

    monkeypatch.setattr(embedders, "make_embedder", _fake_make)
    def forbidden(*args, **kwargs):
        raise AssertionError("classifier loaded")
    monkeypatch.setattr(classifier_role, "load_default", forbidden)
    captures = []
    def capture(*_args, **_kwargs):
        if captures:
            events.append('reprobe')
        captures.append(1)
        return snapshot
    monkeypatch.setattr(build_residency, 'capture_build_memory', capture)
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        rebuild.build_global_index(cfg, load_registry())
    return events


def test_build_releases_checked_inputs_when_model_release_fails(tmp_path, monkeypatch):
    from daecore.retrieval import file_ingest
    from daecore.storage.index import generations

    cfg = _register_one(tmp_path)
    store = file_ingest.packed_files.stored_file
    copies = []

    def observe(config, owner, read, **kwargs):
        # The reader read the step's private copy, never the file itself.
        checked, path = kwargs['captured'], Path(config.repo_root) / kwargs['source_path']
        assert checked != path and checked.read_bytes() == path.read_bytes()
        copies.append(checked)
        return store(config, owner, read, **kwargs)

    monkeypatch.setattr(file_ingest.packed_files, 'stored_file', observe)
    with pytest.raises(RuntimeError, match='embedding release failed'):
        _build_recording_events(cfg, monkeypatch, snapshot=_ROOMY, release_error=True)
    assert copies and all(not path.exists() for path in copies)
    # A retry can take the writer's lease. The failed release did not publish the candidate.
    with generations.generation_lease(cfg.index_path):
        assert not generations.index_exists(cfg.index_path)


# --------------------------------------------------------------------------
# Unknown CPU capacity
# --------------------------------------------------------------------------


def test_unknown_cpu_capacity_forces_batch_one_on_the_dense_session(
    tmp_path,
    monkeypatch,
):
    cfg = _register_one(tmp_path)
    observed_caps: list[int | None] = []

    def _make_embedder(**kwargs):
        observed_caps.append(kwargs.get("cpu_batch_cap"))
        return _StubEmbedder()

    monkeypatch.setattr(embedders, "make_embedder", _make_embedder)
    monkeypatch.setattr(
        embedders,
        "embed_providers_for_model",
        lambda _model: ["CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        build_residency, "capture_build_memory", lambda *_a, **_kwargs: _CPU_CONSTRAINED,
    )

    rebuild.build_global_index(cfg, load_registry())

    assert 1 in observed_caps


# --------------------------------------------------------------------------
# Decision persisted as daecore_meta, round-trips
# --------------------------------------------------------------------------
def test_residency_decision_meta_round_trips(tmp_path, monkeypatch):
    import json

    cfg = _register_one(tmp_path)
    monkeypatch.setattr(embedders, "make_embedder", lambda **_k: _StubEmbedder())
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: _ROOMY)
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        rebuild.build_global_index(cfg, load_registry())
    raw = _meta(str(cfg.index_path), "residency_decision")
    assert raw is not None
    payload = json.loads(raw)
    assert payload["mode"] == residency.ResidencyMode.SEQUENTIAL.value
    assert payload["rule"] == "sequential-fit"
    assert payload["build_class"] in ("full", "cold")


# --------------------------------------------------------------------------
# Capacity observations own future admission; throughput is only diagnostic.
def test_build_does_not_publish_a_throughput_residency_profile(tmp_path, monkeypatch):
    cfg = _register_one(tmp_path)
    _build_recording_events(cfg, monkeypatch, snapshot=_ROOMY)
    assert not (Path(cfg.index_path).parent / 'residency-profile.json').exists()


@pytest.mark.parametrize('snapshot', [_MID, _ROOMY])
def test_build_uses_only_the_embedding_lifetime(tmp_path, monkeypatch, snapshot):
    cfg = _register_one(tmp_path)
    events = _build_recording_events(cfg, monkeypatch, snapshot=snapshot)
    assert events.count('embed_construct') == 1
    assert events.index('embed_construct') < events.index('embed') < events.index('embed_release')
    assert 'reprobe' not in events
