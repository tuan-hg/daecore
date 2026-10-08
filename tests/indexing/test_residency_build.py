"""Residency decisions and model lifetime inside the index build kernel."""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.inference import residency
from daecore.inference.roles import classifier as classifier_role
from daecore.operations.contract import Posture
from daecore.retrieval import embedders
from daecore.retrieval.build import global_build
from daecore.retrieval.build import residency as build_residency
from daecore.storage.index import connections, metadata
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)
from tests._helpers.memory_capacity import build_memory
from tests.indexing.build.equivalence import assert_semantic_equivalent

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


class _StubClassifier:
    version = "stub-clf@1"
    tau_version = "stub-tau"

    def __init__(self, events=None):
        self._events = events

    def classify_batch(self, texts, *, on_progress=None):
        from daecore.inference.roles.classifier import FacetStamps

        if self._events is not None:
            self._events.append("classify")
        return [
            FacetStamps(
                content_types=("mechanism",),
                posteriors={"mechanism": 0.8},
                classifier_version=self.version,
                tau_version=self.tau_version,
            )
            for _ in texts
        ]

    def release(self):
        if self._events is not None:
            self._events.append("clf_release")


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
    # and the classifier _load are booby-trapped: if the gate let execution
    # reach them the test would see AssertionError, not the escalation.
    cfg = _register_one(tmp_path)
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: _EXHAUSTED)
    monkeypatch.setattr(
        embedders, "make_embedder",
        mock.Mock(side_effect=AssertionError("embedder loaded before the gate")),
    )
    from daecore.inference.roles.classifier import FacetClassifier

    monkeypatch.setattr(
        FacetClassifier, "_load",
        lambda self: (_ for _ in ()).throw(
            AssertionError("classifier session loaded before the gate")
        ),
    )
    with pytest.raises(residency.ResidencyEscalationRequired):
        global_build.build_global_index(cfg, load_registry())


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
        "DAECORE_RESIDENCY", "DAECORE_RAM_RESERVE_MB", "DAECORE_VRAM_RESERVE_MB",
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
        "DAECORE_RESIDENCY", "DAECORE_RAM_RESERVE_MB", "DAECORE_VRAM_RESERVE_MB",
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


# --------------------------------------------------------------------------
# Gate: stored coresidency proof consulted only under THIS build's embedder
# --------------------------------------------------------------------------
@pytest.mark.parametrize('model_id', ['current/model', 'retired/model'])
def test_legacy_throughput_profile_never_widens_live_admission(tmp_path, monkeypatch, model_id):
    import json
    cfg = SimpleNamespace(index_path=tmp_path / 'index.db', embedder_model='current/model')
    (tmp_path / 'residency-profile.json').write_text(json.dumps({
        'version': 1, 'perf_sig': model_id + '|seq512|cpu|-',
        'coresident_proven': True, 'measured_at': 1.0,
    }))
    monkeypatch.setattr(build_residency, 'capture_build_memory', lambda *_a, **_k: _MID)
    assert build_residency.residency_gate(cfg, residency.BuildClass.FULL).mode is residency.ResidencyMode.SEQUENTIAL
    assert not (tmp_path / 'residency-profile.json').exists()


def _build_recording_events(cfg, monkeypatch, *, snapshot, release_error=False):
    events: list = []
    clf = _StubClassifier(events=events)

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
    monkeypatch.setattr(classifier_role, "load_default", lambda *, providers=None, resident=False: clf)
    captures = []
    def capture(*_args, **_kwargs):
        if captures:
            events.append('reprobe')
        captures.append(1)
        return snapshot
    monkeypatch.setattr(build_residency, 'capture_build_memory', capture)
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        global_build.build_global_index(cfg, load_registry())
    return events


def test_build_releases_source_snapshots_when_model_release_fails(tmp_path, monkeypatch):
    from daecore.retrieval.build import discovery

    cfg = _register_one(tmp_path)
    cleaned = []
    release = discovery.release_discovery_content_snapshot

    def observed(config):
        result = release(config)
        cleaned.append(config)
        return result

    monkeypatch.setattr(discovery, 'release_discovery_content_snapshot', observed)
    with pytest.raises(ExceptionGroup, match='embedding sessions'):
        _build_recording_events(cfg, monkeypatch, snapshot=_ROOMY, release_error=True)
    assert len(cleaned) == 1


def test_sequential_releases_classifier_then_reprobes_then_builds_embedder(
    tmp_path, monkeypatch,
):
    cfg = _register_one(tmp_path)
    events = _build_recording_events(cfg, monkeypatch, snapshot=_MID)
    assert "clf_release" in events
    assert "reprobe" in events
    assert "embed_construct" in events
    # Ordered: release the classifier, re-probe, THEN construct the embedder.
    # Killing mutation: dropping the release -> 'clf_release' absent -> fails;
    # constructing the embedder first -> order assert fails.
    assert events.index("clf_release") < events.index("reprobe")
    assert events.index("reprobe") < events.index("embed_construct")


def test_coresident_neither_releases_the_classifier_nor_reprobes(tmp_path, monkeypatch):
    cfg = _register_one(tmp_path)
    events = _build_recording_events(cfg, monkeypatch, snapshot=_ROOMY)
    assert "embed_construct" in events
    assert "clf_release" not in events
    assert "reprobe" not in events


# --------------------------------------------------------------------------
# SEQUENTIAL_CPU_CLASSIFIER: the classifier is pinned to CPU providers
# --------------------------------------------------------------------------
def test_cpu_classifier_mode_pins_cpu_providers(tmp_path, monkeypatch):
    cfg = _register_one(tmp_path)
    captured: list = []
    from daecore.inference.profile import ModelRole, profile_for_mode

    CUDA_PROFILE = profile_for_mode('cuda')

    # A write placement is CUDA in this real profile; it cannot stand in for
    # the build's explicitly selected CPU-classifier residency.
    monkeypatch.setattr('daecore.inference.providers.placement', CUDA_PROFILE.placement)
    assert CUDA_PROFILE.placement(ModelRole.WRITE_CLASSIFICATION).provider_chain[0] == 'CUDAExecutionProvider'

    def _fake_load_default(providers=None, resident=False):
        assert resident is False, 'a build must keep its own model release boundary'
        captured.append(providers)
        return _StubClassifier()

    monkeypatch.setattr(
        classifier_role, "load_default", _fake_load_default,
    )
    monkeypatch.setattr(embedders, "make_embedder", lambda **_k: _StubEmbedder())
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: _MID)
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        os.environ["DAECORE_RESIDENCY"] = "cpu"  # forces SEQUENTIAL_CPU_CLASSIFIER
        global_build.build_global_index(cfg, load_registry())
    # The classifier is loaded with the CPU provider pin; the GPU-first default
    # (None) would leave the classifier contending for the accelerator.
    assert captured, "the classifier was never loaded"
    assert all(p == ["CPUExecutionProvider"] for p in captured)


def test_cpu_classifier_mode_uses_sequential_session_lifetimes(tmp_path, monkeypatch):
    """CPU execution relieves VRAM; it must not keep both sessions resident."""
    cfg = _register_one(tmp_path)
    monkeypatch.setenv("DAECORE_RESIDENCY", "cpu")
    events = _build_recording_events(cfg, monkeypatch, snapshot=_MID)

    assert events.index("clf_release") < events.index("reprobe")
    assert events.index("reprobe") < events.index("embed_construct")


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
        embedders, "make_admission_embedder", lambda **_kwargs: _StubEmbedder(),
    )
    monkeypatch.setattr(
        embedders,
        "embed_providers_for_model",
        lambda _model: ["CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        build_residency, "capture_build_memory", lambda *_a, **_kwargs: _CPU_CONSTRAINED,
    )
    monkeypatch.setattr(
        classifier_role, "load_default", lambda *, providers=None, resident=False: None,
    )

    global_build.build_global_index(cfg, load_registry())

    assert 1 in observed_caps


# --------------------------------------------------------------------------
# Decision persisted as daecore_meta, round-trips
# --------------------------------------------------------------------------
def test_residency_decision_meta_round_trips(tmp_path, monkeypatch):
    import json

    cfg = _register_one(tmp_path)
    monkeypatch.setattr(embedders, "make_embedder", lambda **_k: _StubEmbedder())
    monkeypatch.setattr(classifier_role, "load_default", lambda *, providers=None, resident=False: None)
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: _ROOMY)
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        global_build.build_global_index(cfg, load_registry())
    raw = _meta(str(cfg.index_path), "residency_decision")
    assert raw is not None
    payload = json.loads(raw)
    assert payload["mode"] == residency.ResidencyMode.CORESIDENT.value
    assert payload["rule"] == "coresident-fit"
    assert payload["build_class"] in ("full", "cold")


# --------------------------------------------------------------------------
# Sequential and coresident builds are semantically equivalent
# --------------------------------------------------------------------------
def test_sequential_and_coresident_are_semantically_equivalent(tmp_path, monkeypatch):
    cfg = _register_one(tmp_path)
    monkeypatch.setattr(embedders, "make_embedder", lambda **_k: _StubEmbedder())
    monkeypatch.setattr(
        classifier_role, "load_default",
        lambda *, providers=None, resident=False: _StubClassifier(),
    )

    def _build(index_path, snapshot):
        monkeypatch.setattr(build_residency, "capture_build_memory", lambda *_a, **_k: snapshot)
        target_cfg = replace(cfg, index_path=index_path)
        with mock.patch.dict(os.environ):
            os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
            global_build.build_global_index(target_cfg, load_registry())
        from daecore.storage.index.pointer import read_pointer

        return read_pointer(index_path).path

    coresident = _build(tmp_path / "home" / "coresident.db", _ROOMY)
    sequential = _build(tmp_path / "home" / "sequential.db", _MID)
    # Same stub models, so the two residency paths must produce byte-identical
    # retrieval semantics — residency only changes session lifetimes.
    assert_semantic_equivalent(sequential, coresident)


# --------------------------------------------------------------------------
# Capacity observations own future admission; throughput is only diagnostic.
def test_build_does_not_publish_a_throughput_residency_profile(tmp_path, monkeypatch):
    cfg = _register_one(tmp_path)
    _build_recording_events(cfg, monkeypatch, snapshot=_ROOMY)
    assert not (Path(cfg.index_path).parent / 'residency-profile.json').exists()


@pytest.mark.parametrize('target,domain', [('accelerator', 'device'), ('accelerator', 'host'), ('cpu', 'host')])
def test_boundary_pressure_records_live_evidence_without_changing_results(tmp_path, monkeypatch, target, domain):
    import json
    cfg = _register_one(tmp_path)
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_kwargs: _StubEmbedder())
    monkeypatch.setattr(classifier_role, "load_default", lambda *args, **kwargs: _StubClassifier())
    initial = replace(_MID, embedder_target=target)
    if target == 'cpu':
        initial = replace(initial, device_embedder=residency.ModelNeed(0))
    constrained = replace(initial, **{domain: replace(getattr(initial, domain), available_bytes=0)})
    observations = iter((initial, constrained))
    monkeypatch.setattr(build_residency, 'capture_build_memory', lambda *args, **kwargs: next(observations))
    result = global_build.build_global_index(cfg, load_registry())
    assert result['chunk_count'] >= 1
    receipt = json.loads(_meta(str(cfg.index_path), 'residency_decision'))
    assert receipt['mode'] == residency.ResidencyMode.SEQUENTIAL.value
    assert receipt['mid_build']['embedder_fits'] is False
    assert receipt['mid_build']['pressure'] is True
    assert receipt['mid_build']['available_bytes'] == (4 << 30 if target == 'accelerator' and domain == 'host' else 0)
    if domain == 'host':
        assert receipt['mid_build']['host_available_bytes'] == 0
        assert receipt['mid_build']['host_embedder_fits'] is False
