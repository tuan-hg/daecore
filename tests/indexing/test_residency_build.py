"""Residency integration into the index build kernel.

Behavioral oracles for the gate, the shared build-local embedder lease, the
sequential-residency session dance, the CPU-classifier pin, the persisted
decision, sequential/coresident equivalence, and the measured coresidency
profile write. Every test drives stub models only — never a real model, never a
GPU — and pins the live probe in-body (overriding the conftest roomy default)
when it needs a specific residency mode.
"""
from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore import storage
from daecore.config import load_config
from daecore.inference import residency
from daecore.inference.accelerator import MemorySnapshot
from daecore.operations.contract import Posture
from daecore.retrieval import indexer
from daecore.retrieval.build import pipeline
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)
from tests.indexing.build.equivalence import assert_semantic_equivalent

_DIM = 768
_EXHAUSTED = MemorySnapshot(None, None, "none", None, None, "none")
_MID = MemorySnapshot(8192.0, 4170.0, "nvidia-smi", 16000.0, 8000.0, "psutil")
_ROOMY = MemorySnapshot(49152.0, 40960.0, "test", 65536.0, 49152.0, "test")
# Roomy VRAM but a host-RAM budget (2500 - 2048 default reserve = 452 MiB) below
# EVERY non-offline mode's declared need (floor: 1536 MiB), so decide() descends
# the whole ladder and rules offline-required / ram-escalation-offline.
_RAM_STARVED = MemorySnapshot(49152.0, 40960.0, "test", 8192.0, 2500.0, "psutil")


@pytest.fixture(autouse=True)
def _authority(index_and_store_write_authority):
    """Every build here runs under the projection-outbox capability (LIVE
    posture), the production surface that both mutates the store and replaces
    index generations — the same posture that makes the gate escalate."""
    yield


class _StubEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


class _StubClassifier:
    version = "stub-clf@1"
    tau_version = "stub-tau"

    def __init__(self, events=None):
        self._events = events

    def classify_batch(self, texts, *, on_progress=None):
        from daecore.inference.comprehension_classifier import FacetStamps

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
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\n',
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc).write_text(
        body or "# Alpha\n\nWorkspace body with enough text to index a real chunk.\n",
        encoding="utf-8",
    )


def _entry(wsid, root, name):
    return WorkspaceEntry(
        workspace_id=wsid, display_name=name, root_path=str(root),
        sources_origin="toml", added_at="2026-07-01T00:00:00Z",
    )


def _meta(index_path, key):
    conn = storage.open_db(index_path)
    try:
        return storage.get_meta(conn, key)
    finally:
        conn.close()


def _register_one(tmp_path):
    root = tmp_path / "repo-a"
    _make_workspace(root)
    register_workspace(_entry("ws-a", root, "repo-a"))
    return load_config(root / "daecore.toml", repo_root=root)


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
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _EXHAUSTED)
    monkeypatch.setattr(
        indexer, "make_embedder",
        mock.Mock(side_effect=AssertionError("embedder loaded before the gate")),
    )
    from daecore.inference.comprehension_classifier import ComprehensionClassifier

    monkeypatch.setattr(
        ComprehensionClassifier, "_load",
        lambda self: (_ for _ in ()).throw(
            AssertionError("classifier session loaded before the gate")
        ),
    )
    with pytest.raises(residency.ResidencyEscalationRequired):
        indexer.build_global_index(cfg, load_registry())


def test_gate_offline_but_fenced_still_refuses_when_nothing_fits(tmp_path, monkeypatch):
    # Fencing removes the daemon's competing residency; it cannot create memory.
    # The kernel therefore preserves the admission verdict instead of gambling
    # on an under-budget model load that can freeze the host.
    monkeypatch.delenv("DAECORE_RESIDENCY", raising=False)
    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db")
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _EXHAUSTED)
    fake_ctx = SimpleNamespace(
        descriptor=SimpleNamespace(minimum_posture=Posture.OFFLINE)
    )
    monkeypatch.setattr(
        "daecore.operations.runtime.current_operation_context", lambda: fake_ctx,
    )
    with pytest.raises(residency.ResidencyEscalationRequired) as excinfo:
        indexer._residency_gate(cfg, residency.BuildClass.FULL)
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
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _RAM_STARVED)
    fake_ctx = SimpleNamespace(
        descriptor=SimpleNamespace(minimum_posture=Posture.OFFLINE)
    )
    monkeypatch.setattr(
        "daecore.operations.runtime.current_operation_context", lambda: fake_ctx,
    )
    with pytest.raises(residency.ResidencyEscalationRequired) as excinfo:
        indexer._residency_gate(cfg, residency.BuildClass.FULL)
    assert excinfo.value.decision.rule == "ram-escalation-offline"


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
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _MID)
    fake_ctx = SimpleNamespace(
        descriptor=SimpleNamespace(minimum_posture=Posture.OFFLINE)
    )
    monkeypatch.setattr(
        "daecore.operations.runtime.current_operation_context", lambda: fake_ctx,
    )
    decision = indexer._residency_gate(cfg, residency.BuildClass.FULL)
    assert decision.mode is residency.ResidencyMode.SEQUENTIAL
    assert decision.rule == "sequential-fit"
    assert "mid_build" not in decision.to_payload()


def test_reembed_gate_raises_offline_live_before_model_load(tmp_path, monkeypatch):
    # reembed re-vectors every chunk, so it escalates like a heavy build. The
    # gate sits after the two full-build fallbacks (populated + drift) and before
    # this path's embedder load; booby-trap make_embedder to prove no session
    # precedes the escalation.
    cfg = _register_one(tmp_path)
    monkeypatch.setattr(indexer, "_existing_index_is_populated", lambda p: True)
    monkeypatch.setattr(indexer, "_reembed_content_drift", lambda c: None)
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _EXHAUSTED)
    monkeypatch.setattr(
        indexer, "make_embedder",
        mock.Mock(side_effect=AssertionError("embedder loaded before reembed gate")),
    )
    with pytest.raises(residency.ResidencyEscalationRequired):
        indexer.reembed_index(cfg)


def test_gate_live_offline_raises_and_carries_the_decision(tmp_path, monkeypatch):
    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db")
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _EXHAUSTED)
    fake_ctx = SimpleNamespace(
        descriptor=SimpleNamespace(minimum_posture=Posture.LIVE)
    )
    monkeypatch.setattr(
        "daecore.operations.runtime.current_operation_context", lambda: fake_ctx,
    )
    with pytest.raises(residency.ResidencyEscalationRequired) as excinfo:
        indexer._residency_gate(cfg, residency.BuildClass.FULL)
    assert excinfo.value.decision.mode is residency.ResidencyMode.OFFLINE_REQUIRED


# --------------------------------------------------------------------------
# Gate: stored coresidency proof consulted only under THIS build's embedder
# --------------------------------------------------------------------------
def test_gate_ignores_profile_measured_under_a_different_embedder(tmp_path, monkeypatch):
    # Model-swap guard: a coresidency proof measured under a DIFFERENT embedder
    # must not widen a constrained host built under this one. _MID fits the
    # coresident budget on free VRAM but is not roomy, so ONLY a consulted proven
    # profile could reach CORESIDENT. With a mismatched perf_sig the profile is
    # dropped and the gate stays SEQUENTIAL. Killing mutation: dropping the
    # perf_sig prefix guard -> the stale proof widens to CORESIDENT.
    monkeypatch.delenv("DAECORE_RESIDENCY", raising=False)
    cfg = SimpleNamespace(
        index_path=tmp_path / "home" / "index.db",
        embedder_model="daecore/bge-base-lora",
    )
    residency.save_residency_profile(
        indexer._residency_profile_path(cfg),
        residency.ResidencyProfile(
            version=1,
            perf_sig="some-other-embedder|seq512|cpu|-",
            coresident_proven=True,
            measured_at=1.0,
        ),
    )
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _MID)
    decision = indexer._residency_gate(cfg, residency.BuildClass.FULL)
    assert decision.mode is residency.ResidencyMode.SEQUENTIAL, decision.rule
    assert decision.rule == "sequential-fit", decision.rule
    assert decision.profile_used is False


def test_gate_consults_profile_matching_this_embedder(tmp_path, monkeypatch):
    # Companion to the model-swap guard: a proof whose perf_sig prefix DOES match
    # this embedder is still consulted and widens the same constrained host to
    # CORESIDENT. Killing mutation: a fix that unconditionally drops the profile
    # (which would pass the model-swap test trivially) fails here.
    monkeypatch.delenv("DAECORE_RESIDENCY", raising=False)
    cfg = SimpleNamespace(
        index_path=tmp_path / "home" / "index.db",
        embedder_model="daecore/bge-base-lora",
    )
    residency.save_residency_profile(
        indexer._residency_profile_path(cfg),
        residency.ResidencyProfile(
            version=1,
            perf_sig=f"{cfg.embedder_model}|seq512|cpu|-",
            coresident_proven=True,
            measured_at=1.0,
        ),
    )
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _MID)
    decision = indexer._residency_gate(cfg, residency.BuildClass.FULL)
    assert decision.mode is residency.ResidencyMode.CORESIDENT, decision.rule
    assert decision.rule == "coresident-profile", decision.rule
    assert decision.profile_used is True


# --------------------------------------------------------------------------
# Shared build-local embedder lease: admission + embed, construction per mode
# --------------------------------------------------------------------------
def _run_with_forced_admission_embed(cfg, monkeypatch, *, snapshot):
    """Build cfg with a counting make_embedder and a forced admission-time embed
    through the shared lease. Returns the construction count."""
    constructs: list = []

    def _fake_make(providers=None, model_id=None):
        constructs.append(1)
        return _StubEmbedder()

    monkeypatch.setattr(indexer, "make_embedder", _fake_make)
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: snapshot)
    monkeypatch.setattr(indexer, "_load_ingest_classifier", lambda c, providers=None: None)

    orig_resolve = indexer._resolve_workspace_config

    def _wrap_resolve(entry, *, embed_lease=None, **kw):
        # Simulate the admission Stage-2 gate embedding through the shared lease.
        if embed_lease is not None:
            list(embed_lease.embed(["probe knowledge text"]))
        return orig_resolve(entry, embed_lease=embed_lease, **kw)

    monkeypatch.setattr(indexer, "_resolve_workspace_config", _wrap_resolve)
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        result = indexer.build_global_index(cfg, load_registry())
    assert result["chunk_count"] >= 1
    return constructs


def test_coresident_reuses_one_session_across_admission_and_embed(tmp_path, monkeypatch):
    # CORESIDENT: admission builds the session, the embed pass reuses it — one
    # construction total. Killing mutation: a separate embed-pass embedder (not
    # the shared lease) -> two constructions.
    cfg = _register_one(tmp_path)
    constructs = _run_with_forced_admission_embed(cfg, monkeypatch, snapshot=_ROOMY)
    assert len(constructs) == 1


def test_sequential_rebuilds_after_release_two_constructions(tmp_path, monkeypatch):
    # SEQUENTIAL: admission builds, the lease is released before classify, and
    # the embed pass rebuilds — two constructions, but never two live at once.
    # Killing mutation: not releasing -> one construction (embed reuses the
    # admission session, breaking the never-coresident guarantee).
    cfg = _register_one(tmp_path)
    constructs = _run_with_forced_admission_embed(cfg, monkeypatch, snapshot=_MID)
    assert len(constructs) == 2


# --------------------------------------------------------------------------
# SEQUENTIAL: classifier released before embedder construction, re-probe between
# --------------------------------------------------------------------------
def _build_recording_events(cfg, monkeypatch, *, snapshot):
    events: list = []
    clf = _StubClassifier(events=events)

    def _fake_make(providers=None, model_id=None):
        events.append("embed_construct")

        class _E:
            def embed(self, texts, batch_size=None, parallel=None):
                events.append("embed")
                return [np.ones(_DIM, dtype=np.float32) for _ in texts]

        return _E()

    monkeypatch.setattr(indexer, "make_embedder", _fake_make)
    monkeypatch.setattr(indexer, "_load_ingest_classifier", lambda c, providers=None: clf)
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: snapshot)
    monkeypatch.setattr(
        pipeline, "probe_memory_snapshot",
        lambda **_k: events.append("reprobe") or snapshot,
    )
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        indexer.build_global_index(cfg, load_registry())
    return events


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

    def _fake_load_default(providers=None):
        captured.append(providers)
        return _StubClassifier()

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default", _fake_load_default,
    )
    monkeypatch.setattr(indexer, "make_embedder", lambda **_k: _StubEmbedder())
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _MID)
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        os.environ["DAECORE_RESIDENCY"] = "cpu"  # forces SEQUENTIAL_CPU_CLASSIFIER
        indexer.build_global_index(cfg, load_registry())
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


# --------------------------------------------------------------------------
# Decision persisted as daecore_meta, round-trips
# --------------------------------------------------------------------------
def test_residency_decision_meta_round_trips(tmp_path, monkeypatch):
    import json

    cfg = _register_one(tmp_path)
    monkeypatch.setattr(indexer, "make_embedder", lambda **_k: _StubEmbedder())
    monkeypatch.setattr(indexer, "_load_ingest_classifier", lambda c, providers=None: None)
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: _ROOMY)
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        indexer.build_global_index(cfg, load_registry())
    raw = _meta(str(cfg.index_path), "residency_decision")
    assert raw is not None
    payload = json.loads(raw)
    assert payload["mode"] == residency.ResidencyMode.CORESIDENT.value
    assert payload["rule"] == "coresident-roomy"
    assert payload["build_class"] in ("full", "cold")


# --------------------------------------------------------------------------
# Sequential and coresident builds are semantically equivalent
# --------------------------------------------------------------------------
def test_sequential_and_coresident_are_semantically_equivalent(tmp_path, monkeypatch):
    cfg = _register_one(tmp_path)
    monkeypatch.setattr(indexer, "make_embedder", lambda **_k: _StubEmbedder())
    monkeypatch.setattr(
        indexer, "_load_ingest_classifier", lambda c, providers=None: _StubClassifier(),
    )

    def _build(index_path, snapshot):
        monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: snapshot)
        target_cfg = replace(cfg, index_path=index_path)
        with mock.patch.dict(os.environ):
            os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
            indexer.build_global_index(target_cfg, load_registry())
        from daecore.storage.index_generations import read_pointer

        return read_pointer(index_path).path

    coresident = _build(tmp_path / "home" / "coresident.db", _ROOMY)
    sequential = _build(tmp_path / "home" / "sequential.db", _MID)
    # Same stub models, so the two residency paths must produce byte-identical
    # retrieval semantics — residency only changes session lifetimes.
    assert_semantic_equivalent(sequential, coresident)


# --------------------------------------------------------------------------
# Measured coresidency profile: written only after a healthy coresident build
# --------------------------------------------------------------------------
def test_profile_write_is_gated_on_coresident_mode(tmp_path, monkeypatch):
    cfg = _register_one(tmp_path)
    monkeypatch.setattr(indexer, "make_embedder", lambda **_k: _StubEmbedder())
    monkeypatch.setattr(indexer, "_load_ingest_classifier", lambda c, providers=None: None)
    calls: list = []
    monkeypatch.setattr(
        indexer, "_maybe_write_residency_profile",
        lambda *a, **k: calls.append(k.get("measured")),
    )

    def _build(snapshot):
        calls.clear()
        monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: snapshot)
        with mock.patch.dict(os.environ):
            os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
            indexer.build_global_index(cfg, load_registry())
        return list(calls)

    # CORESIDENT auto build -> the writer is consulted.
    assert _build(_ROOMY), "coresident build must consult the profile writer"
    # SEQUENTIAL build -> the writer is never consulted (killing mutation:
    # writing after sequential).
    assert _build(_MID) == [], "sequential build must not write a profile"


def test_profile_written_when_healthy_not_when_degraded(tmp_path, monkeypatch):
    model = "daecore/bge-base-lora"
    cfg = SimpleNamespace(index_path=tmp_path / "home" / "index.db", embedder_model=model)
    path = indexer._residency_profile_path(cfg)
    classifier = _StubClassifier()

    healthy = {"embed_ms": 40.0, "embed_n": 512, "classify_ms": 20.0, "classify_n": 512}
    prior = {
        "sig": indexer._ingest_perf_sig(model, classifier),
        "best": {"embed_ms": 20.0, "classify_ms": 12.0},
    }

    # Healthy: within 3x of the prior best -> profile written.
    indexer._maybe_write_residency_profile(
        cfg, classifier, measured=healthy, prior_perf=prior,
    )
    assert path.exists()
    written = residency.load_residency_profile(path)
    assert written is not None and written.coresident_proven is True

    # Degraded: 5x slower than the prior best -> nothing written (killing
    # mutation: writing when degraded).
    path.unlink()
    degraded = {"embed_ms": 200.0, "embed_n": 512, "classify_ms": 20.0, "classify_n": 512}
    indexer._maybe_write_residency_profile(
        cfg, classifier, measured=degraded, prior_perf=prior,
    )
    assert not path.exists()

    # No measured throughput (stub-sized build) -> not proven, nothing written.
    tiny = {"embed_ms": 5.0, "embed_n": 3, "classify_ms": None, "classify_n": 0}
    indexer._maybe_write_residency_profile(
        cfg, classifier, measured=tiny, prior_perf=None,
    )
    assert not path.exists()
