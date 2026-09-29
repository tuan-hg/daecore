"""Unit tests for the automatic offline-escalation seam.

Every test fakes the memory probe and/or the pure residency decision at the
consuming seam (`resource_posture.probe_memory_snapshot` / `.decide`), so no
test touches real hardware.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.inference.accelerator import MemorySnapshot
from daecore.inference.residency import (
    BuildClass,
    ResidencyDecision,
    ResidencyMode,
    ResidencyProfile,
)
from daecore.operations import resource_posture as rp
from daecore.operations.registry import (
    REFRESH_OFFLINE_OPERATION_TYPE,
    REFRESH_OPERATION_TYPE,
    descriptor_for,
)


def _snapshot() -> MemorySnapshot:
    return MemorySnapshot(
        vram_total_mb=8192.0,
        vram_free_mb=512.0,
        vram_source="pynvml",
        ram_total_mb=16384.0,
        ram_available_mb=4096.0,
        ram_source="psutil",
    )


def _decision(mode: ResidencyMode, *, build_class: BuildClass = BuildClass.FULL) -> ResidencyDecision:
    return ResidencyDecision(
        mode=mode,
        rule="test-rule",
        reason="test reason",
        build_class=build_class,
        vram_total_mb=8192.0,
        vram_free_mb=512.0,
        ram_total_mb=16384.0,
        ram_available_mb=4096.0,
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        quantized_free_mb=512.0,
        profile_used=False,
        override=None,
    )


def _refresh_args(**flags):
    base = {"cold": False, "reembed_only": False, "rebuild_global": False}
    base.update(flags)
    return SimpleNamespace(**base)


def _cfg():
    # A config with a resolvable index_path (its parent hosts the residency
    # profile the decision reads). The path is intentionally absent so
    # load_residency_profile yields the conservative None.
    return SimpleNamespace(index_path="does-not-exist-xyz/index.db")


# --- classify_refresh_build -------------------------------------------------


def test_classify_returns_none_for_ordinary_bare_scoped_refresh():
    # Behavior: a bare refresh with no hard authority drift remains scoped and
    # must never escalate. Defect guarded: forcing an ordinary lightweight
    # refresh into exclusive offline maintenance.
    assert rp.classify_refresh_build(_refresh_args(), config=object()) is None


def test_classify_bare_hard_refresh_as_cold(monkeypatch):
    # A plain refresh promotes to the global cold build when authority geometry
    # is pending. Dispatch must price that implicit build before it opens the
    # live operation scope, or a constrained host can refuse every rerun.
    monkeypatch.setattr(
        "daecore.config.application.hard_refresh_required",
        lambda _config: True,
    )

    assert rp.classify_refresh_build(_refresh_args(), object()) is BuildClass.COLD


def test_classify_reembed_only_is_reembed():
    # Behavior: an embedder re-vector is classified REEMBED. Killing mutation:
    # classify treating reembed as None (never escalating an embedder swap).
    assert rp.classify_refresh_build(_refresh_args(reembed_only=True), object()) is BuildClass.REEMBED


def test_classify_global_is_full_when_serving_index_resolves(monkeypatch):
    # Behavior: --all with an existing serving index is a FULL rebuild.
    # Killing mutation: classify hard-coding COLD (which would over-reserve).
    monkeypatch.setattr(rp, "_serving_index_resolves", lambda _c: True)
    assert rp.classify_refresh_build(_refresh_args(rebuild_global=True), object()) is BuildClass.FULL


def test_classify_global_is_cold_when_no_serving_index(monkeypatch):
    # Behavior: --all with nothing servable yet is a COLD build. Killing
    # mutation: classify hard-coding FULL regardless of serving state.
    monkeypatch.setattr(rp, "_serving_index_resolves", lambda _c: False)
    assert rp.classify_refresh_build(_refresh_args(rebuild_global=True), object()) is BuildClass.COLD


def test_classify_explicit_cold_is_cold_with_a_serving_index(monkeypatch):
    monkeypatch.setattr(rp, "_serving_index_resolves", lambda _c: True)

    assert rp.classify_refresh_build(
        _refresh_args(rebuild_global=True, cold=True),
        object(),
    ) is BuildClass.COLD


def test_profile_path_matches_the_build_kernel_location():
    # Consistency oracle: the CLI pre-admission decision must read the SAME
    # residency profile the build kernel reads/writes (beside the served index).
    # If they diverge, a measured profile could widen the kernel's decision
    # while the CLI ignores it and over-escalates to offline. Killing mutation:
    # resolving the profile from <home>/state instead of beside the index.
    from daecore.retrieval import indexer

    config = SimpleNamespace(index_path="some/dir/index.db")
    assert rp._residency_profile_path(config) == indexer._residency_profile_path(config)


def test_serving_index_resolves_reads_false_on_broken_pointer(monkeypatch):
    # Behavior: a broken/absent activation pointer raises from the resolver and
    # must read as 'nothing servable' (COLD), never crash classification.
    # Killing mutation: dropping the guard so the raise propagates.
    import daecore.storage.index_generations as gens

    def _boom(_base):
        raise gens.GenerationActivationError("dangling pointer")

    monkeypatch.setattr(gens, "index_exists", _boom)
    assert rp._serving_index_resolves(SimpleNamespace(index_path="x")) is False


# --- resolve_cli_residency --------------------------------------------------


def test_resolve_passes_through_non_refresh_without_probing(monkeypatch):
    # Behavior: a non-refresh operation type is never classified/probed.
    # Defect guarded: probing hardware (or escalating) for unrelated commands.
    # Killing mutation: dropping the early return so decide runs.
    monkeypatch.setattr(rp, "decide", lambda *a, **k: pytest.fail("decide must not run"))
    monkeypatch.setattr(
        rp, "probe_memory_snapshot", lambda *a, **k: pytest.fail("probe must not run")
    )
    out_type, decision = rp.resolve_cli_residency(
        "daecore.cli.status", _refresh_args(rebuild_global=True), object()
    )
    assert out_type == "daecore.cli.status"
    assert decision is None


def test_resolve_passes_through_scoped_refresh_untouched(monkeypatch):
    # Boundary family: the SCOPED refresh neighbour of a build-shaped refresh.
    # It classifies None, so resolve returns the live type + None WITHOUT
    # probing/deciding. Killing mutation: escalating scoped refresh.
    monkeypatch.setattr(rp, "decide", lambda *a, **k: pytest.fail("decide must not run"))
    monkeypatch.setattr(
        rp, "probe_memory_snapshot", lambda *a, **k: pytest.fail("probe must not run")
    )
    out_type, decision = rp.resolve_cli_residency(REFRESH_OPERATION_TYPE, _refresh_args(), object())
    assert out_type == REFRESH_OPERATION_TYPE
    assert decision is None


def test_resolve_rewrites_to_offline_on_offline_required(monkeypatch):
    # Behavior: a build-shaped refresh whose decision is offline-required is
    # admitted under the minted offline type, carrying the SAME decision.
    # Killing mutation: returning the live type on offline-required (which would
    # take the shared live lease and dead-lock the fence).
    monkeypatch.setattr(rp, "_serving_index_resolves", lambda _c: True)
    monkeypatch.setattr(rp, "probe_memory_snapshot", lambda *a, **k: _snapshot())
    made = _decision(ResidencyMode.OFFLINE_REQUIRED)
    monkeypatch.setattr(rp, "decide", lambda *a, **k: made)
    out_type, decision = rp.resolve_cli_residency(
        REFRESH_OPERATION_TYPE, _refresh_args(rebuild_global=True), _cfg()
    )
    assert out_type == REFRESH_OFFLINE_OPERATION_TYPE
    assert decision is made  # exact object: cmd_refresh binds what it was admitted under


def test_resolve_keeps_live_type_for_live_fit_decision(monkeypatch):
    # Behavior: a build-shaped refresh that FITS live keeps the live type but
    # still returns the decision. Killing mutation: rewriting to offline for any
    # non-None decision (which would fence every full rebuild).
    monkeypatch.setattr(rp, "_serving_index_resolves", lambda _c: True)
    monkeypatch.setattr(rp, "probe_memory_snapshot", lambda *a, **k: _snapshot())
    made = _decision(ResidencyMode.SEQUENTIAL)
    monkeypatch.setattr(rp, "decide", lambda *a, **k: made)
    out_type, decision = rp.resolve_cli_residency(
        REFRESH_OPERATION_TYPE, _refresh_args(rebuild_global=True), _cfg()
    )
    assert out_type == REFRESH_OPERATION_TYPE
    assert decision is made


def test_decide_forwards_daecore_residency_override(monkeypatch):
    # Behavior: the DAECORE_RESIDENCY env override reaches decide() verbatim, so
    # an operator can force offline. Killing mutation: dropping override=.
    monkeypatch.setenv("DAECORE_RESIDENCY", "offline")
    monkeypatch.setattr(rp, "probe_memory_snapshot", lambda *a, **k: _snapshot())
    captured = {}

    def _fake_decide(build_class, snapshot, **kw):
        captured.update(kw)
        captured["build_class"] = build_class
        return _decision(ResidencyMode.OFFLINE_REQUIRED)

    monkeypatch.setattr(rp, "decide", _fake_decide)
    rp._decide_for_build_class(BuildClass.FULL, _cfg())
    assert captured["override"] == "offline"
    assert captured["build_class"] is BuildClass.FULL


def test_pre_admission_prices_the_detected_cpu_embedder(monkeypatch):
    monkeypatch.setattr(rp, "probe_memory_snapshot", lambda *a, **k: _snapshot())
    monkeypatch.setattr(rp, "_embedder_providers", lambda: ["CPUExecutionProvider"])
    captured = {}

    def _fake_decide(build_class, snapshot, **kwargs):
        captured.update(kwargs)
        return _decision(ResidencyMode.SEQUENTIAL)

    monkeypatch.setattr(rp, "decide", _fake_decide)
    rp._decide_for_build_class(BuildClass.FULL, _cfg())

    assert captured["embedder_target"] == "cpu"


def test_pre_admission_ignores_profile_for_a_different_embedder(
    tmp_path, monkeypatch,
):
    """CLI routing and the kernel must reject the same stale profile."""
    config = SimpleNamespace(
        index_path=tmp_path / "index.db",
        embedder_model="current/model",
    )
    monkeypatch.setattr(rp, "probe_memory_snapshot", lambda *a, **k: _snapshot())
    monkeypatch.setattr(
        rp,
        "load_residency_profile",
        lambda _path: ResidencyProfile(
            version=1,
            perf_sig="retired/model|seq512|vulkan|classifier",
            coresident_proven=True,
            measured_at=1.0,
        ),
    )
    captured = {}

    def _fake_decide(*args, **kwargs):
        captured["profile"] = kwargs["profile"]
        return _decision(ResidencyMode.OFFLINE_REQUIRED)

    monkeypatch.setattr(rp, "decide", _fake_decide)
    rp._decide_for_build_class(BuildClass.FULL, config)

    assert captured["profile"] is None


# --- rewritten descriptor demands OFFLINE -----------------------------------


def test_rewritten_offline_type_descriptor_demands_offline_posture():
    # Oracle: the type resolve_cli_residency rewrites to must bind the exclusive
    # maintenance fence, not the shared live lease. Killing mutation: minting a
    # LIVE descriptor for the offline refresh type.
    from daecore.operations.contract import Posture

    descriptor = descriptor_for(REFRESH_OFFLINE_OPERATION_TYPE)
    assert descriptor is not None
    assert descriptor.minimum_posture is Posture.OFFLINE
    assert descriptor.lock_plan[0] == "maintenance-fence"


# --- decide_daemon_build_residency ------------------------------------------


def test_daemon_decision_is_full_when_serving_index_resolves(monkeypatch):
    monkeypatch.setattr(rp, "_serving_index_resolves", lambda _c: True)
    monkeypatch.setattr(rp, "probe_memory_snapshot", lambda *a, **k: _snapshot())
    seen = {}
    monkeypatch.setattr(rp, "decide", lambda bc, *a, **k: seen.setdefault("bc", bc) or _decision(ResidencyMode.SEQUENTIAL))
    rp.decide_daemon_build_residency(_cfg())
    assert seen["bc"] is BuildClass.FULL


def test_daemon_decision_is_cold_when_no_serving_index(monkeypatch):
    monkeypatch.setattr(rp, "_serving_index_resolves", lambda _c: False)
    monkeypatch.setattr(rp, "probe_memory_snapshot", lambda *a, **k: _snapshot())
    seen = {}
    monkeypatch.setattr(rp, "decide", lambda bc, *a, **k: seen.setdefault("bc", bc) or _decision(ResidencyMode.SEQUENTIAL))
    rp.decide_daemon_build_residency(_cfg())
    assert seen["bc"] is BuildClass.COLD


# --- durable daemon skip record ---------------------------------------------


@pytest.fixture
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def test_skip_record_roundtrips_payload_note_and_timestamp(_home):
    # Behavior: the skip record carries the full decision payload PLUS a neutral
    # note and a timestamp, durably. Killing mutation: writing only the mode, or
    # not persisting at all.
    decision = _decision(ResidencyMode.OFFLINE_REQUIRED)
    rp.record_daemon_residency_skip(object(), decision)
    data = rp.read_daemon_residency_skip(object())
    assert data is not None
    assert data["mode"] == "offline-required"
    assert data["rule"] == "test-rule"
    assert data["build_class"] == "full"
    assert "recorded_at" in data and data["recorded_at"]
    # The note must name the invocation that actually performs the deferred
    # rebuild and clears this marker; a scoped refresh does neither.
    assert "run `daecore refresh --all`" in data["note"]


def test_skip_record_read_is_none_when_absent(_home):
    # A home with no skip record reads as None (not an error).
    assert rp.read_daemon_residency_skip(object()) is None


def test_skip_record_read_is_none_on_corruption(_home):
    # Killing mutation: a tolerant reader that lets a corrupt record raise into
    # the daemon boot path. Half-written/hand-edited JSON must read as None.
    path = rp._residency_skip_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ not json", encoding="utf-8")
    assert rp.read_daemon_residency_skip(object()) is None


def test_skip_record_clear_removes_and_tolerates_absence(_home):
    # clear removes an existing record and is a no-op (no raise) when absent.
    rp.record_daemon_residency_skip(object(), _decision(ResidencyMode.OFFLINE_REQUIRED))
    assert rp.read_daemon_residency_skip(object()) is not None
    rp.clear_daemon_residency_skip(object())
    assert rp.read_daemon_residency_skip(object()) is None
    rp.clear_daemon_residency_skip(object())  # absent: must not raise


def test_skip_record_leaves_no_temp_file(_home):
    # Atomic replace must not leave a .tmp sibling behind.
    rp.record_daemon_residency_skip(object(), _decision(ResidencyMode.OFFLINE_REQUIRED))
    state_dir = rp._residency_skip_path().parent
    assert [p.name for p in state_dir.glob("*.tmp")] == []


def test_skip_record_uses_shared_atomic_writer_and_reports_failure(
    _home, monkeypatch,
):
    observed = {}

    def _write(dest, payload):
        observed["dest"] = dest
        observed["payload"] = payload
        return False

    monkeypatch.setattr("daecore._atomic_file.atomic_write_bytes", _write)

    saved = rp.record_daemon_residency_skip(
        object(), _decision(ResidencyMode.OFFLINE_REQUIRED),
    )

    assert saved is False
    assert observed["dest"] == rp._residency_skip_path()
    assert json.loads(observed["payload"])["mode"] == "offline-required"


def test_skip_record_lives_in_state_family(_home):
    # The record shares the <home>/state per-condition family (host-align marker
    # neighbour), not the home root. Killing mutation: writing to <home> root.
    assert rp._residency_skip_path() == (_home / "home" / "state" / "residency-skip.json")


# --- recovery adapter -------------------------------------------------------


def test_adapter_for_resolves_resource_escalated_refresh():
    # Oracle: the recovery framework can select this operation's adapter.
    # Killing mutation: forgetting the _ADAPTER_SPECS registration.
    from daecore.operations.recovery import OperationRecoveryRequest, _adapter_for

    request = OperationRecoveryRequest(
        operation_type=REFRESH_OFFLINE_OPERATION_TYPE,
        journal_kind=rp.RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
        journal_id="refresh-1",
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256="b" * 64,
    )
    assert _adapter_for(request) is rp.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER


def test_adapter_finishes_and_reobserves_a_published_generation(
    tmp_path,
    monkeypatch,
):
    from daecore.operations.recovery import (
        OperationRecoveryRequest,
        inspect_operation_recovery,
        verify_operation_recovery,
    )

    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "records.jsonl").write_text("", encoding="utf-8")
    (memory_dir / "events.jsonl").write_text("", encoding="utf-8")
    (memory_dir / "edges.jsonl").write_text("", encoding="utf-8")
    config = SimpleNamespace(memory_root=memory_dir, index_path=tmp_path / "index.db")
    identity = SimpleNamespace()
    monkeypatch.setattr(
        "daecore.daemon.maintenance.identity.capture_installation_identity",
        lambda _config: identity,
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.verification.installation_identity_sha256",
        lambda value: "c" * 64 if value is identity else "d" * 64,
    )
    monkeypatch.setattr(rp, "_verified_served_generation", lambda _config: 7)

    request = OperationRecoveryRequest(
        operation_type=REFRESH_OFFLINE_OPERATION_TYPE,
        journal_kind=rp.RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
        journal_id="refresh-1",
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256="b" * 64,
    )
    plan = inspect_operation_recovery(config, request)
    assert plan.disposition == "roll_forward"
    assert plan.resume_phase == "cutover"
    assert plan.expected_identity_sha256 is None
    assert plan.verification_mode == "post_commit_reobservation"
    assert inspect_operation_recovery(config, request).evidence_sha256 == plan.evidence_sha256

    context = SimpleNamespace(
        descriptor=SimpleNamespace(operation_type=REFRESH_OFFLINE_OPERATION_TYPE)
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer.complete_interrupted_publication",
        lambda _config, _registry: SimpleNamespace(complete=True),
    )
    monkeypatch.setattr("daecore.workspace.registry.load_registry", lambda: object())
    rp.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.apply(
        config,
        plan,
        operation_context=context,
        recovery_fence=object(),
    )
    verification = verify_operation_recovery(config, plan)
    assert verification.expected_identity_sha256 == "c" * 64
    rp.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.finalize(config, plan, operation_context=context)


def test_adapter_rolls_back_when_the_served_identity_never_changed(
    tmp_path,
) -> None:
    from daecore.daemon.maintenance.identity import capture_installation_identity
    from daecore.daemon.maintenance.verification import installation_identity_sha256
    from daecore.operations.recovery import OperationRecoveryRequest

    config = SimpleNamespace(memory_root=tmp_path / "memory")
    config.memory_root.mkdir()
    frozen = installation_identity_sha256(capture_installation_identity(config))
    request = OperationRecoveryRequest(
        operation_type=REFRESH_OFFLINE_OPERATION_TYPE,
        journal_kind=rp.RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
        journal_id="refresh-rollback",
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256=frozen,
    )

    plan = rp.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.inspect(config, request)

    assert plan.disposition == "roll_back"
    assert plan.expected_identity_sha256 == frozen
    assert plan.verification_mode == "preselected"


def test_offline_recovery_cannot_attest_a_publication_that_requires_rebuild(monkeypatch):
    from daecore.operations.recovery import OperationRecoveryError
    from daecore.retrieval.build.reconcile import PublicationOutcome

    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: object())
    monkeypatch.setattr('daecore.retrieval.indexer.complete_interrupted_publication',
                        lambda *_: PublicationOutcome(complete=False, requires_rebuild=True, reason='root unavailable'))
    descriptor = SimpleNamespace(operation_type=REFRESH_OFFLINE_OPERATION_TYPE)
    plan = SimpleNamespace(request=descriptor, disposition='roll_forward')
    with pytest.raises(OperationRecoveryError, match='unsettled source changes'):
        rp.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.apply(
            SimpleNamespace(), plan, operation_context=SimpleNamespace(descriptor=descriptor),
            recovery_fence=object(),
        )


def test_adapter_apply_refuses_a_foreign_operation_context(tmp_path, monkeypatch):
    # Killing mutation: an apply that trusts any context, letting another
    # operation's authority drive this recovery.
    from daecore.operations.recovery import (
        OperationRecoveryError,
        OperationRecoveryRequest,
    )

    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    for name in ("records.jsonl", "events.jsonl", "edges.jsonl"):
        (memory_dir / name).write_text("", encoding="utf-8")
    config = SimpleNamespace(memory_root=memory_dir, index_path=tmp_path / "index.db")
    monkeypatch.setattr(
        "daecore.daemon.maintenance.identity.capture_installation_identity",
        lambda _config: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "daecore.daemon.maintenance.verification.installation_identity_sha256",
        lambda _value: "c" * 64,
    )
    monkeypatch.setattr(rp, "_verified_served_generation", lambda _config: 7)
    request = OperationRecoveryRequest(
        operation_type=REFRESH_OFFLINE_OPERATION_TYPE,
        journal_kind=rp.RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
        journal_id="refresh-1",
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256="b" * 64,
    )
    plan = rp.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.inspect(config, request)
    foreign = SimpleNamespace(
        descriptor=SimpleNamespace(operation_type="daecore.cli.store.rekey.apply")
    )
    with pytest.raises(OperationRecoveryError, match="another operation"):
        rp.RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER.apply(
            config,
            plan,
            operation_context=foreign,
            recovery_fence=object(),
        )
