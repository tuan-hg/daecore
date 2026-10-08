"""Unit tests for the automatic offline-escalation seam.

Every test fakes the memory probe and/or the pure residency decision at the
consuming seam (`build.residency.capture_build_memory` / `resource_posture.decide`), so no
test touches real hardware.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.inference.residency import (
    BuildClass,
    ResidencyDecision,
    ResidencyMode,
)
from daecore.operations.registry import (
    REFRESH_OFFLINE_OPERATION_TYPE,
    REFRESH_OPERATION_TYPE,
    descriptor_for,
)
from daecore.retrieval import resource_posture as rp
from daecore.retrieval.build import residency as build_residency
from tests._helpers.memory_capacity import build_memory


def _snapshot():
    return build_memory(device=512 << 20)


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


        override=None,
    )


def _refresh_args(**flags):
    base = {"cold": False, "rebuild_global": False}
    base.update(flags)
    return SimpleNamespace(**base)


def _cfg():
    # An absent index parent has no legacy profile to retire.
    return SimpleNamespace(index_path="does-not-exist-xyz/index.db")


def test_preflight_retires_only_legacy_profile_even_when_invalid(tmp_path, monkeypatch):
    profile = tmp_path / 'residency-profile.json'
    profile.write_bytes(b'invalid legacy record')
    neighbour = tmp_path / 'retained.json'
    neighbour.write_bytes(b'retained')
    monkeypatch.setattr(build_residency, 'capture_build_memory', lambda *_a, **_k: build_memory())
    cfg = SimpleNamespace(index_path=tmp_path / 'index.db')
    for _ in range(2):
        operation, decision = rp.resolve_cli_residency(
            REFRESH_OPERATION_TYPE, _refresh_args(rebuild_global=True, cold=True), cfg,
        )
        assert operation == REFRESH_OPERATION_TYPE and decision.mode is ResidencyMode.CORESIDENT
        assert not profile.exists()
        assert neighbour.read_bytes() == b'retained'


def test_locked_legacy_profile_is_logged_and_retried_without_deciding_fit(tmp_path, monkeypatch, caplog):
    from pathlib import Path
    profile = tmp_path / 'residency-profile.json'
    profile.write_bytes(b'obsolete')
    cfg = SimpleNamespace(index_path=tmp_path / 'index.db')
    monkeypatch.setattr(build_residency, 'capture_build_memory', lambda *_a, **_k: build_memory())
    unlink = Path.unlink
    def locked(path, **kwargs):
        if path == profile:
            raise PermissionError('synthetic file lock')
        return unlink(path, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', locked)
        operation, decision = rp.resolve_cli_residency(
            REFRESH_OPERATION_TYPE, _refresh_args(rebuild_global=True, cold=True), cfg,
        )
    assert profile.exists() and 'cleanup failed' in caplog.text
    assert operation == REFRESH_OPERATION_TYPE and decision.mode is ResidencyMode.CORESIDENT
    rp.resolve_cli_residency(REFRESH_OPERATION_TYPE, _refresh_args(rebuild_global=True, cold=True), cfg)
    assert not profile.exists()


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
        "daecore.config.hard_refresh_required",
        lambda _config: True,
    )

    assert rp.classify_refresh_build(_refresh_args(), object()) is BuildClass.COLD


def test_classify_global_is_full_when_serving_index_resolves(monkeypatch):
    # Behavior: --all with an existing serving index is a FULL rebuild.
    # Killing mutation: classify hard-coding COLD (which would over-reserve).
    monkeypatch.setattr("daecore.storage.index.generations.index_exists", lambda _path: True)
    assert rp.classify_refresh_build(_refresh_args(rebuild_global=True), _cfg()) is BuildClass.FULL


def test_classify_global_is_cold_when_no_serving_index(monkeypatch):
    # Behavior: --all with nothing servable yet is a COLD build. Killing
    # mutation: classify hard-coding FULL regardless of serving state.
    monkeypatch.setattr("daecore.storage.index.generations.index_exists", lambda _path: False)
    assert rp.classify_refresh_build(_refresh_args(rebuild_global=True), _cfg()) is BuildClass.COLD


def test_classify_explicit_cold_is_cold_with_a_serving_index(monkeypatch):
    monkeypatch.setattr("daecore.storage.index.generations.index_exists", lambda _path: True)

    assert rp.classify_refresh_build(
        _refresh_args(rebuild_global=True, cold=True),
        _cfg(),
    ) is BuildClass.COLD


def test_serving_index_resolves_reads_false_on_broken_pointer(monkeypatch):
    # Behavior: a broken/absent activation pointer raises from the resolver and
    # must read as 'nothing servable' (COLD), never crash classification.
    # Killing mutation: dropping the guard so the raise propagates.
    import daecore.storage.index.generations as gens
    from daecore.storage.index import pointer

    def _boom(_base):
        raise pointer.GenerationActivationError("dangling pointer")

    monkeypatch.setattr(gens, "index_exists", _boom)
    assert rp.classify_refresh_build(
        _refresh_args(rebuild_global=True), SimpleNamespace(index_path="x"),
    ) is BuildClass.COLD


# --- resolve_cli_residency --------------------------------------------------


def test_resolve_passes_through_non_refresh_without_probing(monkeypatch):
    # Behavior: a non-refresh operation type is never classified/probed.
    # Defect guarded: probing hardware (or escalating) for unrelated commands.
    # Killing mutation: dropping the early return so decide runs.
    monkeypatch.setattr(rp, "decide", lambda *a, **k: pytest.fail("decide must not run"))
    monkeypatch.setattr(
        build_residency, "capture_build_memory", lambda *a, **k: pytest.fail("probe must not run")
    )
    out_type, decision = rp.resolve_cli_residency(
        "daecore.cli.status", _refresh_args(rebuild_global=True), _cfg()
    )
    assert out_type == "daecore.cli.status"
    assert decision is None


def test_resolve_passes_through_scoped_refresh_untouched(monkeypatch):
    # Boundary family: the SCOPED refresh neighbour of a build-shaped refresh.
    # It classifies None, so resolve returns the live type + None WITHOUT
    # probing/deciding. Killing mutation: escalating scoped refresh.
    monkeypatch.setattr(rp, "decide", lambda *a, **k: pytest.fail("decide must not run"))
    monkeypatch.setattr(
        build_residency, "capture_build_memory", lambda *a, **k: pytest.fail("probe must not run")
    )
    out_type, decision = rp.resolve_cli_residency(REFRESH_OPERATION_TYPE, _refresh_args(), object())
    assert out_type == REFRESH_OPERATION_TYPE
    assert decision is None


def test_resolve_rewrites_to_offline_on_offline_required(monkeypatch):
    # Behavior: a build-shaped refresh whose decision is offline-required is
    # admitted under the minted offline type, carrying the SAME decision.
    # Killing mutation: returning the live type on offline-required (which would
    # take the shared live lease and dead-lock the fence).
    monkeypatch.setattr("daecore.storage.index.generations.index_exists", lambda _path: True)
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *a, **k: _snapshot())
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
    monkeypatch.setattr("daecore.storage.index.generations.index_exists", lambda _path: True)
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *a, **k: _snapshot())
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
    monkeypatch.setattr("daecore.storage.index.generations.index_exists", lambda _path: True)
    monkeypatch.setenv("DAECORE_RESIDENCY", "offline")
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *a, **k: _snapshot())
    captured = {}

    def _fake_decide(build_class, snapshot, **kw):
        captured.update(kw)
        captured["build_class"] = build_class
        return _decision(ResidencyMode.OFFLINE_REQUIRED)

    monkeypatch.setattr(rp, "decide", _fake_decide)
    rp.resolve_cli_residency(
        REFRESH_OPERATION_TYPE, _refresh_args(rebuild_global=True), _cfg(),
    )[1]
    assert captured["override"] == "offline"
    assert captured["build_class"] is BuildClass.FULL


def test_pre_admission_and_kernel_receive_the_same_dynamic_cpu_capacity(monkeypatch):
    monkeypatch.setattr("daecore.storage.index.generations.index_exists", lambda _path: True)
    memory = build_memory(cpu=True)
    monkeypatch.setattr(build_residency, 'capture_build_memory', lambda *_a, **_k: memory)
    result = rp.resolve_cli_residency(
        REFRESH_OPERATION_TYPE, _refresh_args(rebuild_global=True), _cfg(),
    )[1]
    assert result.embedder_target == 'cpu'
    assert result.mode is ResidencyMode.SEQUENTIAL
    assert result == build_residency.residency_gate(_cfg(), BuildClass.FULL)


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
    monkeypatch.setattr("daecore.storage.index.generations.index_exists", lambda _path: True)
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *a, **k: _snapshot())
    seen = {}
    monkeypatch.setattr(rp, "decide", lambda bc, *a, **k: seen.setdefault("bc", bc) or _decision(ResidencyMode.SEQUENTIAL))
    rp.decide_daemon_build_residency(_cfg())
    assert seen["bc"] is BuildClass.FULL


def test_daemon_decision_is_cold_when_no_serving_index(monkeypatch):
    monkeypatch.setattr("daecore.storage.index.generations.index_exists", lambda _path: False)
    monkeypatch.setattr(build_residency, "capture_build_memory", lambda *a, **k: _snapshot())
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
    path = _home / "home" / "state" / "residency-skip.json"
    assert path.is_file()
    assert not list(path.parent.glob("*.tmp"))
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
    path = (_home / "home" / "state" / rp.RESIDENCY_SKIP_FILENAME)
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
    assert observed["dest"] == (_home / "home" / "state" / rp.RESIDENCY_SKIP_FILENAME)
    assert json.loads(observed["payload"])["mode"] == "offline-required"
