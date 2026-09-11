"""Boot-time execution-profile reassertion and the /health snapshot.

The daemon never re-derives its profile from whatever provider happens to
import: boot completes or abandons a crashed transition, then checks that
this process realizes the recorded mode, persisting a profile-wide suspect
marker on mismatch and clearing a stale one on match.
"""
from __future__ import annotations

import json

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.profile import ModelRole
from daecore.server import transport


@pytest.fixture()
def profile_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    execution_profile.invalidate_cache()
    yield tmp_path / "home"
    execution_profile.invalidate_cache()


def _record(profile_id: str) -> None:
    execution_profile.write_activation(
        requested_mode="auto",
        requested_source="auto",
        profile=execution_profile.get_profile(profile_id),
        runtime_target=None,
        onnx_runtime_version="1.24.4",
        selection_reason="test",
        verification_detail="test",
    )


def _providers(monkeypatch, values):
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: list(values))
    monkeypatch.setattr("onnxruntime.__version__", "1.24.4")
    monkeypatch.setattr("importlib.metadata.version", lambda _name: "1.24.4")


def test_unrealized_recorded_mode_is_marked_suspect(profile_home, monkeypatch):
    _record("dml.r2")
    _providers(monkeypatch, ["CPUExecutionProvider"])

    transport._reassert_execution_profile()

    record = execution_profile.load_state().record
    assert record.suspect is not None
    marker = record.suspect["profile"]
    assert "realizes CPUExecutionProvider" in marker["reason"]
    assert execution_profile.PROFILE_STATE_REPAIR in marker["reason"]


def test_realized_mode_clears_a_stale_boot_suspect(profile_home, monkeypatch):
    _record("cpu.r2")
    execution_profile.record_suspect("profile", "stale marker from a prior boot")
    _providers(monkeypatch, ["CPUExecutionProvider"])

    transport._reassert_execution_profile()

    assert execution_profile.load_state().record.suspect is None


def test_unknown_release_profile_is_reported_without_rewriting_update_metadata(profile_home, monkeypatch):
    _record("cpu.r2")
    path = execution_profile.state_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['active_profile'] = 'earlier-release'
    path.write_text(json.dumps(payload), encoding='utf-8')
    before = path.read_bytes()
    execution_profile.invalidate_cache()
    _providers(monkeypatch, ["CPUExecutionProvider"])

    transport._reassert_execution_profile()

    assert path.read_bytes() == before
    active = execution_profile.active_profile()
    assert active.provenance == 'corrupt' and active.profile.mode == 'cpu'
    assert 'not served by this release' in active.detail
    assert 'run `daecore update`' in active.detail


def test_role_scoped_suspect_survives_a_clean_boot(profile_home, monkeypatch):
    # Only the boot-scoped profile-wide marker clears on realization: a
    # steady-state role degradation (a retired reranker session) is not
    # disproven by the provider list existing.
    _record("cpu.r2")
    execution_profile.record_suspect(ModelRole.RERANKING, "device removed")
    _providers(monkeypatch, ["CPUExecutionProvider"])

    transport._reassert_execution_profile()

    record = execution_profile.load_state().record
    assert record.suspect is not None
    assert "reranking" in record.suspect


def test_cpu_profile_refuses_an_accelerated_runtime_overlay(
    profile_home, monkeypatch,
):
    # Runtime flavor is part of profile identity. Merely passing an explicit
    # CPU chain would hide a DirectML overlay installed in the wrong order.
    _record("cpu.r2")
    _providers(
        monkeypatch,
        ["DmlExecutionProvider", "AzureExecutionProvider",
         "CPUExecutionProvider"],
    )

    transport._reassert_execution_profile()

    marker = execution_profile.load_state().record.suspect['profile']
    assert 'realizes DmlExecutionProvider' in marker['reason']


def test_two_degraded_scopes_coexist_and_clear_independently(
    profile_home, monkeypatch,
):
    from daecore.inference.profile import circuit

    _record("dml.r2")
    execution_profile.record_suspect(ModelRole.RERANKING, "device removed")
    execution_profile.record_suspect(
        ModelRole.CORPUS_EMBEDDING, "allocator exhausted",
    )
    record = execution_profile.load_state().record
    assert set(record.suspect) == {"reranking", "corpus_embedding"}

    # One role's recovery clears only its own marker.
    for _ in range(circuit.LATCH_AFTER_CONSECUTIVE_FAILURES):
        circuit.note_failure(ModelRole.CORPUS_EMBEDDING, "boom")
    circuit.note_success(ModelRole.CORPUS_EMBEDDING)
    record = execution_profile.load_state().record
    assert set(record.suspect) == {"reranking"}


def test_uninspectable_runtime_is_itself_suspect(profile_home, monkeypatch):
    _record("dml.r2")

    def explode():
        raise RuntimeError("DLL load failed")

    monkeypatch.setattr("onnxruntime.get_available_providers", explode)

    transport._reassert_execution_profile()

    record = execution_profile.load_state().record
    assert record.suspect is not None
    assert "could not be inspected" in record.suspect["profile"]["reason"]


def test_unconfigured_installation_boots_without_writing_state(
    profile_home, monkeypatch,
):
    _providers(
        monkeypatch,
        ["DmlExecutionProvider", "CPUExecutionProvider"],
    )

    transport._reassert_execution_profile()

    assert not execution_profile.state_path().exists()


def test_health_snapshot_renders_and_never_raises(profile_home, monkeypatch):
    _record("dml.r2")

    snapshot = transport._execution_profile_health()

    assert snapshot["active_profile"] == "dml.r2"
    assert snapshot["roles"]["reranking"]["served"] is False

    monkeypatch.setattr(
        "daecore.inference.profile.status_snapshot",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert transport._execution_profile_health() is None
