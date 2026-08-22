"""Execution-profile findings that do not fit the base provider matrix."""
import datetime as dt
import os
from types import SimpleNamespace

from daecore.inference import profile as execution_profile
from daecore.inference.assurance_provider import AccelerationProvider
from tests.assurance.test_feature_providers import _health


def _accel_status(providers, *, gpu=True):
    return SimpleNamespace(
        providers=providers,
        gpu_hardware_detected=gpu,
        import_error=None,
        shadowed_provider_package=None,
        platform="test",
    )


def _seed_profile(tmp_path, monkeypatch, profile_id="dml.v1", **kwargs):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    execution_profile.invalidate_cache()
    execution_profile.write_activation(
        requested_mode=kwargs.pop("requested_mode", "auto"),
        requested_source=kwargs.pop("requested_source", "auto"),
        profile=execution_profile.get_profile(profile_id),
        runtime_target=None,
        onnx_runtime_version="1.24.4",
        selection_reason="test",
        verification_detail="test",
        **kwargs,
    )
    return execution_profile


def test_non_compute_stub_provider_never_produces_a_gpu_pass() -> None:
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status(
            ("AzureExecutionProvider", "CPUExecutionProvider"),
        ),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "warn"
    assert result.reason_code == "profile_state_invalid"
    assert result.counts["accelerated_providers"] == 0


def test_local_compute_provider_passes_acceleration(tmp_path, monkeypatch) -> None:
    _seed_profile(tmp_path, monkeypatch)
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status((
            "DmlExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider",
        )),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "pass"
    assert result.reason_code == "acceleration_verified"
    assert result.counts["accelerated_providers"] == 1


def test_pending_profile_rebuild_is_a_distinct_warning(tmp_path, monkeypatch) -> None:
    profile = _seed_profile(tmp_path, monkeypatch)
    profile.record_pending(
        profile=profile.get_profile("cpu.v1"),
        runtime_target="daecore-9",
        reason="embedding-contract-change",
        served_generation=None,
    )
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status((
            "DmlExecutionProvider", "CPUExecutionProvider",
        )),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "warn"
    assert result.reason_code == "profile_rebuild_pending"


def test_suspect_profile_is_a_distinct_warning(tmp_path, monkeypatch) -> None:
    from daecore.inference.profile import ModelRole

    profile = _seed_profile(tmp_path, monkeypatch)
    profile.record_suspect(ModelRole.RERANKING, "device removed")
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status((
            "DmlExecutionProvider", "CPUExecutionProvider",
        )),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "warn"
    assert result.reason_code == "profile_suspect_degraded"


def test_corrupt_profile_state_is_a_distinct_warning(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    state = execution_profile.state_path()
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text("{broken", encoding="utf-8")
    execution_profile.invalidate_cache()
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status((
            "DmlExecutionProvider", "CPUExecutionProvider",
        )),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "warn"
    assert result.reason_code == "profile_state_invalid"


def test_explicitly_declined_acceleration_is_not_applicable(
    tmp_path, monkeypatch,
) -> None:
    _seed_profile(
        tmp_path, monkeypatch, profile_id="cpu.v1",
        requested_mode="cpu", requested_source="explicit",
    )
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status(("CPUExecutionProvider",)),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "not_applicable"
    assert result.reason_code == "acceleration_declined"


def test_runtime_route_verifies_the_recorded_profile_on_the_active_runtime(
    tmp_path, monkeypatch,
) -> None:
    from daecore.inference.assurance_provider import verify_active_runtime_route

    _seed_profile(tmp_path, monkeypatch, profile_id="dml.v1")
    runtime_dir = tmp_path / "runtime" / "daecore-1.0+dml"
    python = runtime_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    monkeypatch.setattr("daecore.daemon.runtime.current_target", lambda: runtime_dir)
    captured = {}

    def _verify(plan, *, python_executable=None):
        captured["mode"] = plan.provider_mode
        captured["python"] = python_executable
        return True, ""

    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider", _verify,
    )

    assert verify_active_runtime_route(
        _accel_status(("DmlExecutionProvider", "CPUExecutionProvider")),
    )
    assert captured == {"mode": "dml", "python": str(python)}


def test_realized_profile_outweighs_a_missed_hardware_probe(
    tmp_path, monkeypatch,
) -> None:
    _seed_profile(tmp_path, monkeypatch)
    status = _accel_status(("DmlExecutionProvider", "CPUExecutionProvider"))
    status = type(status)(
        providers=status.providers,
        gpu_hardware_detected=False,
        gpu_hardware_detail=None,
        platform=status.platform,
        import_error=status.import_error,
        shadowed_provider_package=status.shadowed_provider_package,
    )
    provider = AccelerationProvider(status_supplier=lambda: status)
    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "pass"
    assert result.reason_code == "acceleration_verified"


def test_unfinished_profile_activation_is_a_distinct_warning(
    tmp_path, monkeypatch,
) -> None:
    _seed_profile(
        tmp_path,
        monkeypatch,
        profile_id="cpu.v1",
        acceleration_unfinished={
            "profile": "dml.v1",
            "reason": "download failed",
            "repair": "daecore update --accelerator auto",
            "recorded_at": dt.datetime.now(dt.UTC).isoformat(),
        },
    )
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status(("CPUExecutionProvider",)),
    )
    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "warn"
    assert result.reason_code == "profile_activation_unfinished"
