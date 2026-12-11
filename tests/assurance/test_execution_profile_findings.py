"""Execution-profile findings that do not fit the base provider matrix."""
import datetime as dt
import os
from types import SimpleNamespace

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.assurance_provider import AccelerationProvider
from tests._helpers.gpu_timing import gpu_timing
from tests.assurance.test_feature_providers import _health


def _accel_status(providers, *, gpu=True, detail=None, driver=None):
    return SimpleNamespace(
        providers=providers,
        gpu_hardware_detected=gpu,
        import_error=None,
        shadowed_provider_package=None,
        platform="test",
        gpu_hardware_detail=detail,
        gpu_driver=driver,
    )


def _timed(outcome="gpu", kept="gpu", *, gpu="vulkan.r1", adapter=None, driver=None):
    """Setup's timing of ``gpu`` against the CPU, as `daecore setup` stores it."""
    execution_profile.write_speed_check(gpu_timing(outcome, kept, gpu=gpu, adapter=adapter, driver=driver))


def _seed_profile(tmp_path, monkeypatch, profile_id="vulkan.r1", **kwargs):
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
    _timed()
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status((
            "WebGpuExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider",
        )),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "pass"
    assert result.reason_code == "acceleration_verified"
    assert result.counts["accelerated_providers"] == 1


@pytest.mark.parametrize("profile_id, lead", [
    ("vulkan.r1", "WebGpuExecutionProvider"),
    ("cuda-hybrid.r3", "CUDAExecutionProvider"),
])
def test_a_directml_runtime_fails_beside_the_required_provider(
    tmp_path, monkeypatch, profile_id, lead,
) -> None:
    _seed_profile(tmp_path, monkeypatch, profile_id)
    _timed(gpu=profile_id)

    def observe(providers):
        provider = AccelerationProvider(status_supplier=lambda: _accel_status(providers))
        result = provider.observe(_health(provider.provider_id))
        return result.verdict.value, result.reason_code

    assert observe((lead, "CPUExecutionProvider")) == ("pass", "acceleration_verified")
    assert observe((lead, "DmlExecutionProvider", "CPUExecutionProvider")) == (
        "fail", "runtime_provider_unsupported",
    )


def test_a_pending_profile_transition_is_a_distinct_warning(tmp_path, monkeypatch) -> None:
    profile = _seed_profile(tmp_path, monkeypatch)
    profile.record_pending(
        profile=profile.get_profile("cpu.r4"),
        runtime_target="daecore-9",
        reason="runtime-transition",
        served_generation=None,
    )
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status((
            "WebGpuExecutionProvider", "CPUExecutionProvider",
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
            "WebGpuExecutionProvider", "CPUExecutionProvider",
        )),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "warn"
    assert result.reason_code == "profile_suspect_degraded"


def test_classifier_health_derives_from_ledger_without_mutating_profile(tmp_path, monkeypatch, configuration_authority):
    from daecore.classifier.installation import publish_installation

    profile = _seed_profile(tmp_path, monkeypatch, profile_id='cuda-hybrid.r3')
    # Classifier faults count only against an installed classifier.
    publish_installation(True)
    role = profile.ModelRole.BULK_CLASSIFICATION
    profile.record_suspect(profile.ModelRole.RERANKING, 'independent reranker fault')
    original = profile.state_path().read_bytes()
    circuits = profile.default_circuits()
    circuits.note_incident(role, 'CUDAExecutionProvider', 'classifier fault')
    assert profile.state_path().read_bytes() == original
    snapshot = profile.status_snapshot(include_live=False)
    assert set(snapshot['suspect']) == {'reranking', 'bulk_classification'}
    provider = AccelerationProvider(status_supplier=lambda: _accel_status(('CUDAExecutionProvider', 'CPUExecutionProvider')))
    result = provider.observe(_health(provider.provider_id))
    assert result.reason_code == 'profile_suspect_degraded'
    assert result.counts['profile_suspect'] == 2
    circuits.note_recovery(role, 'CUDAExecutionProvider', admission=circuits.decide(role, 'CUDAExecutionProvider'))
    assert profile.state_path().read_bytes() == original
    assert set(profile.status_snapshot(include_live=False)['suspect']) == {'reranking'}


def test_inactive_classifier_provider_does_not_degrade_a_cpu_profile(tmp_path, monkeypatch):
    profile = _seed_profile(tmp_path, monkeypatch, profile_id='cpu.r4')
    profile.default_circuits().note_incident(profile.ModelRole.BULK_CLASSIFICATION, 'CUDAExecutionProvider', 'prior CUDA fault')
    assert profile.status_snapshot(include_live=False)['suspect'] is None


def test_corrupt_profile_state_is_a_distinct_warning(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    state = execution_profile.state_path()
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text("{broken", encoding="utf-8")
    execution_profile.invalidate_cache()
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status((
            "WebGpuExecutionProvider", "CPUExecutionProvider",
        )),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "warn"
    assert result.reason_code == "profile_state_invalid"


def test_explicitly_declined_acceleration_is_not_applicable(
    tmp_path, monkeypatch,
) -> None:
    _seed_profile(
        tmp_path, monkeypatch, profile_id="cpu.r4",
        requested_mode="cpu", requested_source="explicit",
    )
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status(("CPUExecutionProvider",)),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "not_applicable"
    assert result.reason_code == "acceleration_declined"


IRIS, DRIVER = "Intel(R) Iris(R) Xe Graphics", "32.0.101.7095"


@pytest.mark.parametrize("serving, timing, seen_driver, expected", [
    # The field report's laptop: setup timed the GPU, found it slower, and kept the CPU.
    ("cpu.r4", ("cpu", "cpu"), DRIVER, ("not_applicable", "acceleration_measured_cpu")),
    # Its old driver refused the models: a driver update is the fix.
    ("cpu.r4", ("refused", "cpu"), DRIVER, ("warn", "acceleration_device_refused")),
    # A new driver since the timing can change the answer.
    ("cpu.r4", ("cpu", "cpu"), "33.0.101.1000", ("warn", "acceleration_recheck_due")),
    # A driver Doctor cannot read now is unknown, not a change.
    ("cpu.r4", ("cpu", "cpu"), None, ("not_applicable", "acceleration_measured_cpu")),
    # A CPU never timed beside a GPU stays the old finding, whose fix runs setup.
    ("cpu.r4", None, DRIVER, ("warn", "acceleration_not_active")),
    ("vulkan.r1", ("gpu", "gpu"), DRIVER, ("pass", "acceleration_verified")),
    # A GPU route chosen before setup timed GPUs against the CPU.
    ("vulkan.r1", None, DRIVER, ("warn", "acceleration_recheck_due")),
    ("vulkan.r1", ("unstable", "gpu"), DRIVER, ("warn", "acceleration_recheck_due")),
])
def test_doctor_reports_what_setups_gpu_timing_decided_under_auto(
    tmp_path, monkeypatch, serving, timing, seen_driver, expected,
) -> None:
    _seed_profile(tmp_path, monkeypatch, profile_id=serving)
    if timing is not None:
        _timed(*timing, adapter=IRIS, driver=DRIVER)
    lead = "CPUExecutionProvider" if serving == "cpu.r4" else "WebGpuExecutionProvider"
    provider = AccelerationProvider(status_supplier=lambda: _accel_status(
        (lead, "CPUExecutionProvider"), detail=IRIS, driver=seen_driver))

    result = provider.observe(_health(provider.provider_id))

    assert (result.verdict.value, result.reason_code) == expected


def test_a_cpu_the_user_chose_ignores_any_gpu_timing(tmp_path, monkeypatch) -> None:
    _seed_profile(tmp_path, monkeypatch, profile_id="cpu.r4", requested_mode="cpu", requested_source="explicit")
    _timed("refused", "cpu", adapter=IRIS, driver=DRIVER)
    provider = AccelerationProvider(status_supplier=lambda: _accel_status(
        ("CPUExecutionProvider",), detail=IRIS, driver="33.0.101.1000"))

    assert provider.observe(_health(provider.provider_id)).reason_code == "acceleration_declined"


@pytest.mark.parametrize('selection', ['current', 'receipt', 'scan', 'refuse'])
@pytest.mark.parametrize('availability', ['ready', 'busy', 'fault'])
def test_runtime_route_verifies_the_recorded_profile_on_the_active_runtime(
    tmp_path, monkeypatch, selection, availability,
) -> None:
    import json

    from daecore.assurance.providers import ObservationUnavailable
    from daecore.inference.assurance_provider import verify_active_runtime_route
    from daecore.inference.failures import AcceleratorError
    from tests._helpers.runtime_targets import make_runtime_target

    _seed_profile(tmp_path, monkeypatch, profile_id="vulkan.r1")
    runtime_dir = make_runtime_target(tmp_path, "daecore-1.0+vulkan")
    python = runtime_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    (tmp_path / 'runtime/current').write_text(
        str(runtime_dir if selection == 'current' else tmp_path / 'runtime/daecore-missing'), encoding='utf-8',
    )
    if selection == 'receipt':
        (tmp_path / 'update-state.json').write_text(json.dumps({'runtime_target': str(runtime_dir)}), encoding='utf-8')
    if selection == 'refuse':
        python.unlink()
    captured = {}

    def _verify(plan, *, python_executable=None):
        captured["mode"] = plan.provider_mode
        captured["python"] = python_executable
        if availability != 'ready':
            raise AcceleratorError('gpu_memory_insufficient' if availability == 'busy' else 'gpu_provider_failed')
        return True, ""

    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider", _verify,
    )

    status = _accel_status(("WebGpuExecutionProvider", "CPUExecutionProvider"))
    if availability == 'busy' and selection != 'refuse':
        with pytest.raises(ObservationUnavailable) as caught:
            verify_active_runtime_route(status)
        assert caught.value.reason_code == 'model_probe_unavailable'
    else:
        assert verify_active_runtime_route(status) is (selection != 'refuse' and availability == 'ready')
    assert captured == ({} if selection == 'refuse' else {"mode": "vulkan", "python": str(python)})


def test_realized_profile_outweighs_a_missed_hardware_probe(
    tmp_path, monkeypatch,
) -> None:
    _seed_profile(tmp_path, monkeypatch)
    _timed()
    status = _accel_status(("WebGpuExecutionProvider", "CPUExecutionProvider"), gpu=False)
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
        profile_id="cpu.r4",
        acceleration_unfinished={
            "profile": "vulkan.r1",
            "reason": "download failed",
            "repair": "daecore setup --accelerator auto",
            "recorded_at": dt.datetime.now(dt.UTC).isoformat(),
        },
    )
    provider = AccelerationProvider(
        status_supplier=lambda: _accel_status(("CPUExecutionProvider",)),
    )
    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "warn"
    assert result.reason_code == "profile_activation_unfinished"
