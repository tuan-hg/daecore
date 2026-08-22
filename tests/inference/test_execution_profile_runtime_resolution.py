"""Runtime resolution follows the recorded profile in both directions."""
import json
import sys
from types import SimpleNamespace
from unittest import mock

from daecore.inference import accelerator, profile, providers
from daecore.inference.accelerator import AcceleratorStatus, choose_runtime_install


def test_runtime_identity_reads_mode_and_version_from_one_process():
    probe = SimpleNamespace(
        returncode=0,
        stdout=json.dumps({
            'providers': ['CUDAExecutionProvider', 'CPUExecutionProvider'],
            'version': '1.24.4',
        }),
        stderr='',
    )
    with mock.patch.object(accelerator.subprocess, 'run', return_value=probe):
        assert accelerator.inspect_runtime_identity('python') == ('cuda', '1.24.4')


def test_explicit_cpu_profile_replaces_a_directml_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    profile.write_activation(
        requested_mode='cpu', requested_source='explicit',
        profile=profile.get_profile('cpu.v1'), runtime_target=None,
        onnx_runtime_version='1.24.4', selection_reason='test',
        verification_detail='test',
    )
    status = AcceleratorStatus(
        providers=('DmlExecutionProvider', 'CPUExecutionProvider'),
        gpu_hardware_detected=True,
        gpu_hardware_detail='AMD Radeon RX 7800 XT',
        platform='win32',
    )

    plan = choose_runtime_install(status)

    assert plan is not None
    assert plan.provider_mode == 'cpu'


def test_cuda_profile_placements_route_through_the_preload(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules, "onnxruntime",
        SimpleNamespace(preload_dlls=lambda directory=None: calls.append(directory)),
    )
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)
    cuda = profile.get_profile("cuda-hybrid.v1")
    monkeypatch.setattr(providers, "placement", cuda.placement)

    assert providers.rerank_providers()[0] == "CUDAExecutionProvider"
    assert providers.bulk_classifier_providers() == ["CPUExecutionProvider"]
    assert providers.write_classifier_providers() == ["CPUExecutionProvider"]
    assert providers._embedder_providers() == ["CPUExecutionProvider"]
    assert cuda.placement(profile.ModelRole.QUERY_EMBEDDING).provider_chain == (
        "CPUExecutionProvider",
    )
    assert len(calls) == 1


def test_selectors_serve_the_cpu_floor_without_a_profile_record():
    assert providers._embedder_providers() == ["CPUExecutionProvider"]
    assert providers.query_path_providers() == ["CPUExecutionProvider"]
    assert providers.bulk_classifier_providers() == ["CPUExecutionProvider"]
    assert providers.rerank_providers() == []
