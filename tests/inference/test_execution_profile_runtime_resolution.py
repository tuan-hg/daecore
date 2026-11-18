"""Runtime resolution follows the recorded profile in both directions."""
import json
import sys
from types import SimpleNamespace
from unittest import mock

from daecore.inference import hardware, profile, providers
from daecore.inference.accelerator import AcceleratorStatus, choose_runtime_install


def test_runtime_identity_reads_mode_and_version_from_one_process():
    probe = SimpleNamespace(
        returncode=0,
        stdout=json.dumps({
            'providers': ['CUDAExecutionProvider', 'CPUExecutionProvider'],
            'version': '1.24.4',
            'platform': 'linux',
        }),
        stderr='',
    )
    with mock.patch.object(hardware.subprocess, 'run', return_value=probe):
        assert hardware.inspect_runtime_identity('python') == ('cuda', '1.24.4')


def test_explicit_cpu_profile_replaces_a_vulkan_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    profile.write_activation(
        requested_mode='cpu', requested_source='explicit',
        profile=profile.get_profile('cpu.r4'), runtime_target=None,
        onnx_runtime_version='1.24.4', selection_reason='test',
        verification_detail='test',
    )
    status = AcceleratorStatus(
        providers=('WebGpuExecutionProvider', 'CPUExecutionProvider'),
        gpu_hardware_detected=True,
        gpu_hardware_detail='AMD Radeon RX 7800 XT',
        platform='win32',
    )

    plan = choose_runtime_install(status)

    assert plan is not None
    assert plan.provider_mode == 'cpu'


def test_cuda_profile_selectors_load_no_cuda_libraries(monkeypatch):
    # A CUDA-led session runs in the GPU worker, which loads the NVIDIA
    # libraries itself; a process that only chooses providers, such as the
    # daemon, would pay about half a gigabyte of committed memory for nothing.
    calls = []
    monkeypatch.setitem(
        sys.modules, "onnxruntime",
        SimpleNamespace(preload_dlls=lambda directory=None: calls.append(directory)),
    )
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)
    cuda = profile.get_profile("cuda-hybrid.r3")
    monkeypatch.setattr(providers, "placement", cuda.placement)

    for resolver in (providers.rerank_providers, providers.bulk_classifier_providers,
                     providers.embedder_providers, providers.query_path_providers):
        assert resolver() == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert calls == []


def test_selectors_serve_the_cpu_floor_without_a_profile_record():
    assert providers.embedder_providers() == ["CPUExecutionProvider"]
    assert providers.query_path_providers() == ["CPUExecutionProvider"]
    assert providers.bulk_classifier_providers() == ["CPUExecutionProvider"]
    assert providers.rerank_providers() == ["CPUExecutionProvider"]
