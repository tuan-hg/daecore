"""Runtime resolution follows the recorded profile in both directions."""
import json
import sys
from types import SimpleNamespace
from unittest import mock

from daecore.inference import hardware, profile, providers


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


def test_cuda_profile_selectors_load_no_cuda_libraries(monkeypatch):
    # A CUDA-led session runs in the GPU worker, which loads the NVIDIA
    # libraries itself; a process that only chooses providers, such as the
    # daemon, would pay about half a gigabyte of committed memory for nothing.
    calls = []
    monkeypatch.setitem(
        sys.modules, "onnxruntime",
        SimpleNamespace(preload_dlls=lambda directory=None: calls.append(directory), disable_telemetry_events=lambda: None),
    )
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)
    cuda = profile.get_profile("cuda-hybrid.r3")
    monkeypatch.setattr(providers, "placement", cuda.placement)

    for resolver in (providers.rerank_providers, providers.embedder_providers, providers.query_path_providers):
        assert resolver() == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert calls == []


def test_selectors_serve_the_cpu_floor_without_a_profile_record():
    assert providers.embedder_providers() == ["CPUExecutionProvider"]
    assert providers.query_path_providers() == ["CPUExecutionProvider"]
    assert providers.rerank_providers() == ["CPUExecutionProvider"]
