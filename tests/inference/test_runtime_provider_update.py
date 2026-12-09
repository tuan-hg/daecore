"""Provider preservation is one fail-closed candidate gate."""
from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

from daecore.inference import accelerator, hardware, probe
from tests._helpers.simulated_host import simulate_host


def test_runtime_mode_uses_realized_provider_and_prefers_cuda():
    probe = SimpleNamespace(
        returncode=0,
        stdout=json.dumps(
            {
                "providers": [
                    "WebGpuExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                "version": hardware.ONNX_RUNTIME_VERSION,
                "platform": "win32",
            }
        ),
        stderr="",
    )

    with mock.patch.object(hardware.subprocess, "run", return_value=probe):
        assert hardware.detect_runtime_mode("C:/runtime/python.exe") == "cuda"


def test_fixed_provider_plans_own_install_and_verification_contracts():
    cpu = accelerator.runtime_install_plan("cpu")
    cuda = accelerator.runtime_install_plan("cuda")
    vulkan = accelerator.runtime_install_plan("vulkan")

    assert cpu.provider == "CPUExecutionProvider"
    version, plugin = hardware.ONNX_RUNTIME_VERSION, hardware.WEBGPU_PLUGIN_VERSION
    assert cpu.install_requirements == (f"onnxruntime=={version}",)
    assert cpu.runtime_version == version
    assert cuda.provider == "CUDAExecutionProvider"
    assert cuda.install_requirements == (
        f"onnxruntime=={version}",
        f"onnxruntime-gpu[cuda,cudnn]=={version}",
    )
    assert cuda.runtime_version == version
    assert vulkan.provider == "WebGpuExecutionProvider"
    assert vulkan.install_requirements == (
        f"onnxruntime=={version}",
        f"onnxruntime-ep-webgpu=={plugin}",
    )
    assert vulkan.runtime_version == version


def test_cpu_recovery_hint_names_only_the_managed_switch():
    hint = accelerator.format_runtime_install_hint(
        accelerator.runtime_install_plan("cpu"),
    )

    assert hint == "run `daecore setup --accelerator cpu`"


def test_candidate_gate_installs_then_proves_the_exact_provider():
    plan = accelerator.runtime_install_plan("vulkan")
    installed: list[str] = []

    with mock.patch.object(
        accelerator,
        "verify_runtime_provider",
        side_effect=[(False, "CPU only"), (True, "")],
    ) as verify:
        accelerator.ensure_runtime_provider(
            plan,
            python_executable="C:/candidate/python.exe",
            install=lambda requirement: installed.append(requirement),
        )

    assert installed == [
        f"onnxruntime=={hardware.ONNX_RUNTIME_VERSION}",
        f"onnxruntime-ep-webgpu=={hardware.WEBGPU_PLUGIN_VERSION}",
    ]
    assert verify.call_count == 2


def test_candidate_gate_refuses_an_unverified_provider_and_names_recovery():
    plan = accelerator.runtime_install_plan("vulkan")

    with mock.patch.object(
        accelerator,
        "verify_runtime_provider",
        return_value=(False, "provider fell back to CPU"),
    ):
        with pytest.raises(RuntimeError, match=r"daecore setup --accelerator vulkan"):
            accelerator.ensure_runtime_provider(
                plan,
                python_executable="C:/candidate/python.exe",
                install=lambda _requirement: None,
            )


def test_provider_verifier_checks_version_and_disables_cpu_fallback():
    plan = accelerator.runtime_install_plan("vulkan")
    completed = SimpleNamespace(returncode=0, stdout="", stderr="")

    with mock.patch.object(
        probe,
        "run_python_probe",
        return_value=completed,
    ) as run:
        assert accelerator.verify_runtime_provider(
            plan,
            python_executable="C:/candidate/python.exe",
        ) == (True, "")

    script = run.call_args.args[0]
    assert "onnxruntime-ep-webgpu" in script
    assert hardware.ONNX_RUNTIME_VERSION in script
    assert "session.disable_cpu_ep_fallback" in script
    assert "arguments([target_provider], options=options)" in script
    assert "assert selected == target_provider" in script


HELPERS = ('available_provider_names', 'session_arguments')


@pytest.mark.parametrize('mode,exports,offered,refusal', [
    ('cuda', (), (), 'Incomplete provider helpers'),
    ('cpu', HELPERS[:1], (), 'Incomplete provider helpers'),
    ('vulkan', HELPERS, ('DmlExecutionProvider',), 'DirectML runtimes are not supported'),
    ('cpu', HELPERS, (), None),
    ('cuda', HELPERS, (), None),
    ('vulkan', HELPERS, (), None),
], ids=['no-helpers', 'partial-helpers', 'directml', 'complete-cpu', 'complete-cuda', 'complete-vulkan'])
def test_verifier_runs_only_through_the_runtimes_provider_helpers(monkeypatch, mode, exports, offered, refusal):
    simulate_host(monkeypatch, 'linux')
    import importlib.metadata

    import numpy as np

    import daecore.inference as inference

    plan = accelerator.runtime_install_plan(mode)
    with mock.patch.object(probe, 'run_python_probe', return_value=SimpleNamespace(returncode=0)) as run:
        assert accelerator.verify_runtime_provider(plan)[0]
    script = run.call_args.args[0]
    config = []
    options = SimpleNamespace(add_session_config_entry=lambda *entry: config.append(entry))
    session = SimpleNamespace(get_providers=lambda: [plan.provider],
                              get_inputs=lambda: [SimpleNamespace(name='input')],
                              run=lambda *_: [np.ones((3, 4, 5))])
    native_calls = []

    def construct(*args, **kwargs):
        import os

        from daecore.inference.execution import MODEL_SCHEDULER

        active = MODEL_SCHEDULER.snapshot()['active']
        assert active is not None and active['executor'][0] == os.getpid()
        native_calls.append(kwargs)
        return session

    runtime = ModuleType('onnxruntime')
    runtime.__version__ = hardware.ONNX_RUNTIME_VERSION
    runtime.SessionOptions = lambda: options
    runtime.InferenceSession = construct
    preloaded = []
    runtime.preload_dlls = lambda **kwargs: preloaded.append(kwargs)
    monkeypatch.setitem(sys.modules, 'onnxruntime', runtime)
    monkeypatch.setitem(sys.modules, 'onnxruntime.datasets', SimpleNamespace(get_example=lambda _: 'sigmoid.onnx'))
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: hardware.WEBGPU_PLUGIN_VERSION
                        if name == 'onnxruntime-ep-webgpu' else hardware.ONNX_RUNTIME_VERSION)
    helpers = {
        'available_provider_names': lambda: (plan.provider, *offered, 'CPUExecutionProvider'),
        'session_arguments': lambda providers, *, options=None: {'sess_options': options, 'route': providers},
    }
    for name, export in zip(('accelerator', 'providers'), HELPERS, strict=True):
        module = ModuleType(f'daecore.inference.{name}')
        if export in exports:
            setattr(module, export, helpers[export])
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(inference, name, module)
    if refusal:
        with pytest.raises(AssertionError, match=refusal):
            exec(script, {})
        assert not native_calls
    else:
        exec(script, {})
        assert native_calls == [{'sess_options': options, 'route': [plan.provider]}]
        # CUDA loads the NVIDIA wheels' libraries first; an accelerated session may not fall back to CPU.
        assert preloaded == ([{'directory': ''}] if mode == 'cuda' else [])
        assert config == ([] if mode == 'cpu' else [('session.disable_cpu_ep_fallback', '1')])


@pytest.mark.parametrize('healthy', [False, True])
def test_current_runtime_is_verified_but_never_repaired_in_place(monkeypatch, healthy):
    monkeypatch.setattr(accelerator, 'verify_runtime_provider', lambda *a, **kw: (healthy, 'missing'))
    install = mock.Mock(side_effect=AssertionError('the active runtime was modified'))
    if healthy:
        accelerator.ensure_runtime_provider(
            accelerator.runtime_install_plan('cuda'), python_executable='active-python',
            install=install, allow_install=False,
        )
    else:
        with pytest.raises(RuntimeError, match='separate runtime'):
            accelerator.ensure_runtime_provider(
                accelerator.runtime_install_plan('cuda'), python_executable='active-python',
                install=install, allow_install=False,
            )
    install.assert_not_called()
