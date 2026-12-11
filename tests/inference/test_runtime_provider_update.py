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


# How ONNX Runtime refused an Intel GPU on an old driver, below a run of its ordinary log lines.
_DAWN_REFUSAL = ('[W:onnxruntime:Default, webgpu_context.cc:1 Init] Warning: Disable Intel Vulkan adapter on Windows '
                 'driver version 101.1340. See https://crbug.com/1338622.')
_NO_ADAPTER = ('onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : '
               'Failed to get a WebGPU adapter: No supported adapters')


def test_a_failed_provider_check_reports_the_cause_its_output_ends_with():
    log = '\n'.join(f'[I:onnxruntime:Default, env.cc:{n}] Creating and using per session threadpools' for n in range(20))
    stderr = (f'{log}\n{_DAWN_REFUSAL}\nTraceback (most recent call last):\n'
              f'  File "<string>", line 40, in <module>\n{_NO_ADAPTER}\n')
    failed = SimpleNamespace(returncode=1, stdout='', stderr=stderr)
    with mock.patch.object(probe, 'run_python_probe', return_value=failed):
        verified, detail = accelerator.verify_runtime_provider(accelerator.runtime_install_plan('vulkan'))
    assert verified is False
    assert 'Disable Intel Vulkan adapter on Windows driver version 101.1340' in detail
    assert detail.endswith('Failed to get a WebGPU adapter: No supported adapters')
    assert 'threadpools' not in detail and len(detail) <= 500


HELPERS = ('available_provider_names', 'session_arguments')


def _verifier_runtime(monkeypatch, mode, *, exports=HELPERS, offered=(), build_error=None, run_error=None):
    """The provider check's script, with a fake runtime and helpers it runs against in this process."""
    simulate_host(monkeypatch, 'linux')
    import importlib.metadata

    import numpy as np

    import daecore.inference as inference

    plan = accelerator.runtime_install_plan(mode)
    with mock.patch.object(probe, 'run_python_probe', return_value=SimpleNamespace(returncode=0)) as run:
        assert accelerator.verify_runtime_provider(plan)[0]
    state = SimpleNamespace(script=run.call_args.args[0], plan=plan, config=[], native_calls=[], preloaded=[])
    state.options = SimpleNamespace(add_session_config_entry=lambda *entry: state.config.append(entry))

    def execute(*_):
        if run_error is not None:
            raise run_error
        return [np.ones((3, 4, 5))]

    session = SimpleNamespace(get_providers=lambda: [plan.provider],
                              get_inputs=lambda: [SimpleNamespace(name='input')], run=execute)

    def construct(*args, **kwargs):
        import os

        from daecore.inference.execution import MODEL_SCHEDULER

        active = MODEL_SCHEDULER.snapshot()['active']
        assert active is not None and active['executor'][0] == os.getpid()
        state.native_calls.append(kwargs)
        if build_error is not None:
            raise build_error
        return session

    runtime = ModuleType('onnxruntime')
    runtime.__version__ = hardware.ONNX_RUNTIME_VERSION
    runtime.SessionOptions = lambda: state.options
    runtime.InferenceSession = construct
    runtime.preload_dlls = lambda **kwargs: state.preloaded.append(kwargs)
    monkeypatch.setitem(sys.modules, 'onnxruntime', runtime)
    monkeypatch.setitem(sys.modules, 'onnxruntime.datasets', SimpleNamespace(get_example=lambda _: 'sigmoid.onnx'))
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: hardware.WEBGPU_PLUGIN_VERSION
                        if name == 'onnxruntime-ep-webgpu' else hardware.ONNX_RUNTIME_VERSION)

    def session_arguments(providers, *, options=None):
        # As the runtime's own helper does (test_vulkan): a WebGPU-only route turns CPU fallback off itself.
        if providers == [hardware.WEBGPU_PROVIDER]:
            options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
        return {'sess_options': options, 'route': providers}

    helpers = {
        'available_provider_names': lambda: (plan.provider, *offered, 'CPUExecutionProvider'),
        'session_arguments': session_arguments,
    }
    for name, export in zip(('accelerator', 'providers'), HELPERS, strict=True):
        module = ModuleType(f'daecore.inference.{name}')
        if export in exports:
            setattr(module, export, helpers[export])
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(inference, name, module)
    return state


@pytest.mark.parametrize('mode,exports,offered,refusal', [
    ('cuda', (), (), 'Incomplete provider helpers'),
    ('cpu', HELPERS[:1], (), 'Incomplete provider helpers'),
    ('vulkan', HELPERS, ('DmlExecutionProvider',), 'DirectML runtimes are not supported'),
    ('cpu', HELPERS, (), None),
    ('cuda', HELPERS, (), None),
    ('vulkan', HELPERS, (), None),
], ids=['no-helpers', 'partial-helpers', 'directml', 'complete-cpu', 'complete-cuda', 'complete-vulkan'])
def test_verifier_runs_only_through_the_runtimes_provider_helpers(monkeypatch, mode, exports, offered, refusal):
    state = _verifier_runtime(monkeypatch, mode, exports=exports, offered=offered)
    if refusal:
        with pytest.raises(AssertionError, match=refusal):
            exec(state.script, {})
        assert not state.native_calls
    else:
        exec(state.script, {})
        assert state.native_calls == [{'sess_options': state.options, 'route': [state.plan.provider]}]
        # CUDA loads the NVIDIA wheels' libraries first; an accelerated session may not fall back to CPU.
        # The option is set exactly once: ONNX Runtime warns when a key is set twice, and that warning
        # once filled the whole failure detail.
        assert state.preloaded == ([{'directory': ''}] if mode == 'cuda' else [])
        assert state.config == ([] if mode == 'cpu' else [('session.disable_cpu_ep_fallback', '1')])


@pytest.mark.parametrize('stage', ['build', 'run'])
def test_a_device_that_refuses_the_graph_exits_apart_from_every_other_failure(monkeypatch, capsys, stage):
    refusal = RuntimeError('Failed to get a WebGPU adapter: No supported adapters')
    state = _verifier_runtime(monkeypatch, 'vulkan', **{f'{stage}_error': refusal})
    with pytest.raises(SystemExit) as exited:
        exec(state.script, {})
    assert exited.value.code == accelerator._REFUSED_EXIT
    assert 'No supported adapters' in capsys.readouterr().err


@pytest.mark.parametrize('failure', ['device context', 'file'])
def test_a_gpu_failure_that_is_not_the_providers_own_stays_an_ordinary_failure(monkeypatch, failure):
    """Exit 3 keeps the CPU until the driver changes; a lost device context or a locked file must not."""
    from daecore.inference.failures import AcceleratorError

    error = (AcceleratorError('gpu_context_failed', operation='construction', fault_kind='context_fatal')
             if failure == 'device context' else PermissionError('the model file is locked'))
    state = _verifier_runtime(monkeypatch, 'vulkan', build_error=error)
    # The model memory wrapper reports a native error as the provider's, raised from the original.
    with pytest.raises(AcceleratorError) as raised:
        exec(state.script, {})
    assert error in (raised.value, raised.value.__cause__)


def test_a_cpu_check_never_blames_a_gpu_driver(monkeypatch):
    state = _verifier_runtime(monkeypatch, 'cpu', build_error=RuntimeError('the graph is invalid'))
    with pytest.raises(RuntimeError, match='the graph is invalid'):
        exec(state.script, {})


def test_a_failed_check_keeps_its_last_line_even_when_it_names_no_failure():
    detail = accelerator.failure_cause('Error while building graph\nAdapter unavailable (0x887A0005)\n')
    assert detail == 'Error while building graph; Adapter unavailable (0x887A0005)'


def test_a_device_short_of_memory_stays_an_ordinary_failure_worth_retrying(monkeypatch):
    from daecore.inference.failures import AcceleratorError

    state = _verifier_runtime(monkeypatch, 'vulkan', build_error=RuntimeError('Failed to allocate: out of memory'))
    with pytest.raises(AcceleratorError) as caught:
        exec(state.script, {})
    assert caught.value.fault_kind == 'capacity'


def test_a_refused_device_is_told_apart_from_a_failed_install(monkeypatch):
    plan = accelerator.runtime_install_plan('vulkan')
    refused = SimpleNamespace(returncode=accelerator._REFUSED_EXIT, stdout='',
                              stderr=f'{_DAWN_REFUSAL}\nTraceback (most recent call last):\n{_NO_ADAPTER}\n')
    with mock.patch.object(probe, 'run_python_probe', return_value=refused):
        verified, cause = accelerator.verify_runtime_provider(plan)
        assert verified is False and isinstance(cause, accelerator.ProviderRefusal)
        installed = []
        with pytest.raises(accelerator.ProviderRefused) as caught:
            accelerator.ensure_runtime_provider(plan, python_executable='candidate', install=installed.append)
    assert installed == list(plan.install_requirements)
    assert caught.value.cause.endswith('Failed to get a WebGPU adapter: No supported adapters')
    assert 'Update the GPU driver' in str(caught.value)
    failed = SimpleNamespace(returncode=1, stdout='', stderr='AssertionError: wrong runtime version')
    with mock.patch.object(probe, 'run_python_probe', return_value=failed):
        with pytest.raises(RuntimeError) as plain:
            accelerator.ensure_runtime_provider(plan, python_executable='candidate', install=lambda _r: None)
    assert not isinstance(plain.value, accelerator.ProviderRefused)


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
