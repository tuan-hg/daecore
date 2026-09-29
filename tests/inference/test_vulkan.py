"""Vulkan is explicit, pinned, and isolated; plugin discovery is not GPU proof."""
import sys
from types import SimpleNamespace

import pytest

from daecore.inference import accelerator_worker, providers, vulkan


@pytest.fixture
def plugin(monkeypatch):
    calls = []
    device = SimpleNamespace(ep_name=vulkan.VULKAN_PROVIDER)
    runtime = SimpleNamespace(
        __version__='1.24.4',
        register_execution_provider_library=lambda *args: calls.append(args),
        get_ep_devices=lambda: [device],
    )
    monkeypatch.setitem(sys.modules, 'onnxruntime', runtime)
    monkeypatch.setitem(sys.modules, 'onnxruntime_ep_webgpu', SimpleNamespace(
        get_ep_name=lambda: vulkan.VULKAN_PROVIDER,
        get_library_path=lambda: 'qualified-plugin',
    ))
    monkeypatch.setattr(vulkan.importlib.metadata, 'version', lambda _: vulkan.VULKAN_PLUGIN_VERSION)
    monkeypatch.setattr(vulkan, '_registered', False)
    monkeypatch.setattr(vulkan, '_loader', None)
    monkeypatch.setattr(vulkan, '_load_system_vulkan', lambda: 'system-vulkan-loader')
    return runtime, device, calls


def test_pinned_plugin_registers_once_and_keeps_the_system_loader(plugin):
    _, device, calls = plugin
    assert vulkan.registered_devices() == [device]
    assert vulkan.registered_devices() == [device]
    assert calls == [('daecore_vulkan', 'qualified-plugin')]
    assert vulkan._loader == 'system-vulkan-loader'


def test_wrong_plugin_version_never_registers(plugin, monkeypatch):
    _, _, calls = plugin
    monkeypatch.setattr(vulkan.importlib.metadata, 'version', lambda _: '0.3.0')
    with pytest.raises(RuntimeError, match='requires WebGPU plugin'):
        vulkan.registered_devices()
    assert calls == []
    assert not vulkan._registered


def test_wrong_core_version_never_loads_the_plugin(plugin):
    runtime, _, calls = plugin
    runtime.__version__ = '1.25.0'
    with pytest.raises(RuntimeError, match='requires ONNX Runtime'):
        vulkan.registered_devices()
    assert calls == []


def test_failed_loader_does_not_poison_a_later_retry(plugin, monkeypatch):
    _, _, calls = plugin

    def unavailable():
        raise OSError('driver missing')

    monkeypatch.setattr(vulkan, '_load_system_vulkan', unavailable)
    with pytest.raises(OSError, match='driver missing'):
        vulkan.registered_devices()
    assert not vulkan._registered and not calls
    monkeypatch.setattr(vulkan, '_load_system_vulkan', lambda: 'repaired')
    assert vulkan.registered_devices()


@pytest.mark.parametrize('count', [0, 2])
def test_changed_plugin_device_contract_is_refused(plugin, count):
    runtime, device, _ = plugin
    runtime.get_ep_devices = lambda: [device] * count
    with pytest.raises(RuntimeError, match='Expected one Vulkan plugin device'):
        vulkan.registered_devices()


@pytest.mark.parametrize('cpu_control', [True, False])
def test_vulkan_sessions_do_not_override_plugin_selection_with_a_provider_list(plugin, cpu_control):
    configured = []
    options = SimpleNamespace(
        add_provider_for_devices=lambda devices, settings: configured.append(('plugin', devices, settings)),
        add_session_config_entry=lambda *args: configured.append(('config', *args)),
    )
    chain = [vulkan.VULKAN_PROVIDER] + (['CPUExecutionProvider'] if cpu_control else [])
    arguments = providers.session_arguments(chain, options=options)
    assert arguments == {'sess_options': options}
    settings = next(row[2] for row in configured if row[0] == 'plugin')
    assert settings['dawnBackendType'] == 'Vulkan'
    assert settings['enableInt64'] == '1'
    assert settings['powerPreference'] == 'high-performance'
    # The default storage cache retains buffers across changing sequence
    # shapes and can starve a later single-row call under desktop contention.
    assert settings['storageBufferCacheMode'] == 'lazyRelease'
    assert (('config', 'session.disable_cpu_ep_fallback', '1') in configured) is not cpu_control


@pytest.mark.parametrize('chain', [
    ['CPUExecutionProvider', vulkan.VULKAN_PROVIDER],
    [vulkan.VULKAN_PROVIDER, 'CUDAExecutionProvider'],
    [vulkan.VULKAN_PROVIDER, vulkan.VULKAN_PROVIDER],
])
def test_vulkan_cannot_inherit_another_accelerator_chain(chain):
    with pytest.raises(ValueError, match='lead provider'):
        providers.session_arguments(chain)


def test_cuda_settings_and_cpu_route_are_preserved():
    marker = object()
    assert providers.session_arguments(['CPUExecutionProvider'], options=marker) == {
        'sess_options': marker, 'providers': ['CPUExecutionProvider'],
    }
    arguments = providers.session_arguments(['CUDAExecutionProvider'], options=marker, cuda_memory_limit_bytes=2048)
    assert arguments['providers'] == [('CUDAExecutionProvider', {
        'use_tf32': '0', 'gpu_mem_limit': '2048', 'arena_extend_strategy': 'kSameAsRequested',
    })]


def test_vulkan_uses_the_native_worker_boundary(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(accelerator_worker, 'AcceleratorSession', lambda *args, **kwargs: calls.append((args, kwargs)))
    chain = [vulkan.VULKAN_PROVIDER, 'CPUExecutionProvider']
    accelerator_worker.create_resident_session(tmp_path / 'model.onnx', providers=chain)
    assert calls[0][1]['providers'] == chain


@pytest.mark.parametrize(('adapters', 'expected'), [
    ([(0x10DE, 0)], True),
    ([(0x1414, 2), (0x8086, 0)], True),
    ([(0x10DE, 0), (0x8086, 0)], False),
    ([], False),
    ([(0x1414, 2)], False),
])
def test_vulkan_never_borrows_an_ambiguous_adapter_budget(monkeypatch, adapters, expected):
    import ctypes

    from daecore.inference import device_memory as memory

    released, opened = [], []
    factory = ctypes.c_void_p(100)

    def method(owner, index, *types):
        if owner.value == 100:
            assert index == 12

            def enumerate_adapter(_factory, ordinal, pointer):
                if ordinal >= len(adapters):
                    return ctypes.c_int32(0x887A0002).value
                ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0] = ordinal + 1
                opened.append(ordinal + 1)
                return 0

            return enumerate_adapter
        assert index == 10

        def describe(adapter, pointer):
            description = ctypes.cast(pointer, ctypes.POINTER(memory._DXGI_ADAPTER_DESC1)).contents
            description.VendorId, description.Flags = adapters[adapter.value - 1]
            return 0

        return describe

    monkeypatch.setattr(memory, '_com_method', method)
    monkeypatch.setattr(memory, '_release', lambda value: released.append(value.value))
    assert memory._single_dxgi_hardware_adapter(factory) is expected
    assert sorted(opened) == sorted(released)


def test_vulkan_enumeration_failure_is_not_a_single_adapter(monkeypatch):
    from daecore.inference import device_memory as memory

    monkeypatch.setattr(memory, '_com_method', lambda *_: lambda *_: -1)
    assert memory._single_dxgi_hardware_adapter(object()) is False


def test_vulkan_native_oom_rebuilds_but_a_preflight_refusal_does_not():
    from daecore.inference.execution import AcceleratorError

    assert accelerator_worker.needs_session_rebuild(RuntimeError('VK_ERROR_OUT_OF_DEVICE_MEMORY'), vulkan.VULKAN_PROVIDER)
    refusal = AcceleratorError('gpu_memory_insufficient', provider=vulkan.VULKAN_PROVIDER,
                               operation='admission', detail='no room')
    assert not accelerator_worker.needs_session_rebuild(refusal, vulkan.VULKAN_PROVIDER)


def test_vulkan_install_plan_pins_both_components():
    from daecore.inference.accelerator import runtime_install_plan

    plan = runtime_install_plan('vulkan')
    assert plan.provider == vulkan.VULKAN_PROVIDER
    assert plan.runtime_version == '1.24.4'
    assert plan.install_requirements == ('onnxruntime==1.24.4', 'onnxruntime-ep-webgpu==0.4.0')


def test_native_capabilities_include_the_registered_plugin(plugin):
    from daecore.inference.accelerator import _available_provider_names

    runtime, _, _ = plugin
    runtime.get_available_providers = lambda: ['CPUExecutionProvider']
    assert _available_provider_names() == ('CPUExecutionProvider', vulkan.VULKAN_PROVIDER)


def test_failed_plugin_does_not_claim_a_native_provider(plugin):
    from daecore.inference.accelerator import _available_provider_names

    runtime, _, _ = plugin
    runtime.get_available_providers = lambda: ['CPUExecutionProvider']
    runtime.get_ep_devices = lambda: []
    assert _available_provider_names() == ('CPUExecutionProvider',)
