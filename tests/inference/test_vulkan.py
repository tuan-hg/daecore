"""Vulkan is explicit, pinned, and isolated; plugin discovery is not GPU proof."""
import ctypes
import gc
import importlib.util
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference import hardware, providers, webgpu
from daecore.inference.sessions import model_worker


def _fresh_module(module, monkeypatch):
    """Give a process-owned module a fresh lifetime without changing its state slots."""
    spec = importlib.util.spec_from_file_location(module.__name__, module.__file__)
    fresh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module.__name__, fresh)
    parent, _, name = module.__name__.rpartition('.')
    monkeypatch.setattr(sys.modules[parent], name, fresh)
    spec.loader.exec_module(fresh)
    return fresh


@pytest.fixture
def plugin(monkeypatch, tmp_path):
    fresh = _fresh_module(webgpu, monkeypatch)
    monkeypatch.setattr(sys.modules[__name__], 'webgpu', fresh)
    calls = []
    device = SimpleNamespace(ep_name=hardware.WEBGPU_PROVIDER)
    runtime = SimpleNamespace(
        __version__=hardware.ONNX_RUNTIME_VERSION,
        register_execution_provider_library=lambda *args: calls.append(args),
        get_ep_devices=lambda: [device],
        disable_telemetry_events=lambda: None,
    )
    monkeypatch.setitem(sys.modules, 'onnxruntime', runtime)
    monkeypatch.setitem(sys.modules, 'onnxruntime_ep_webgpu', SimpleNamespace(
        get_ep_name=lambda: hardware.WEBGPU_PROVIDER,
        get_library_path=lambda: 'qualified-plugin',
    ))
    monkeypatch.setattr(webgpu.importlib.metadata, 'version', lambda _: hardware.WEBGPU_PLUGIN_VERSION)
    state = SimpleNamespace(runtime=runtime, device=device, calls=calls, loads=[],
                            loaders=[], fail_loader=False, system=tmp_path / 'system')

    class Loader:
        pass

    def directory(buffer, size):
        buffer.value = str(state.system)
        return len(buffer.value)

    def load(name, **kwargs):
        state.loads.append(name)
        if name == 'kernel32':
            assert kwargs == {'use_last_error': True}
            return SimpleNamespace(GetSystemDirectoryW=directory)
        assert Path(name) == state.system / 'vulkan-1.dll'
        if state.fail_loader:
            raise OSError('driver missing')
        loader = Loader()
        state.loaders.append(weakref.ref(loader))
        return loader

    monkeypatch.setattr(webgpu, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(webgpu, 'sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(ctypes, 'WinDLL', load, raising=False)
    return state


def test_pinned_plugin_registers_once_and_keeps_the_system_loader(plugin):
    device, calls = plugin.device, plugin.calls
    assert webgpu.registered_devices() == [device]
    assert webgpu.registered_devices() == [device]
    assert calls == [('daecore_webgpu', 'qualified-plugin')]
    assert plugin.loads == ['kernel32', str(plugin.system / 'vulkan-1.dll')]
    gc.collect()
    assert len(plugin.loaders) == 1 and plugin.loaders[0]() is not None


def test_wrong_plugin_version_never_registers(plugin, monkeypatch):
    calls = plugin.calls
    monkeypatch.setattr(webgpu.importlib.metadata, 'version', lambda _: '0.3.0')
    with pytest.raises(RuntimeError, match='requires WebGPU plugin'):
        webgpu.registered_devices()
    assert calls == []
    assert plugin.loads == []
    monkeypatch.setattr(webgpu.importlib.metadata, 'version', lambda _: hardware.WEBGPU_PLUGIN_VERSION)
    assert webgpu.registered_devices() == [plugin.device]
    assert len(calls) == 1


def test_wrong_core_version_never_loads_the_plugin(plugin):
    runtime, calls = plugin.runtime, plugin.calls
    runtime.__version__ = '0.0.0'
    with pytest.raises(RuntimeError, match='requires ONNX Runtime'):
        webgpu.registered_devices()
    assert calls == []
    assert plugin.loads == []


def test_failed_loader_does_not_poison_a_later_retry(plugin):
    plugin.fail_loader = True
    with pytest.raises(OSError, match='driver missing'):
        webgpu.registered_devices()
    assert plugin.calls == []
    plugin.fail_loader = False
    assert webgpu.registered_devices() == [plugin.device]
    assert len(plugin.calls) == 1


@pytest.mark.parametrize('count', [0, 2])
def test_changed_plugin_device_contract_is_refused(plugin, count):
    runtime, device = plugin.runtime, plugin.device
    runtime.get_ep_devices = lambda: [device] * count
    with pytest.raises(RuntimeError, match='Expected one WebGPU plugin device'):
        webgpu.registered_devices()


@pytest.mark.parametrize('cpu_control', [True, False])
def test_vulkan_sessions_do_not_override_plugin_selection_with_a_provider_list(plugin, cpu_control):
    configured = []
    options = SimpleNamespace(
        add_provider_for_devices=lambda devices, settings: configured.append(('plugin', devices, settings)),
        add_session_config_entry=lambda *args: configured.append(('config', *args)),
    )
    chain = [hardware.WEBGPU_PROVIDER] + (['CPUExecutionProvider'] if cpu_control else [])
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


def test_metal_uses_native_selection_and_keeps_strict_plugin_options(monkeypatch):
    monkeypatch.setattr(webgpu, 'sys', SimpleNamespace(platform='darwin'))
    devices = [object()]
    monkeypatch.setattr(webgpu, 'registered_devices', lambda: devices)
    seen = []
    webgpu.configure_session(SimpleNamespace(add_provider_for_devices=lambda *args: seen.append(args)))
    configured, options = seen[0]
    assert configured is devices
    assert 'dawnBackendType' not in options  # Plugin 0.4.0 rejects the literal Metal.
    assert options['enableInt64'] == '1'
    assert options['storageBufferCacheMode'] == 'lazyRelease'


@pytest.mark.parametrize('chain', [
    ['CPUExecutionProvider', hardware.WEBGPU_PROVIDER],
    [hardware.WEBGPU_PROVIDER, 'CUDAExecutionProvider'],
    [hardware.WEBGPU_PROVIDER, hardware.WEBGPU_PROVIDER],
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
    monkeypatch.setattr(model_worker, 'WorkerSession', lambda *args, **kwargs: calls.append((args, kwargs)))
    chain = [hardware.WEBGPU_PROVIDER, 'CPUExecutionProvider']
    model_worker.create_resident_session(tmp_path / 'model.onnx', providers=chain)
    assert calls[0][1]['providers'] == chain


def _dxgi_probe(monkeypatch, adapters, *, enum_error_at=None):
    """Supply native COM objects so real dispatch, enumeration and release run."""
    from daecore.inference import device_memory as memory

    memory = _fresh_module(memory, monkeypatch)
    state = SimpleNamespace(opened=[], released=[], budgets=[], keepalive=[])
    void_pointer = ctypes.POINTER(ctypes.c_void_p)
    callback_type = getattr(ctypes, 'WINFUNCTYPE', ctypes.CFUNCTYPE)
    monkeypatch.setattr(ctypes, 'WINFUNCTYPE', callback_type, raising=False)

    def release(owner):
        state.released.append(owner)
        return 0

    def interface(methods):
        table = (ctypes.c_void_p * 15)()
        for index, arguments, function in [(2, [], release), *methods]:
            callback = callback_type(ctypes.c_int32, ctypes.c_void_p, *arguments)(function)
            state.keepalive.append(callback)
            table[index] = ctypes.cast(callback, ctypes.c_void_p).value
        pointer = ctypes.pointer(ctypes.cast(table, ctypes.POINTER(ctypes.c_void_p)))
        state.keepalive.extend([table, pointer])
        return ctypes.cast(pointer, ctypes.c_void_p)

    def budget(owner, node, segment, output):
        state.budgets.append(owner)
        output.contents.Budget = 6 << 30
        output.contents.CurrentUsage = 1 << 30
        return 0

    adapter3 = interface([(14, [ctypes.c_uint32, ctypes.c_int32,
                               ctypes.POINTER(memory._DXGI_QUERY_VIDEO_MEMORY_INFO)], budget)])

    def query_interface(owner, iid, output):
        output[0] = adapter3.value
        state.opened.append(adapter3.value)
        return 0

    def adapter(vendor, flags):
        def describe(owner, output):
            output.contents.Description = 'test adapter'
            output.contents.VendorId = vendor
            output.contents.Flags = flags
            output.contents.DedicatedVideoMemory = 8 << 30
            return 0

        return interface([
            (0, [ctypes.c_void_p, void_pointer], query_interface),
            (10, [ctypes.POINTER(memory._DXGI_ADAPTER_DESC1)], describe),
        ])

    handles = [adapter(*description) for description in adapters]

    def enumerate_adapter(owner, ordinal, output):
        if ordinal == enum_error_at:
            return -1
        if ordinal >= len(handles):
            return ctypes.c_int32(0x887A0002).value
        output[0] = handles[ordinal].value
        state.opened.append(handles[ordinal].value)
        return 0

    factory = interface([(12, [ctypes.c_uint32, void_pointer], enumerate_adapter)])

    def create(iid, output):
        ctypes.cast(output, void_pointer)[0] = factory.value
        state.opened.append(factory.value)
        return 0

    def library(name):
        assert name == 'dxgi'
        return SimpleNamespace(CreateDXGIFactory1=create)

    def unavailable(name):
        raise OSError('No ambient driver in this native-boundary fixture')

    monkeypatch.setattr(memory, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(ctypes, 'WinDLL', library, raising=False)
    monkeypatch.setattr(ctypes, 'CDLL', unavailable)
    return memory.device_memory(hardware.WEBGPU_PROVIDER, max_age_seconds=0), state


@pytest.mark.parametrize(('adapters', 'expected'), [
    ([(0x10DE, 0)], True),
    ([(0x1414, 2), (0x8086, 0)], True),
    ([(0x10DE, 0), (0x8086, 0)], False),
    ([], False),
    ([(0x1414, 2)], False),
])
def test_vulkan_never_borrows_an_ambiguous_adapter_budget(monkeypatch, adapters, expected):
    reading, state = _dxgi_probe(monkeypatch, adapters)
    assert (reading is not None) is expected
    if expected:
        assert reading.process_budget_bytes == 6 << 30
        assert reading.process_used_bytes == 1 << 30
        assert reading.sources == ('dxgi',)
    assert len(state.budgets) == int(expected)
    assert sorted(state.opened) == sorted(state.released)


@pytest.mark.parametrize('enum_error_at', [0, 1])
def test_vulkan_enumeration_failure_is_not_a_single_adapter(monkeypatch, enum_error_at):
    reading, state = _dxgi_probe(monkeypatch, [(0x8086, 0)], enum_error_at=enum_error_at)
    assert reading is None and state.budgets == []
    assert sorted(state.opened) == sorted(state.released)


def test_vulkan_native_oom_rebuilds_but_a_preflight_refusal_does_not():
    from daecore.inference.failures import AcceleratorError

    assert model_worker.needs_session_rebuild(RuntimeError('VK_ERROR_OUT_OF_DEVICE_MEMORY'), hardware.WEBGPU_PROVIDER)
    refusal = AcceleratorError('gpu_memory_insufficient', provider=hardware.WEBGPU_PROVIDER,
                               operation='admission', detail='no room')
    assert not model_worker.needs_session_rebuild(refusal, hardware.WEBGPU_PROVIDER)


def test_vulkan_install_plan_pins_both_components():
    from daecore.inference.accelerator import runtime_install_plan

    plan = runtime_install_plan('vulkan')
    assert plan.provider == hardware.WEBGPU_PROVIDER
    assert plan.runtime_version == hardware.ONNX_RUNTIME_VERSION
    assert plan.install_requirements == (f'onnxruntime=={hardware.ONNX_RUNTIME_VERSION}',
                                         f'onnxruntime-ep-webgpu=={hardware.WEBGPU_PLUGIN_VERSION}')


def _detected_status(plugin, monkeypatch):
    from daecore.inference import accelerator, hardware

    accelerator = _fresh_module(accelerator, monkeypatch)
    plugin.runtime.get_available_providers = lambda: ['CPUExecutionProvider']
    monkeypatch.setattr(hardware, 'detect_gpu_hardware', lambda: hardware.GpuHardware(True, 'test GPU'))
    return accelerator.detect_accelerator_status()


def test_native_capabilities_include_the_registered_plugin(plugin, monkeypatch):
    assert _detected_status(plugin, monkeypatch).providers == ('CPUExecutionProvider', hardware.WEBGPU_PROVIDER)


def test_failed_plugin_does_not_claim_a_native_provider(plugin, monkeypatch):
    plugin.runtime.get_ep_devices = lambda: []
    assert _detected_status(plugin, monkeypatch).providers == ('CPUExecutionProvider',)
