"""Native Vulkan sessions through the pinned ONNX Runtime WebGPU plugin.

WebGPU is the inference API, not the selected device backend. Windows defaults
can choose D3D12, so every session explicitly requires Vulkan. Registration does
not prove model placement; candidate preparation profiles the actual graphs.
"""
from __future__ import annotations

import ctypes
import importlib.metadata
import os
import threading
from pathlib import Path

VULKAN_PROVIDER = 'WebGpuExecutionProvider'
VULKAN_PLUGIN_VERSION = '0.4.0'
VULKAN_RUNTIME_REQUIREMENT = f'onnxruntime-ep-webgpu=={VULKAN_PLUGIN_VERSION}'

_lock = threading.Lock()
_registered = False
_loader = None


def _load_system_vulkan():
    """Keep the driver loader alive; never search the workspace for a DLL."""
    if os.name != 'nt':
        return None  # The Linux plugin loads the system libvulkan.so.1.
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    get_directory = kernel.GetSystemDirectoryW
    get_directory.argtypes = [ctypes.c_wchar_p, ctypes.c_uint]
    get_directory.restype = ctypes.c_uint
    buffer = ctypes.create_unicode_buffer(32768)
    count = get_directory(buffer, len(buffer))
    if not 0 < count < len(buffer):
        raise OSError('Cannot resolve the Windows system Vulkan loader')
    return ctypes.WinDLL(str(Path(buffer.value) / 'vulkan-1.dll'))


def registered_devices():
    """Load the exact plugin and return its device handles in this process."""
    import onnxruntime as ort
    import onnxruntime_ep_webgpu as plugin

    from daecore.inference.accelerator import ONNX_RUNTIME_VERSION

    global _registered, _loader
    with _lock:
        if not _registered:
            if ort.__version__ != ONNX_RUNTIME_VERSION:
                raise RuntimeError(f'Vulkan requires ONNX Runtime {ONNX_RUNTIME_VERSION}; found {ort.__version__}')
            version = importlib.metadata.version('onnxruntime-ep-webgpu')
            if version != VULKAN_PLUGIN_VERSION:
                raise RuntimeError(f'Vulkan requires WebGPU plugin {VULKAN_PLUGIN_VERSION}; found {version}')
            if plugin.get_ep_name() != VULKAN_PROVIDER:
                raise RuntimeError('The Vulkan plugin reports an unexpected provider')
            loader = _load_system_vulkan()
            ort.register_execution_provider_library('daecore_vulkan', plugin.get_library_path())
            _loader = loader
            _registered = True
        devices = [device for device in ort.get_ep_devices() if device.ep_name == VULKAN_PROVIDER]
    # Version 0.4.0 exposes one logical device and selects the physical adapter
    # by power preference. Do not interpret its logical ID as a DXGI ordinal.
    if len(devices) != 1:
        raise RuntimeError(f'Expected one Vulkan plugin device; found {len(devices)}')
    return devices


def configure_session(options) -> None:
    """Bind the native plugin; InferenceSession must receive no providers list."""
    options.add_provider_for_devices(registered_devices(), {
        'dawnBackendType': 'Vulkan',
        'enableInt64': '1',
        'powerPreference': 'high-performance',
        'validationMode': 'basic',
        # Release transient storage buffers after native work completes.
        # Bucket caching accumulated ~900 MiB across changing shapes in the
        # qualification probe and starved fresh one-row admission under load.
        # The planner deliberately grants no reusable-arena credit to Vulkan.
        'storageBufferCacheMode': 'lazyRelease',
    })


__all__ = ['VULKAN_PROVIDER', 'VULKAN_RUNTIME_REQUIREMENT', 'configure_session', 'registered_devices']
