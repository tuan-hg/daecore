"""Shared native sessions through the pinned ONNX Runtime WebGPU plugin.

WebGPU is the inference API. Windows/Linux explicitly select Vulkan; Apple
Silicon uses the plugin's native Metal default. Registration does not prove
model placement; candidate preparation profiles the actual graphs.
"""
from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import sys
import threading
from pathlib import Path

from daecore.inference import onnx_runtime
from daecore.inference.hardware import WEBGPU_PLUGIN_VERSION, WEBGPU_PROVIDER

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
    import onnxruntime_ep_webgpu as plugin

    from daecore.inference.hardware import ONNX_RUNTIME_VERSION

    ort = onnx_runtime.load()
    global _registered, _loader
    with _lock:
        if not _registered:
            if sys.platform == 'darwin' and platform.machine().lower() not in ('arm64', 'aarch64'):
                raise RuntimeError('Metal requires Apple Silicon')
            if ort.__version__ != ONNX_RUNTIME_VERSION:
                raise RuntimeError(f'WebGPU requires ONNX Runtime {ONNX_RUNTIME_VERSION}; found {ort.__version__}')
            version = importlib.metadata.version('onnxruntime-ep-webgpu')
            if version != WEBGPU_PLUGIN_VERSION:
                raise RuntimeError(f'WebGPU requires WebGPU plugin {WEBGPU_PLUGIN_VERSION}; found {version}')
            if plugin.get_ep_name() != WEBGPU_PROVIDER:
                raise RuntimeError('The WebGPU plugin reports an unexpected provider')
            loader = _load_system_vulkan()
            ort.register_execution_provider_library('daecore_webgpu', plugin.get_library_path())
            _loader = loader
            _registered = True
        devices = [device for device in ort.get_ep_devices() if device.ep_name == WEBGPU_PROVIDER]
    # Version 0.4.0 exposes one logical device and selects the physical adapter
    # by power preference. Do not interpret its logical ID as a DXGI ordinal.
    if len(devices) != 1:
        raise RuntimeError(f'Expected one WebGPU plugin device; found {len(devices)}')
    return devices


def configure_session(options) -> None:
    """Bind the native plugin; InferenceSession must receive no providers list."""
    settings = {
        'enableInt64': '1',
        'powerPreference': 'high-performance',
        'validationMode': 'basic',
        # Release transient storage buffers after native work completes.
        # Bucket caching accumulated ~900 MiB across changing shapes in the
        # qualification probe and starved fresh one-row admission under load.
        # The planner grants no reusable-arena credit to these sessions.
        'storageBufferCacheMode': 'lazyRelease',
    }
    # Plugin 0.4.0 accepts only Vulkan/D3D12 as explicit overrides. On macOS
    # Dawn's native default selects Metal; the string "Metal" is rejected.
    if sys.platform != 'darwin':
        settings['dawnBackendType'] = 'Vulkan'
    options.add_provider_for_devices(registered_devices(), settings)


__all__ = ['configure_session', 'registered_devices']
