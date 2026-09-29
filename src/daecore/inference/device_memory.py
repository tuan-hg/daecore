"""Live accelerator memory, read from the operating system and the device.

Accelerated batch geometry is planned against what the device can actually
hold right now, not against a number swept once on one machine. Two
authorities are read and combined:

- the device-wide picture — physical memory and how much every process on
  the adapter currently holds — from the CUDA runtime or the native NVML API on
  NVIDIA hardware; this is what leaves room for the other applications a
  user is running;
- on Windows, the WDDM budget DXGI grants THIS process
  (``IDXGIAdapter3::QueryVideoMemoryInfo``) and what this process holds,
  because exceeding that budget does not fail: the OS silently pages the
  overflow to system memory and the graph runs an order of magnitude slower.

A plan takes the smaller of the two limits. Every probe is best-effort: a
platform that can answer neither yields ``None``. GPU serving then attempts
one conservative row; CPU geometry keeps its registered fallback.
"""
from __future__ import annotations

import atexit
import ctypes
import functools
import os
import threading
import time
from dataclasses import dataclass, field

CPU_PROVIDER = 'CPUExecutionProvider'
CUDA_PROVIDER = 'CUDAExecutionProvider'
DML_PROVIDER = 'DmlExecutionProvider'
VULKAN_PROVIDER = 'WebGpuExecutionProvider'

_NVIDIA_VENDOR_ID = 0x10DE
_SOFTWARE_VENDOR_ID = 0x1414  # Microsoft Basic Render Driver
_DXGI_ADAPTER_FLAG_SOFTWARE = 0x2
_DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0
_CACHE_SECONDS = 2.0


@dataclass(frozen=True)
class DeviceMemory:
    """One reading of an accelerator's memory.

    ``device_used_bytes`` is what every process on the adapter holds, or
    ``None`` where the platform cannot say; ``process_budget_bytes`` and
    ``process_used_bytes`` are the OS budget and current use of this process
    (DXGI on Windows), or ``None`` elsewhere. ``sources`` names the probes
    that produced the reading so a receipt can say which authority spoke.
    """

    provider: str
    adapter: str
    total_bytes: int
    device_used_bytes: int | None
    process_budget_bytes: int | None
    process_used_bytes: int | None
    sources: tuple[str, ...]
    # Kept through memoization and worker transport. A caller must not credit
    # allocations completed after this observation against its old usage.
    observed_at_ns: int = field(default_factory=time.perf_counter_ns)

    def capacity_bytes(
        self, *, session_bytes: int, headroom_bytes: int, own_bytes: int | None,
    ) -> int | None:
        """Bytes a session may plan its batches with, beyond the session itself.

        ``own_bytes`` is this session's resident/arena estimate, never the
        entire process footprint. Other sessions in the same process consume
        both physical room and the process budget. Before construction the
        caller supplies zero; an unknown own footprint earns no credit.
        """
        own = max(0, own_bytes or 0)
        for used in (self.process_used_bytes, self.device_used_bytes):
            if used is not None:
                own = min(own, max(0, used))
        limits: list[int] = []
        if self.device_used_bytes is not None:
            others = max(0, self.device_used_bytes - own)
            limits.append(self.total_bytes - others)
        if self.process_budget_bytes is not None and self.process_used_bytes is not None:
            limits.append(self.process_budget_bytes - max(0, self.process_used_bytes - own))
        if not limits:
            return None
        return max(0, min(limits) - session_bytes - headroom_bytes)


_lock = threading.Lock()
_cache: dict[str, tuple[float, DeviceMemory | None]] = {}


def device_memory(provider: str, *, max_age_seconds: float = _CACHE_SECONDS) -> DeviceMemory | None:
    """The live memory reading for ``provider``, or ``None`` when unknown.

    CPU uses available system RAM. Readings are memoized for ``max_age_seconds``:
    final GPU admission passes zero to obtain a fresh native reading. No probe
    launches a subprocess or reuses an old reading to admit an allocation.
    """
    if provider not in (CPU_PROVIDER, CUDA_PROVIDER, DML_PROVIDER, VULKAN_PROVIDER):
        return None
    now = time.monotonic()
    with _lock:
        cached = _cache.get(provider)
        if cached is not None and max_age_seconds > 0:
            at, reading = cached
            if now - at <= max_age_seconds:
                return reading
    reading = _probe(provider)
    with _lock:
        _cache[provider] = (now, reading)
    return reading


def _probe(provider: str) -> DeviceMemory | None:
    started_at_ns = time.perf_counter_ns()
    if provider == CPU_PROVIDER:
        try:
            import psutil

            memory = psutil.virtual_memory()
        except (ImportError, OSError):
            return None
        return DeviceMemory(
            provider=provider, adapter='system RAM', total_bytes=memory.total,
            device_used_bytes=memory.total - memory.available,
            process_budget_bytes=None, process_used_bytes=None,
            sources=('system-available-memory',), observed_at_ns=started_at_ns,
        )
    process = _guarded(_dxgi_reading, provider) if os.name == 'nt' else None
    devices = []
    if provider == CUDA_PROVIDER:
        # CUDA's Windows reading can omit memory held by other graphics APIs.
        # Bound it by the driver picture as well, when adapter identity is
        # unambiguous. Never initialize CUDA for a DirectML session.
        devices = [row for row in (_guarded(_cudart_reading, provider),
                                   _guarded(_nvml_reading, provider)) if row is not None]
    if process is None and not devices:
        return None
    primary = devices[0] if devices else process
    assert primary is not None
    total = min(row.total_bytes for row in devices) if devices else primary.total_bytes
    free = min((row.total_bytes - row.device_used_bytes for row in devices
                if row.device_used_bytes is not None), default=None)
    observations = ([process] if process is not None else []) + devices
    return DeviceMemory(
        provider=provider,
        adapter=primary.adapter,
        # The driver owns the physical picture; DXGI's dedicated figure
        # excludes the driver's reserved region.
        total_bytes=total,
        device_used_bytes=max(0, total - free) if free is not None else primary.device_used_bytes,
        process_budget_bytes=process.process_budget_bytes if process is not None else None,
        process_used_bytes=process.process_used_bytes if process is not None else None,
        sources=tuple(
            source
            for reading in observations
            for source in reading.sources
        ),
        # The readings are not atomic. An allocation may complete while a
        # second native probe is still running, so merged usage
        # cannot earn the freshness of the last probe to finish.
        observed_at_ns=min(
            started_at_ns,
            *(reading.observed_at_ns for reading in observations),
        ),
    )


def _guarded(probe, provider: str) -> DeviceMemory | None:
    try:
        return probe(provider)
    except Exception:  # noqa: BLE001 - every probe is best-effort
        return None


# --- Windows: DXGI video-memory budget of this process -----------------------


class _GUID(ctypes.Structure):
    _fields_ = [
        ('Data1', ctypes.c_uint32),
        ('Data2', ctypes.c_uint16),
        ('Data3', ctypes.c_uint16),
        ('Data4', ctypes.c_ubyte * 8),
    ]

    @classmethod
    def of(cls, text: str) -> _GUID:
        parts = text.strip('{}').split('-')
        data4 = bytes.fromhex(parts[3] + parts[4])
        return cls(int(parts[0], 16), int(parts[1], 16), int(parts[2], 16), (ctypes.c_ubyte * 8)(*data4))


class _LUID(ctypes.Structure):
    _fields_ = [('LowPart', ctypes.c_uint32), ('HighPart', ctypes.c_int32)]


class _DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ('Description', ctypes.c_wchar * 128),
        ('VendorId', ctypes.c_uint32),
        ('DeviceId', ctypes.c_uint32),
        ('SubSysId', ctypes.c_uint32),
        ('Revision', ctypes.c_uint32),
        ('DedicatedVideoMemory', ctypes.c_size_t),
        ('DedicatedSystemMemory', ctypes.c_size_t),
        ('SharedSystemMemory', ctypes.c_size_t),
        ('AdapterLuid', _LUID),
        ('Flags', ctypes.c_uint32),
    ]


class _DXGI_QUERY_VIDEO_MEMORY_INFO(ctypes.Structure):
    _fields_ = [
        ('Budget', ctypes.c_uint64),
        ('CurrentUsage', ctypes.c_uint64),
        ('AvailableForReservation', ctypes.c_uint64),
        ('CurrentReservation', ctypes.c_uint64),
    ]


_IID_IDXGIFactory1 = '770aae78-f26f-4dba-a829-253c83d1b387'
_IID_IDXGIAdapter3 = '645967a4-1392-4310-a798-8053ce3e93fd'


def _com_method(obj: ctypes.c_void_p, index: int, *argtypes):
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    prototype = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, *argtypes)
    return prototype(vtable[index])


def _release(obj: ctypes.c_void_p) -> None:
    if obj:
        try:
            _com_method(obj, 2)(obj)
        except Exception:  # noqa: BLE001 - releasing is best-effort
            pass


def _single_dxgi_hardware_adapter(factory) -> bool:
    """Whether an independently selected Vulkan device has one possible DXGI peer.

    The WebGPU plugin does not expose the chosen adapter LUID. With multiple
    hardware adapters, a DXGI ordinal is not evidence of that device's budget.
    Unknown memory keeps serving on its conservative one-row plan.
    """
    enum_adapters = _com_method(factory, 12, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
    count = 0
    index = 0
    while True:
        adapter = ctypes.c_void_p()
        result = enum_adapters(factory, index, ctypes.byref(adapter))
        if result < 0:
            return result == ctypes.c_int32(0x887A0002).value and count == 1  # DXGI_ERROR_NOT_FOUND
        if not adapter:
            return False
        index += 1
        try:
            desc = _DXGI_ADAPTER_DESC1()
            if _com_method(adapter, 10, ctypes.POINTER(_DXGI_ADAPTER_DESC1))(adapter, ctypes.byref(desc)) < 0:
                return False
            if not (desc.Flags & _DXGI_ADAPTER_FLAG_SOFTWARE or desc.VendorId == _SOFTWARE_VENDOR_ID):
                count += 1
                if count > 1:
                    return False
        finally:
            _release(adapter)


def _dxgi_reading(provider: str) -> DeviceMemory | None:
    """This process's WDDM budget on the adapter ``provider`` executes on.

    DirectML executes on the first hardware adapter DXGI enumerates (its
    default device index); CUDA on Windows executes on the first NVIDIA
    adapter. Software adapters never qualify.
    """
    if os.name != 'nt':
        return None
    dxgi = ctypes.WinDLL('dxgi')
    create = dxgi.CreateDXGIFactory1
    create.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    create.restype = ctypes.c_int32
    factory = ctypes.c_void_p()
    if create(ctypes.byref(_GUID.of(_IID_IDXGIFactory1)), ctypes.byref(factory)) < 0 or not factory:
        return None
    try:
        if provider == VULKAN_PROVIDER and not _single_dxgi_hardware_adapter(factory):
            return None
        enum_adapters = _com_method(factory, 12, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            if enum_adapters(factory, index, ctypes.byref(adapter)) < 0 or not adapter:
                return None
            index += 1
            try:
                desc = _DXGI_ADAPTER_DESC1()
                if _com_method(adapter, 10, ctypes.POINTER(_DXGI_ADAPTER_DESC1))(adapter, ctypes.byref(desc)) < 0:
                    continue
                if desc.Flags & _DXGI_ADAPTER_FLAG_SOFTWARE or desc.VendorId == _SOFTWARE_VENDOR_ID:
                    continue
                if provider == CUDA_PROVIDER and desc.VendorId != _NVIDIA_VENDOR_ID:
                    continue
                adapter3 = ctypes.c_void_p()
                query_interface = _com_method(adapter, 0, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
                if query_interface(adapter, ctypes.byref(_GUID.of(_IID_IDXGIAdapter3)), ctypes.byref(adapter3)) < 0:
                    return None
                try:
                    info = _DXGI_QUERY_VIDEO_MEMORY_INFO()
                    query = _com_method(
                        adapter3, 14, ctypes.c_uint32, ctypes.c_int32,
                        ctypes.POINTER(_DXGI_QUERY_VIDEO_MEMORY_INFO),
                    )
                    if query(adapter3, 0, _DXGI_MEMORY_SEGMENT_GROUP_LOCAL, ctypes.byref(info)) < 0:
                        return None
                finally:
                    _release(adapter3)
                # With one NVIDIA adapter, the vendor match binds NVML to
                # this DirectML device without waking CUDA or guessing an
                # ordinal across two APIs. Other adapters use their OS budget.
                physical = (_guarded(_nvml_reading, provider)
                            if provider in (DML_PROVIDER, VULKAN_PROVIDER) and desc.VendorId == _NVIDIA_VENDOR_ID else None)
                return DeviceMemory(
                    provider=provider,
                    adapter=str(desc.Description),
                    total_bytes=physical.total_bytes if physical is not None else int(desc.DedicatedVideoMemory),
                    device_used_bytes=physical.device_used_bytes if physical is not None else None,
                    process_budget_bytes=int(info.Budget),
                    process_used_bytes=int(info.CurrentUsage),
                    sources=('dxgi',) + (physical.sources if physical is not None else ()),
                )
            finally:
                _release(adapter)
    finally:
        _release(factory)


# --- Device-wide picture: the CUDA runtime, then the native driver API ------


@functools.cache
def _cudart_library():
    """The CUDA runtime library, loaded once per process (``None`` once, when absent)."""
    candidates: list[str] = []
    try:
        import nvidia.cuda_runtime as runtime_package  # type: ignore[import-not-found]

        for root in runtime_package.__path__:
            for name in ('bin/cudart64_12.dll', 'lib/libcudart.so.12'):
                candidates.append(os.path.join(root, *name.split('/')))
    except Exception:  # noqa: BLE001 - the pip runtime is optional
        pass
    candidates += ['cudart64_12.dll', 'libcudart.so.12', 'libcudart.so']
    for candidate in candidates:
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    return None


def _cudart_reading(provider: str) -> DeviceMemory | None:
    library = _cudart_library()
    if library is None:
        return None
    free = ctypes.c_size_t()
    total = ctypes.c_size_t()
    library.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    library.cudaMemGetInfo.restype = ctypes.c_int
    if library.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) != 0:
        return None
    return DeviceMemory(
        provider=provider,
        adapter='cuda:0',
        total_bytes=int(total.value),
        device_used_bytes=int(total.value) - int(free.value),
        process_budget_bytes=None,
        process_used_bytes=None,
        sources=('cudart',),
    )


class _NvmlMemory(ctypes.Structure):
    _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]


@functools.cache
def _nvml_library():
    """NVML ships with the driver, independent of the optional CUDA runtime DLL."""
    try:
        library = ctypes.CDLL('nvml.dll' if os.name == 'nt' else 'libnvidia-ml.so.1')
    except OSError:
        return None
    library.nvmlInit_v2.argtypes = []
    library.nvmlInit_v2.restype = ctypes.c_int
    library.nvmlShutdown.argtypes = []
    library.nvmlShutdown.restype = ctypes.c_int
    library.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
    library.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
    library.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
    library.nvmlDeviceGetCount_v2.restype = ctypes.c_int
    library.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
    library.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
    if library.nvmlInit_v2() != 0:
        return None
    atexit.register(library.nvmlShutdown)
    return library


def _nvml_reading(provider: str) -> DeviceMemory | None:
    library = _nvml_library()
    if library is None:
        return None
    count = ctypes.c_uint()
    if library.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0 or count.value != 1:
        return None  # an NVML ordinal alone cannot identify a multi-GPU serving device
    handle, info = ctypes.c_void_p(), _NvmlMemory()
    if library.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
        return None
    if library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(info)) != 0:
        return None
    if not 0 <= info.free <= info.total or not 0 <= info.used <= info.total or info.total == 0:
        return None
    return DeviceMemory(
        provider=provider, adapter='nvidia:0', total_bytes=int(info.total),
        device_used_bytes=int(info.total - info.free),
        process_budget_bytes=None,
        process_used_bytes=None,
        sources=('nvml',),
    )


def reset_cache_for_tests() -> None:
    with _lock:
        _cache.clear()
    _nvml_library.cache_clear()


__all__ = [
    'CPU_PROVIDER',
    'CUDA_PROVIDER',
    'DML_PROVIDER',
    'DeviceMemory',
    'device_memory',
    'reset_cache_for_tests',
]
