"""Release-owned accelerator modes, dependencies and repair vocabulary.

Pure runtime facts shared by setup, update, inference and Doctor. No runtime
is imported or probed here; execution-profile ownership stays in inference.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
WEBGPU_PROVIDER = 'WebGpuExecutionProvider'
# The base wheel must match every accelerated overlay. These distributions
# share the ``onnxruntime`` import namespace, so mixed versions leave the
# realized native package dependent on install order alone.
ONNX_RUNTIME_VERSION = "1.24.4"
ONNX_RUNTIME_BASE_REQUIREMENT = f"onnxruntime=={ONNX_RUNTIME_VERSION}"
CUDA_RUNTIME_REQUIREMENT = f"onnxruntime-gpu[cuda,cudnn]=={ONNX_RUNTIME_VERSION}"
WEBGPU_PLUGIN_VERSION = '0.4.0'
WEBGPU_RUNTIME_REQUIREMENT = f'onnxruntime-ep-webgpu=={WEBGPU_PLUGIN_VERSION}'


@dataclass(frozen=True)
class RuntimeInstallPlan:
    """One fixed ONNX runtime provider contract."""

    provider_mode: str
    label: str
    provider: str
    runtime_version: str
    install_requirements: tuple[str, ...]

    @property
    def distribution(self) -> str:
        """The final distribution installed to realize this provider."""
        return self.install_requirements[-1].split('==', 1)[0].split('[', 1)[0]


_RUNTIME_INSTALL_PLANS = {
    'cpu': RuntimeInstallPlan('cpu', 'CPU', CPU_PROVIDER, ONNX_RUNTIME_VERSION,
                              (ONNX_RUNTIME_BASE_REQUIREMENT,)),
    'cuda': RuntimeInstallPlan('cuda', 'CUDA', CUDA_PROVIDER, ONNX_RUNTIME_VERSION,
                               (ONNX_RUNTIME_BASE_REQUIREMENT, CUDA_RUNTIME_REQUIREMENT)),
    'vulkan': RuntimeInstallPlan('vulkan', 'Vulkan', WEBGPU_PROVIDER, ONNX_RUNTIME_VERSION,
                                 (ONNX_RUNTIME_BASE_REQUIREMENT, WEBGPU_RUNTIME_REQUIREMENT)),
    'metal': RuntimeInstallPlan('metal', 'Metal', WEBGPU_PROVIDER, ONNX_RUNTIME_VERSION,
                                (ONNX_RUNTIME_BASE_REQUIREMENT, WEBGPU_RUNTIME_REQUIREMENT)),
}
SUPPORTED_ACCELERATOR_MODES = ('auto', *_RUNTIME_INSTALL_PLANS)

# Parts of cuDNN for work no served model does: convolution, recurrent layers and the kernels
# it compiles or picks for them. cudnn itself, cudnn_ops and cudnn_graph do load.
_UNUSED_CUDNN = ('adv', 'cnn', 'engines_precompiled', 'engines_runtime_compiled', 'engines_tensor_ir', 'ext', 'heuristic')


def unused_package_files(*, platform: str | None = None) -> dict[str, tuple[str, ...]]:
    """Files the locked packages install that nothing in this release loads, as paths in site-packages.

    Managed runtimes leave them out (`package_install`). A path ending in ``/`` is a whole folder. The list
    holds for the locked package versions and the served models: the models gave the same output without these
    files on an NVIDIA GPU, on Windows and on Linux. Check it again when either changes.
    """
    # ONNX Runtime requires both for a command-line tool; nothing imports them to run a model.
    unused = {'sympy': ('sympy/',), 'mpmath': ('mpmath/',)}
    platform = platform or sys.platform
    # Daecore's own small libraries take the place of cuFFT and, on Linux, cuRAND. The CUDA provider needs both to load
    # at all, but no model calls them (`inference.providers`).
    if platform == 'win32':
        unused |= {
            'nvidia-cufft-cu12': ('nvidia/cufft/bin/cufft64_11.dll', 'nvidia/cufft/bin/cufftw64_11.dll'),
            'nvidia-cudnn-cu12': tuple(f'nvidia/cudnn/bin/cudnn_{part}64_9.dll' for part in _UNUSED_CUDNN),
            'nvidia-cuda-nvrtc-cu12': ('nvidia/cuda_nvrtc/bin/nvrtc64_120_0.alt.dll',),
            'nvidia-nvjitlink-cu12': ('nvidia/nvjitlink/',),
            'nvidia-curand-cu12': ('nvidia/curand/',),
        }
    elif platform == 'linux':
        unused |= {
            'nvidia-cufft-cu12': ('nvidia/cufft/lib/libcufft.so.11', 'nvidia/cufft/lib/libcufftw.so.11'),
            'nvidia-curand-cu12': ('nvidia/curand/lib/libcurand.so.10',),
            'nvidia-cudnn-cu12': tuple(f'nvidia/cudnn/lib/libcudnn_{part}.so.9' for part in _UNUSED_CUDNN),
            'nvidia-cuda-nvrtc-cu12': ('nvidia/cuda_nvrtc/lib/libnvrtc.alt.so.12',
                                       'nvidia/cuda_nvrtc/lib/libnvrtc-builtins.alt.so.12.9'),
            'nvidia-nvjitlink-cu12': ('nvidia/nvjitlink/',),
        }
    return unused


def runtime_modes() -> tuple[str, ...]:
    """Registered runtime modes, without the automatic-selection request."""
    return tuple(_RUNTIME_INSTALL_PLANS)


def runtime_install_plan(mode: str) -> RuntimeInstallPlan:
    """Return the fixed dependency and provider contract for a mode."""
    try:
        return _RUNTIME_INSTALL_PLANS[mode]
    except KeyError as exc:
        raise ValueError(f'unsupported accelerator mode: {mode}') from exc


def runtime_mode_for_provider(provider: str, *, platform: str | None = None) -> str | None:
    """Native backend behind a provider in the observed process's platform."""
    if provider == WEBGPU_PROVIDER:
        return 'metal' if (platform or sys.platform) == 'darwin' else 'vulkan'
    return {CPU_PROVIDER: 'cpu', CUDA_PROVIDER: 'cuda'}.get(provider)


def provider_label(provider: str, *, platform: str | None = None, mode: str | None = None) -> str:
    if mode not in _RUNTIME_INSTALL_PLANS or runtime_install_plan(mode).provider != provider:
        mode = runtime_mode_for_provider(provider, platform=platform)
    return (runtime_install_plan(mode).label if mode else
            {'ROCMExecutionProvider': 'ROCm'}.get(provider, provider.removesuffix('ExecutionProvider')))


ACCELERATOR_REPAIR_COMMAND = f"daecore setup --accelerator <{'|'.join(SUPPORTED_ACCELERATOR_MODES)}>"
# Explicit re-check, including after an inconclusive automatic comparison.
ACCELERATOR_RECHECK_COMMAND = "daecore setup --accelerator auto"
