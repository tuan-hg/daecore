"""Release-owned accelerator modes, dependencies and repair vocabulary.

Pure runtime facts shared by setup, update, inference and Doctor. No runtime
is imported or probed here; execution-profile ownership stays in inference.
"""
from __future__ import annotations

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
}
SUPPORTED_ACCELERATOR_MODES = ('auto', *_RUNTIME_INSTALL_PLANS)


def runtime_modes() -> tuple[str, ...]:
    """Registered runtime modes, without the automatic-selection request."""
    return tuple(_RUNTIME_INSTALL_PLANS)


def runtime_install_plan(mode: str) -> RuntimeInstallPlan:
    """Return the fixed dependency and provider contract for a mode."""
    try:
        return _RUNTIME_INSTALL_PLANS[mode]
    except KeyError as exc:
        raise ValueError(f'unsupported accelerator mode: {mode}') from exc


ACCELERATOR_REPAIR_COMMAND = f"daecore setup --accelerator <{'|'.join(SUPPORTED_ACCELERATOR_MODES)}>"
