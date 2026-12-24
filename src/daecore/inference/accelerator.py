"""Find, explain, install and prove the ONNX Runtime provider of an installation.

The CPU and CUDA packages share the import name ``onnxruntime``, so an accelerated one is installed on purpose, and last.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, runtime_use
from daecore._exclusive_lock import LockFault
from daecore.inference import hardware as _hardware
from daecore.relay_support.diagnostics import stderr_note
from daecore.runtime_contracts import (
    ACCELERATOR_RECHECK_COMMAND,
    WEBGPU_PROVIDER,
    RuntimeInstallPlan,
    provider_label,
    runtime_install_plan,
    runtime_mode_for_provider,
)
from daecore.subprocesses import no_window_kwargs, runtime_check_command

_ACCELERATED_PROVIDERS = frozenset({
    WEBGPU_PROVIDER, "CUDAExecutionProvider", "ROCMExecutionProvider", "CoreMLExecutionProvider",
})


def accelerator_label(provider: str) -> str:
    """The operator-facing name of an execution provider."""
    return provider_label(provider)


@dataclass(frozen=True)
class AcceleratorStatus:
    """Snapshot of ONNX Runtime provider state plus hardware hints."""

    providers: tuple[str, ...]
    gpu_hardware_detected: bool
    gpu_hardware_detail: str | None
    platform: str
    import_error: str | None = None
    # An installed accelerated package whose provider did not load (`_detect_shadowed_provider_package`).
    shadowed_provider_package: str | None = None
    gpu_driver: str | None = None

    @property
    def accelerated_providers(self) -> tuple[str, ...]:
        return accelerated_provider_names(self.providers)


# One Doctor pass asks several times, and each answer costs a new interpreter that imports onnxruntime. Only a change of
# packages changes the answer, which takes far longer than this.
_PROVIDERS_MEMO_TTL_SEC = 30.0
_providers_memo: tuple[float, tuple[tuple[str, ...], str | None]] | None = None


def _onnx_providers() -> tuple[tuple[str, ...], str | None]:
    """The providers of the installed onnxruntime, read in another process.

    Windows cannot replace a loaded library, so importing onnxruntime here would block the repair this may lead to.
    """
    global _providers_memo
    memo = _providers_memo
    if memo is not None and (time.monotonic() - memo[0]) < _PROVIDERS_MEMO_TTL_SEC:
        return memo[1]
    result = _onnx_providers_uncached()
    _providers_memo = (time.monotonic(), result)
    return result


def available_provider_names() -> tuple[str, ...]:
    """Native capabilities, including the separately registered Vulkan plugin.

    This discovers a provider, not a usable GPU or model. Runtime and graph
    execution checks remain authoritative before activation.
    """
    import onnxruntime as ort

    providers = list(ort.get_available_providers())
    try:
        from daecore.inference.webgpu import registered_devices

        registered_devices()
    except Exception:  # noqa: BLE001 - diagnostics name an installed but unavailable plugin below
        pass
    else:
        if WEBGPU_PROVIDER not in providers:
            providers.append(WEBGPU_PROVIDER)
    return tuple(providers)


_DISCOVERY_TIMEOUT = "provider discovery did not finish within"


def discovery_unproven(status) -> bool:
    """Provider discovery ran out of time: the runtime is unverified, not missing."""
    return bool(status.import_error) and status.import_error.startswith(_DISCOVERY_TIMEOUT)


def _onnx_providers_uncached() -> tuple[tuple[str, ...], str | None]:
    if "onnxruntime" not in sys.modules:
        try:
            command, env = runtime_check_command(
                "import json; from daecore.inference.accelerator import available_provider_names;"
                "print(json.dumps(available_provider_names()))",
            )
            probe = runtime_use.runtime_run(
                command, env=env, capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
                **no_window_kwargs(),
            )
            if probe.returncode == 0:
                return tuple(json.loads(probe.stdout.strip())), None
            err = (probe.stderr or probe.stdout).strip().splitlines()
            if err:
                return (), err[-1][:300]
            return (), f"provider probe exited {probe.returncode}"
        except subprocess.TimeoutExpired as exc:
            # The same native discovery in this process would hang without a bound.
            return (), f"{_DISCOVERY_TIMEOUT} {exc.timeout:g} s"
        except (OSError, subprocess.SubprocessError, ValueError):
            pass  # fall through to the in-process read
    try:
        return available_provider_names(), None
    except Exception as exc:  # noqa: BLE001 - an unreadable provider list is reported as the error
        return (), exception_text.reason(exc)


def _detect_shadowed_provider_package(
    providers: tuple[str, ...],
    import_error: str | None,
) -> str | None:
    """An installed accelerated package whose provider did not load.

    `onnxruntime` and `onnxruntime-gpu` share one import name, so a plain `onnxruntime` installed later hides a CUDA build.
    """
    if import_error:
        return None
    if any(p in _ACCELERATED_PROVIDERS for p in providers):
        return None
    from importlib import metadata

    for package, provider in (
        ('onnxruntime-ep-webgpu', WEBGPU_PROVIDER),
        ('onnxruntime-gpu', 'CUDAExecutionProvider'),
    ):
        try:
            metadata.distribution(package)
        except metadata.PackageNotFoundError:
            continue
        except Exception:  # noqa: BLE001 - metadata probe is advisory
            continue
        if provider not in providers:
            return package
    return None


def accelerated_provider_names(providers) -> tuple[str, ...]:
    """The providers that compute on a local device. ONNX Runtime also lists others, such as a client for a cloud."""
    return tuple(p for p in providers if str(p) in _ACCELERATED_PROVIDERS)


def detect_accelerator_status() -> AcceleratorStatus:
    """Return the current ONNX provider + hardware state."""

    providers, import_error = _onnx_providers()
    gpu = _hardware.detect_gpu_hardware()
    return AcceleratorStatus(
        providers=providers,
        gpu_hardware_detected=gpu.detected,
        gpu_hardware_detail=gpu.detail,
        gpu_driver=gpu.driver,
        platform=sys.platform,
        import_error=import_error,
        shadowed_provider_package=_detect_shadowed_provider_package(
            providers, import_error,
        ),
    )


def _realized_provider(providers: tuple[str, ...]) -> str | None:
    """The provider an installed runtime realizes, preferring an accelerated one."""
    return (
        "CUDAExecutionProvider" if "CUDAExecutionProvider" in providers
        else WEBGPU_PROVIDER if WEBGPU_PROVIDER in providers
        else "CPUExecutionProvider" if "CPUExecutionProvider" in providers
        else None
    )


def _requested_resolution(status: AcceleratorStatus):
    """How the execution-profile authority resolves the recorded request on this hardware, or None."""
    import platform

    from daecore.inference import profile as execution_profile

    active = execution_profile.active_profile()
    snapshot = execution_profile.HardwareSnapshot(
        platform=str(status.platform),
        machine=platform.machine().upper(),
        gpu_detected=bool(status.gpu_hardware_detected),
        gpu_detail=status.gpu_hardware_detail,
        gpu_vendor=execution_profile.classify_gpu_vendor(
            status.gpu_hardware_detail
        ) if status.gpu_hardware_detected else None,
        gpu_driver=status.gpu_driver,
    )
    realized = _realized_provider(tuple(status.providers))
    if active.record is not None:
        requested = active.record.requested_mode
    else:
        # As in an update, a working accelerated runtime without a record is kept, such as Vulkan on an NVIDIA GPU.
        realized_mode = (runtime_mode_for_provider(realized, platform=status.platform)
                         if realized != 'CPUExecutionProvider' else None)
        requested = (
            realized_mode
            if realized_mode in execution_profile.supported_modes(snapshot)
            else "auto"
        )
    try:
        return execution_profile.resolve_requested(requested, snapshot)
    except execution_profile.ProfileError:
        return None


def _realizes(status: AcceleratorStatus, plan: RuntimeInstallPlan) -> bool:
    """Whether the installed runtime works and already is ``plan``'s."""
    if status.import_error is not None or status.shadowed_provider_package is not None:
        return False
    # A runtime offering DirectML needs the repair whatever else it offers.
    providers = tuple(status.providers)
    return "DmlExecutionProvider" not in providers and _realized_provider(providers) == plan.provider


def choose_runtime_install(status: AcceleratorStatus) -> RuntimeInstallPlan | None:
    """Return the runtime plan selected by the execution-profile authority.

    An automatic route setup has still to time needs no runtime yet: the timing decides.
    """
    resolution = _requested_resolution(status)
    if resolution is None or resolution.needs_timing:
        return None
    plan = runtime_install_plan(resolution.profile.mode)
    return None if _realizes(status, plan) else plan


def format_runtime_install_hint(plan: RuntimeInstallPlan | None) -> str:
    """Render the one supported ONNX Runtime provider switch."""

    if plan is None:
        return "No accelerated ONNX Runtime install plan is available for this machine."
    return f"run `daecore setup --accelerator {plan.provider_mode}`"


# The provider check's exit status when the device or its driver would not build or run the graph.
_REFUSED_EXIT = 3


def _provider_check(plan: RuntimeInstallPlan) -> tuple[str, str]:
    """The program that proves ``plan`` in the runtime it runs in, and its argument."""
    requirements = (requirement.rsplit("==", 1) for requirement in plan.install_requirements)
    expected = {
        "provider": plan.provider,
        "mode": plan.provider_mode,
        "runtime_version": plan.runtime_version,
        "distributions": {name.split("[", 1)[0]: version for name, version in requirements},
        "refused_exit": _REFUSED_EXIT,
    }
    return Path(__file__).with_name("provider_check.py").read_text(encoding="utf-8"), json.dumps(expected)


def verify_runtime_provider(
    plan: RuntimeInstallPlan,
    *,
    python_executable: str | None = None,
) -> tuple[bool | None, str]:
    """Prove the fixed runtime can create a provider-only session and execute.

    A new process of ``python_executable`` (default: this interpreter) sees the installed packages, not the libraries
    this process already loaded. ``None`` means the check ran out of time: the route is unproven, not failed. Callers
    that only need a proven route treat it as ``False``.
    """
    from daecore.inference.probe import run_python_probe

    script, argument = _provider_check(plan)
    try:
        verified = run_python_probe(script, arguments=(argument,), python=python_executable)
    except subprocess.TimeoutExpired as exc:
        return None, f"runtime verification did not finish within {exc.timeout:g} s"
    except LockFault:
        raise  # A failed lock is the operator's to repair, never a failed runtime.
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if verified.returncode == 0:
        return True, ""
    cause = failure_cause(verified.stderr or verified.stdout)
    return False, (ProviderRefusal(cause) if verified.returncode == _REFUSED_EXIT else cause)


class ProviderRefusal(str):
    """A failed provider check's cause, when the device or its driver refused the graph.

    Only a new driver or device can change it, so it is not worth retrying on this one.
    """


class ProviderRefused(RuntimeError):
    """A candidate's accelerated provider was refused by this device or its driver."""

    def __init__(self, plan, cause: str):
        super().__init__(f"{plan.provider} cannot run on this device's driver: {cause}; the active runtime is "
                         f"unchanged. Update the GPU driver, then re-run "
                         f"`daecore setup --accelerator {plan.provider_mode}`")
        self.cause = cause


# Words that mark the lines saying why a native check failed, among a runtime's ordinary log lines.
_CAUSE_MARKERS = ('error', 'fail', 'disable', 'not supported', 'unsupported', 'refuse', 'no supported')
_CAUSE_LIMIT = 500


def failure_cause(output: str) -> str:
    """The lines of a failed check's output that say why, ending with its last, within the detail limit.

    A native failure names its cause at the end of the output, after the runtime's own log lines.
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    marked = [line for line in lines[:-1] if any(marker in line.casefold() for marker in _CAUSE_MARKERS)]
    causes = [*marked, *lines[-1:]] if marked else lines
    kept: list[str] = []
    for line in reversed(causes):
        if kept and len('; '.join([line, *kept])) > _CAUSE_LIMIT:
            break
        kept.insert(0, line)
    return '; '.join(kept)[-_CAUSE_LIMIT:]


def _install_provider(plan: RuntimeInstallPlan, python_executable: str) -> None:
    from daecore.package_install import PackageDownloadError, install_overlay

    try:
        install_overlay(python_executable, plan.provider_mode, timeout=900)
    except Exception as exc:
        failure = PackageDownloadError if isinstance(exc, PackageDownloadError) else RuntimeError
        raise failure(
            f"could not install the fixed {plan.label} runtime: {exc}; "
            f"the active runtime is unchanged. Re-run "
            f"`daecore setup --accelerator {plan.provider_mode}`"
        ) from exc


def ensure_runtime_provider(
    plan: RuntimeInstallPlan,
    *,
    python_executable: str,
    allow_install: bool = True,
) -> None:
    """Install and prove ``plan`` in a candidate before it may be promoted."""
    if verify_runtime_provider(plan, python_executable=python_executable)[0]:
        return
    if not allow_install:
        raise RuntimeError(
            'the active runtime needs package repair; retry `daecore update` '
            'to prepare a separate runtime before changing packages'
        )
    _install_provider(plan, python_executable)
    verified, error = verify_runtime_provider(plan, python_executable=python_executable)
    if verified is False and restore_every_file(Path(python_executable).parent.parent):
        verified, error = verify_runtime_provider(plan, python_executable=python_executable)
    if isinstance(error, ProviderRefusal):
        raise ProviderRefused(plan, error)
    if not verified:
        raise RuntimeError(
            f"{plan.provider} did not pass the candidate execution check: "
            f"{error or 'unknown verification failure'}; the active runtime "
            f"is unchanged. Re-run `daecore setup --accelerator "
            f"{plan.provider_mode}`"
        )


def restore_every_file(runtime: Path) -> bool:
    """Put back the package files this release leaves out; True when ``runtime`` gained any."""
    from daecore.package_install import restore_unused_files

    try:
        restored = restore_unused_files(runtime)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        stderr_note(f'daecore: the package files left out of this runtime could not be put back: {exc}')
        return False
    if restored:
        stderr_note('daecore: put back the package files Daecore leaves out, in case this device needs one; '
                    'checking again')
    return restored


def _prefers_cuda(mode: str, gpu_detail: str | None) -> bool:
    """Whether this NVIDIA GPU would do more with CUDA than with ``mode``."""
    from daecore.inference.profile import (
        classify_gpu_vendor,
        cpu_kept_by_timing,
        load_speed_check,
        load_state,
        profile_for_mode,
    )

    if mode == "cuda" or classify_gpu_vendor(gpu_detail) != "nvidia":
        return False
    if any(placement.provider != "CUDAExecutionProvider" for placement in profile_for_mode("cuda").placements):
        return False
    # Under `auto`, the timing that kept the CPU says what to do.
    return mode != "cpu" or not cpu_kept_by_timing(load_state().record, load_speed_check())


def model_runtime_notice(mode: str, *, gpu_detail: str | None = None) -> str:
    """Describe release placements and the supported NVIDIA recommendation."""
    from daecore.inference.profile import ModelRole, profile_for_mode

    profile = profile_for_mode(mode)

    def label(role):
        provider = profile.placement(role).provider
        return provider_label(provider, mode=mode) if provider else "off"

    detail = f"Embedding: {label(ModelRole.CORPUS_EMBEDDING)}. Reranking: {label(ModelRole.RERANKING)}."
    if _prefers_cuda(mode, gpu_detail):
        detail += (
            " CUDA is recommended on this NVIDIA GPU: it also accelerates query embedding. "
            "Use `daecore setup --accelerator cuda`."
        )
    return detail


def _repair_step(plan: RuntimeInstallPlan | None, *, untimed: bool) -> str:
    from daecore.inference.profile import PROFILE_STATE_REPAIR

    if plan is not None:
        return format_runtime_install_hint(plan)
    return f"run `{ACCELERATOR_RECHECK_COMMAND if untimed else PROFILE_STATE_REPAIR}`"


def _mismatch_notice(status: AcceleratorStatus, plan: RuntimeInstallPlan, repair: str) -> str:
    """The installed runtime is not the one this device needs."""
    if not status.gpu_hardware_detected:
        shadowed = (
            f" ({status.shadowed_provider_package} is installed but its provider did not load)"
            if status.shadowed_provider_package
            else ""
        )
        return (
            f"The installed ONNX Runtime does not match the {plan.label} runtime this "
            f"machine needs{shadowed}; {repair}."
        )
    detail = f" ({status.gpu_hardware_detail})" if status.gpu_hardware_detail else ""
    current = (
        f" Current providers: {list(status.accelerated_providers)}."
        if status.accelerated_providers
        else ""
    )
    effect = "Indexing and reranking will use the CPU, which is much slower"
    return (
        f"GPU hardware detected{detail}, but the required {plan.label} "
        f"runtime is unavailable.{current} {effect}; {repair}."
    )


def _ready_notice(status: AcceleratorStatus) -> str | None:
    accelerated = status.accelerated_providers
    if not accelerated:
        return None
    labels = [provider_label(provider, platform=status.platform) for provider in accelerated]
    lead = 'CUDAExecutionProvider' if 'CUDAExecutionProvider' in accelerated else WEBGPU_PROVIDER
    mode = runtime_mode_for_provider(lead, platform=status.platform)
    notice = model_runtime_notice(mode, gpu_detail=status.gpu_hardware_detail)
    return f"GPU acceleration ready ({', '.join(labels)}). {notice}"


def accelerator_notice(status: AcceleratorStatus | None = None) -> str | None:
    """Short warning shown before long indexing work."""
    status = status or detect_accelerator_status()
    if discovery_unproven(status):
        return f"ONNX Runtime {status.import_error}, so acceleration is unverified for now."
    plan = choose_runtime_install(status)
    # An automatic GPU route setup has not timed gets no runtime of its own: the timing decides it.
    untimed = (resolution := _requested_resolution(status)) is not None and resolution.needs_timing
    if untimed and not (status.import_error or status.accelerated_providers):
        return ("Daecore has not yet timed this GPU against the CPU, so models run on the CPU; "
                f"run `{ACCELERATOR_RECHECK_COMMAND}`.")
    repair = _repair_step(plan, untimed=untimed)
    if status.import_error:
        return f"ONNX Runtime is not importable ({status.import_error}), so refresh will fail; {repair}."
    if "DmlExecutionProvider" in status.providers:
        return f"The installed ONNX Runtime offers DirectML, which is not supported; {repair}."
    return _ready_notice(status) if plan is None else _mismatch_notice(status, plan, repair)


__all__ = [
    "AcceleratorStatus",
    "available_provider_names",
    "RuntimeInstallPlan",
    "accelerated_provider_names",
    "accelerator_notice",
    "model_runtime_notice",
    "choose_runtime_install",
    "detect_accelerator_status",
    "ensure_runtime_provider",
    "format_runtime_install_hint",
    "restore_every_file",
    "runtime_install_plan",
    "ProviderRefusal",
    "ProviderRefused",
    "failure_cause",
    "verify_runtime_provider",
]
