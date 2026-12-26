"""Find, install and prove the ONNX Runtime provider of an installation.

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
from daecore.inference import onnx_runtime
from daecore.relay_support.diagnostics import stderr_note
from daecore.runtime_contracts import (
    WEBGPU_PROVIDER,
    RuntimeInstallPlan,
    provider_label,
    runtime_install_plan,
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
    providers = list(onnx_runtime.load().get_available_providers())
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
    except PackageDownloadError:
        raise  # A lost connection says all there is to say.
    except Exception as exc:
        raise RuntimeError(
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


__all__ = [
    "AcceleratorStatus",
    "available_provider_names",
    "RuntimeInstallPlan",
    "accelerated_provider_names",
    "detect_accelerator_status",
    "ensure_runtime_provider",
    "restore_every_file",
    "runtime_install_plan",
    "ProviderRefusal",
    "ProviderRefused",
    "failure_cause",
    "verify_runtime_provider",
]
