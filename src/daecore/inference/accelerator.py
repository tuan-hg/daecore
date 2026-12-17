"""Accelerator runtime detection and operator guidance.

ONNX Runtime CPU and CUDA wheels expose the same
``onnxruntime`` import package. That makes GPU acceleration a runtime
environment concern, not a normal Python dependency toggle: installing
``fastembed`` pulls the CPU wheel, while accelerated wheels must be
installed deliberately and last. This module centralises the detection and
human-facing remediation text so doctor, install, and refresh do not drift.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, runtime_use
from daecore._exclusive_lock import LockFault
from daecore.inference import hardware as _hardware
from daecore.relay_support.diagnostics import stderr_note
from daecore.runtime_contracts import (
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
    # An installed accelerated distribution whose provider did not load —
    # populated by `detect_accelerator_status` (see
    # `_detect_shadowed_provider_package`); None when nothing is shadowed.
    # A plain field, not a live probe, so synthetic statuses in tests stay
    # independent of the host environment's installed packages.
    shadowed_provider_package: str | None = None
    gpu_driver: str | None = None

    @property
    def accelerated_providers(self) -> tuple[str, ...]:
        # Whitelist the providers that actually run local GPU/NPU compute.
        # ONNX Runtime >=1.20 ships non-compute stubs (e.g.
        # AzureExecutionProvider, a cloud endpoint client) in the default
        # provider list; counting "anything != CPU" mislabels those as GPU
        # acceleration, which both prints a false "GPU ready" notice AND makes
        # `choose_runtime_install` skip the real CUDA or Vulkan install.
        return tuple(p for p in self.providers if p in _ACCELERATED_PROVIDERS)

# Subprocess-probe memo: a doctor pass asks for the provider list from
# several checks, and each cold probe spawns an interpreter that imports
# onnxruntime (seconds on Windows). Providers reflect on-disk install state,
# which only a pip runtime switch changes — and that takes far longer than
# this TTL, so a within-pass memo cannot mask a completed switch.
_PROVIDERS_MEMO_TTL_SEC = 30.0
_providers_memo: tuple[float, tuple[tuple[str, ...], str | None]] | None = None


def _onnx_providers() -> tuple[tuple[str, ...], str | None]:
    """Provider list of the INSTALLED onnxruntime, probed in a subprocess.

    Importing onnxruntime here would load its DLLs into this process, and on
    Windows loaded DLLs cannot be replaced — the GPU remediation would then
    be defeated by its own detection. The subprocess also reports the
    on-disk state (what the next cold process gets), which is the question
    detection actually answers. Falls back to an in-process read only when
    the module is already loaded anyway or the probe itself fails.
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
    """An installed accelerated distribution whose provider did not load.

    `onnxruntime` and `onnxruntime-gpu` own the same `onnxruntime` import
    namespace — whichever distribution was installed LAST wins, so a plain
    `onnxruntime` pulled in by a later dependency bump silently shadows an
    installed CUDA build and drops the runtime to CPU. Naming the shadowed
    package turns doctor's generic "CPU-only" warning into the exact broken
    state and repair.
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
    """Whitelist filter: the providers that run local GPU/NPU compute.

    The one shared classification of "accelerated" — ONNX Runtime >= 1.20
    ships non-compute stubs (AzureExecutionProvider is a cloud endpoint
    client) in the default provider list, so anything counting
    "provider != CPU" mislabels those as GPU acceleration.
    """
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
        # Without a record the mode a healthy accelerated runtime already
        # realizes is adopted — the same rule the updater applies — so an
        # installed Vulkan runtime on NVIDIA hardware is preserved.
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


def choose_runtime_install(status: AcceleratorStatus) -> RuntimeInstallPlan | None:
    """Return the runtime plan selected by the execution-profile authority.

    An automatic route setup has still to time needs no runtime yet: the timing decides.
    """
    resolution = _requested_resolution(status)
    if resolution is None or resolution.needs_timing:
        return None
    providers = tuple(status.providers)
    plan = runtime_install_plan(resolution.profile.mode)
    if (
        status.import_error is None
        and status.shadowed_provider_package is None
        # A runtime offering DirectML needs the repair whatever else it offers.
        and "DmlExecutionProvider" not in providers
        and _realized_provider(providers) == plan.provider
    ):
        return None
    return plan


def format_runtime_install_hint(plan: RuntimeInstallPlan | None) -> str:
    """Render the one supported ONNX Runtime provider switch."""

    if plan is None:
        return "No accelerated ONNX Runtime install plan is available for this machine."
    return f"run `daecore setup --accelerator {plan.provider_mode}`"


def verify_runtime_provider(
    plan: RuntimeInstallPlan,
    *,
    python_executable: str | None = None,
) -> tuple[bool | None, str]:
    """Prove the fixed runtime can create a provider-only session and execute.

    Runs in a fresh subprocess of ``python_executable`` (default: this
    interpreter) so the probe sees the on-disk install state, not this
    process's already-loaded DLLs. CUDA preloads the NVIDIA wheel DLL
    directories first — the same step serving performs — so a green verdict
    here matches what a daemon in that environment will actually realize.

    ``None`` means the probe ran out of time: the route is unproven, not
    failed. Callers that only need a proven route treat it as ``False``.
    """
    expected_distributions = {}
    for requirement in plan.install_requirements:
        package_spec, version = requirement.rsplit("==", 1)
        expected_distributions[package_spec.split("[", 1)[0]] = version
    script = "\n".join((
        "import contextlib",
        "import importlib.metadata as metadata",
        "import sys",
        "import numpy as np",
        "import onnxruntime as ort",
        "from daecore.inference import accelerator as runtime_accelerator",
        "from daecore.inference import providers as runtime_providers",
        "from daecore.inference.execution import MODEL_SCHEDULER",
        "from daecore.inference.failures import AcceleratorError",
        "from daecore.inference.memory_budget import ModelMemory",
        "from onnxruntime.datasets import get_example",
        f"target_provider = {plan.provider!r}",
        f"expected_runtime_version = {plan.runtime_version!r}",
        f"expected_distributions = {expected_distributions!r}",
        "assert ort.__version__ == expected_runtime_version, (",
        "    ort.__version__, expected_runtime_version)",
        "for package, expected in expected_distributions.items():",
        "    actual = metadata.version(package)",
        "    assert actual == expected, (package, actual, expected)",
        "discover = getattr(runtime_accelerator, 'available_provider_names', None)",
        "arguments = getattr(runtime_providers, 'session_arguments', None)",
        "assert callable(discover) and callable(arguments), 'Incomplete provider helpers'",
        "available = discover()",
        "assert 'DmlExecutionProvider' not in available, 'DirectML runtimes are not supported'",
        "selected = next((provider for provider in (",
        f"    'CUDAExecutionProvider', {WEBGPU_PROVIDER!r}, 'CPUExecutionProvider'",
        ") if provider in available), None)",
        "assert selected == target_provider, (available, target_provider)",
        "from daecore.runtime_contracts import runtime_mode_for_provider",
        f"assert runtime_mode_for_provider(selected) == {plan.provider_mode!r}, 'Native backend mismatch'",
        "preload = getattr(ort, 'preload_dlls', None)",
        "if target_provider == 'CUDAExecutionProvider' and callable(preload):",
        "    shown = getattr(runtime_providers, 'cuda_preload_output', lambda: contextlib.redirect_stdout(sys.stderr))",
        "    with shown():",
        "        preload(directory='')",
        "options = ort.SessionOptions()",
        # The runtime's session_arguments turns CPU fallback off for a WebGPU route itself; ONNX Runtime
        # warns when a key is set twice.
        "if target_provider == 'CUDAExecutionProvider':",
        "    options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')",
        "session_kwargs = arguments([target_provider], options=options)",
        # A GPU provider that will not build or run the graph exits 3, apart from every other failure: a typed
        # accelerator failure other than the provider's own, memory, the model queue, a deadline or a file stays
        # an ordinary failure, worth trying again. The rule is speed_check.provider_refused, written out here
        # because this script runs in the runtime it checks, which may hold another release.
        "def refused(exc):",
        "    cause, seen = exc, set()",
        "    while cause is not None and id(cause) not in seen:",
        "        if isinstance(cause, OSError):",
        "            return False",
        "        seen.add(id(cause))",
        "        cause = cause.__cause__",
        "    if isinstance(exc, AcceleratorError) or getattr(exc, 'fault_kind', None) in ('capacity', 'queue'):",
        "        return getattr(exc, 'code', None) == 'gpu_provider_failed'",
        "    return True",
        "def native(step):",
        "    try:",
        "        return step()",
        "    except Exception as exc:",
        "        if target_provider == 'CPUExecutionProvider' or not refused(exc):",
        "            raise",
        "        import traceback",
        "        traceback.print_exc()",
        f"        raise SystemExit({_REFUSED_EXIT})",
        "with MODEL_SCHEDULER.hold(provider=target_provider, operation='runtime verification'):",
        "    memory = ModelMemory(target_provider, get_example('sigmoid.onnx'))",
        "    def build():",
        "        with memory.construction():",
        "            return ort.InferenceSession(get_example('sigmoid.onnx'), **session_kwargs)",
        "    session = native(build)",
        "    providers = session.get_providers()",
        "    assert providers and providers[0] == target_provider, providers",
        "    input_name = session.get_inputs()[0].name",
        "    def execute():",
        "        with memory.batch(None, {}):",
        "            return session.run(None, {input_name: np.zeros((3, 4, 5), dtype=np.float32)})",
        "    outputs = native(execute)",
        "    assert outputs and np.isfinite(outputs[0]).all()",
        "    del session",
        "    memory.released()",
    ))
    try:
        from daecore.inference.probe import run_python_probe

        verified = run_python_probe(script, python=python_executable)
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


# The provider check's exit status when the device or its driver would not build or run the graph.
_REFUSED_EXIT = 3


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


def ensure_runtime_provider(
    plan: RuntimeInstallPlan,
    *,
    python_executable: str,
    install: Callable[[str], int | None] | None = None,
    allow_install: bool = True,
) -> None:
    """Install and prove ``plan`` in a candidate before it may be promoted."""

    verified, _ = verify_runtime_provider(
        plan,
        python_executable=python_executable,
    )
    if verified:
        return
    if not allow_install:
        raise RuntimeError(
            'the active runtime needs package repair; retry `daecore update` '
            'to prepare a separate runtime before changing packages'
        )

    from daecore.package_install import PackageDownloadError, install_overlay

    try:
        if install is None:
            install_overlay(python_executable, plan.provider_mode, timeout=900)
        else:
            for requirement in plan.install_requirements:
                result = install(requirement)
                if result not in (None, 0):
                    raise RuntimeError(f"{requirement} install exited {result}")
    except Exception as exc:
        failure = PackageDownloadError if isinstance(exc, PackageDownloadError) else RuntimeError
        raise failure(
            f"could not install the fixed {plan.label} runtime: {exc}; "
            f"the active runtime is unchanged. Re-run "
            f"`daecore setup --accelerator {plan.provider_mode}`"
        ) from exc

    verified, error = verify_runtime_provider(
        plan,
        python_executable=python_executable,
    )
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


def model_runtime_notice(mode: str, *, gpu_detail: str | None = None) -> str:
    """Describe release placements and the supported NVIDIA recommendation."""
    from daecore.classifier.installation import installed
    from daecore.inference.profile import (
        ModelRole,
        classify_gpu_vendor,
        cpu_kept_by_timing,
        load_speed_check,
        load_state,
        profile_for_mode,
    )

    profile = profile_for_mode(mode)

    def label(role):
        provider = profile.placement(role).provider
        return provider_label(provider, mode=mode) if provider else "off"

    detail = f"Embedding: {label(ModelRole.CORPUS_EMBEDDING)}. "
    if installed():
        detail += f"Classification: {label(ModelRole.BULK_CLASSIFICATION)}. "
    detail += f"Reranking: {label(ModelRole.RERANKING)}."
    cuda = profile_for_mode("cuda")
    if (mode != "cuda" and classify_gpu_vendor(gpu_detail) == "nvidia"
            and all(p.provider == "CUDAExecutionProvider" for p in cuda.placements)
            # Under `auto`, the timing that kept the CPU says what to do.
            and not (mode == "cpu" and cpu_kept_by_timing(load_state().record, load_speed_check()))):
        detail += (
            " CUDA is recommended on this NVIDIA GPU: it also accelerates query embedding. "
            "Use `daecore setup --accelerator cuda`."
        )
    return detail


def accelerator_notice(status: AcceleratorStatus | None = None) -> str | None:
    """Short warning shown before long indexing work."""

    from daecore.inference.profile import PROFILE_STATE_REPAIR

    status = status or detect_accelerator_status()
    if discovery_unproven(status):
        return f"ONNX Runtime {status.import_error}, so acceleration is unverified for now."
    from daecore.runtime_contracts import ACCELERATOR_RECHECK_COMMAND

    plan = choose_runtime_install(status)
    # An automatic GPU route setup has not timed gets no runtime of its own: the timing decides it.
    untimed = (resolution := _requested_resolution(status)) is not None and resolution.needs_timing
    if untimed and not status.import_error and not status.accelerated_providers:
        return ("Daecore has not yet timed this GPU against the CPU, so models run on the CPU; "
                f"run `{ACCELERATOR_RECHECK_COMMAND}`.")
    repair = (
        format_runtime_install_hint(plan) if plan is not None
        else f"run `{ACCELERATOR_RECHECK_COMMAND}`" if untimed
        else f"run `{PROFILE_STATE_REPAIR}`"
    )
    if status.import_error:
        return f"ONNX Runtime is not importable ({status.import_error}), so refresh will fail; {repair}."
    if "DmlExecutionProvider" in status.providers:
        return f"The installed ONNX Runtime offers DirectML, which is not supported; {repair}."
    if plan is not None and not status.gpu_hardware_detected:
        shadowed = (
            f" ({status.shadowed_provider_package} is installed but its provider did not load)"
            if status.shadowed_provider_package
            else ""
        )
        return (
            f"The installed ONNX Runtime does not match the {plan.label} runtime this "
            f"machine needs{shadowed}; {repair}."
        )
    if plan is not None:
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
    if status.accelerated_providers:
        labels = [
            provider_label(provider, platform=status.platform)
            for provider in status.accelerated_providers
        ]
        ready = f"GPU acceleration ready ({', '.join(labels)})"
        lead = ('CUDAExecutionProvider' if 'CUDAExecutionProvider' in status.accelerated_providers
                else WEBGPU_PROVIDER)
        mode = runtime_mode_for_provider(lead, platform=status.platform)
        return f"{ready}. {model_runtime_notice(mode, gpu_detail=status.gpu_hardware_detail)}"
    return None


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
