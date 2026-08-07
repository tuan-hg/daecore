"""Runtime-pointer repair and GPU-runtime install remediations."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib import metadata as importlib_metadata

from daecore.doctor.remediation._common import (
    RemediationContext,
    RemediationOutcome,
)
from daecore.inference.accelerator import format_runtime_install_hint

_PROVIDER_DISTRIBUTIONS = {
    'CUDAExecutionProvider': ('onnxruntime-gpu', 'CUDA'),
    'DmlExecutionProvider': ('onnxruntime-directml', 'DirectML'),
}


def _runtime_restore_requirements(status, target_provider: str | None):
    """Capture the active runtime distribution before replacement."""
    requirements = []
    labels = []
    providers = []
    for provider in status.accelerated_providers:
        if provider == target_provider or provider not in _PROVIDER_DISTRIBUTIONS:
            continue
        package, label = _PROVIDER_DISTRIBUTIONS[provider]
        try:
            requirement = f'{package}=={importlib_metadata.version(package)}'
        except importlib_metadata.PackageNotFoundError:
            requirement = package
        requirements.append(requirement)
        labels.append(label)
        providers.append(provider)
    if not requirements and 'CPUExecutionProvider' in status.providers:
        try:
            requirement = (
                f'onnxruntime=={importlib_metadata.version("onnxruntime")}'
            )
        except importlib_metadata.PackageNotFoundError:
            requirement = 'onnxruntime'
        requirements.append(requirement)
        labels.append('CPU')
        providers.append('CPUExecutionProvider')
    return tuple(requirements), tuple(labels), tuple(providers)


def _restore_runtime(requirements, providers) -> tuple[bool, str]:
    if not requirements:
        return False, ''
    cleanup_command = [
        sys.executable,
        '-m',
        'pip',
        'uninstall',
        '-y',
        'onnxruntime-directml',
        'onnxruntime-gpu',
    ]
    restore_command = [
        sys.executable,
        '-m',
        'pip',
        'install',
        '--force-reinstall',
        *requirements,
    ]
    try:
        cleaned = subprocess.run(
            cleanup_command,
            capture_output=True,
            text=True,
            timeout=120.0,
            check=False,
        )
        if cleaned.returncode != 0:
            return False, (cleaned.stderr or cleaned.stdout).strip()[:500]
        restored = subprocess.run(
            restore_command,
            capture_output=True,
            text=True,
            timeout=300.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if restored.returncode != 0:
        return False, (restored.stderr or restored.stdout).strip()[:500]
    for provider in providers:
        verified, verify_error = _verify_runtime_provider(provider)
        if not verified:
            return False, f'{provider} verification failed: {verify_error}'
    return True, ''


def _verify_runtime_provider(target_provider: str) -> tuple[bool, str]:
    """Prove the provider can create a session and execute a graph."""
    script = '\n'.join((
        'import contextlib',
        'import sys',
        'import numpy as np',
        'import onnxruntime as ort',
        'from onnxruntime.datasets import get_example',
        f'target_provider = {target_provider!r}',
        "preload = getattr(ort, 'preload_dlls', None)",
        "if target_provider == 'CUDAExecutionProvider' and callable(preload):",
        '    with contextlib.redirect_stdout(sys.stderr):',
        "        preload(directory='')",
        'options = ort.SessionOptions()',
        "if target_provider != 'CPUExecutionProvider':",
        "    options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')",
        'session = ort.InferenceSession(',
        "    get_example('sigmoid.onnx'),",
        '    sess_options=options,',
        '    providers=[target_provider],',
        ')',
        'providers = session.get_providers()',
        'assert providers and providers[0] == target_provider, providers',
        "input_name = session.get_inputs()[0].name",
        'outputs = session.run(',
        '    None,',
        '    {input_name: np.zeros((3, 4, 5), dtype=np.float32)},',
        ')',
        'assert outputs and np.isfinite(outputs[0]).all()',
    ))
    try:
        verified = subprocess.run(
            [sys.executable, '-c', script],
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if verified.returncode == 0:
        return True, ''
    return False, (verified.stderr or verified.stdout).strip()[:500]


def _remediate_repair_runtime_current(ctx: RemediationContext) -> RemediationOutcome:
    """Repoint ``runtime/current`` to the newest valid ``daecore-*/`` target.

    Idempotent: running against a healthy state is a no-op (the check
    only surfaces this finding when the pointer's target is missing).
    Falls back to ``skipped`` when no repair candidate exists — the
    operator must reinstall.
    """
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would repoint runtime/current to newest valid target',
        )
    from daecore.daemon import runtime
    target = runtime.find_repair_target()
    if target is None:
        return RemediationOutcome(
            status='skipped',
            detail='no valid runtime/daecore-*/ target found; reinstall required',
        )
    try:
        runtime.flip_to(target)
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(
            status='error',
            detail=f'flip_to failed: {type(exc).__name__}: {exc}',
        )
    return RemediationOutcome(
        status='fixed',
        detail=f'repointed runtime/current → {target}',
    )


def _remediate_gpu_runtime(ctx: RemediationContext) -> RemediationOutcome:
    """Install the recommended GPU ONNX Runtime, replacing the current one
    (CPU, or DirectML on NVIDIA hardware where the reranker needs CUDA).

    This is PROMPT-tier because it mutates the active Python environment
    and may require network access. The command deliberately installs the
    ONNX Runtime provider package directly rather than re-installing
    ``daecore[gpu-*]``: ``fastembed`` depends on the CPU package name
    (``onnxruntime``), while accelerated runtime wheels share the same
    import namespace under different distribution names.
    """
    # Accelerator probes and the apply boundary resolve through the
    # remediation package at call time; tests patch
    # `remediation.detect_accelerator_status` / `choose_runtime_install` /
    # `_apply_gpu_runtime_plan`.
    from daecore.doctor import remediation as _pkg

    status = _pkg.detect_accelerator_status()
    plan = _pkg.choose_runtime_install(status)
    if plan is None:
        if status.accelerated_providers:
            return RemediationOutcome(
                status='noop',
                detail=(
                    'accelerated provider already available: '
                    f'{list(status.accelerated_providers)}'
                ),
            )
        return RemediationOutcome(
            status='skipped',
            detail='no compatible GPU runtime plan detected for this machine',
        )
    return _pkg._apply_gpu_runtime_plan(ctx, plan, status=status)


def _apply_gpu_runtime_plan(
    ctx: RemediationContext,
    plan,
    *,
    status=None,
) -> RemediationOutcome:
    """Apply one already-selected provider plan after applicability revalidation.

    This boundary deliberately never calls ``choose_runtime_install``. Composite
    callers such as ``install`` can therefore approve a concrete package and
    consume that same object without a second material selection during apply.
    """
    from daecore.doctor import remediation as _pkg

    status = status or _pkg.detect_accelerator_status()
    target_provider = {
        'cuda': 'CUDAExecutionProvider',
        'dml': 'DmlExecutionProvider',
    }.get(getattr(plan, 'provider_mode', None))
    if target_provider in status.accelerated_providers:
        return RemediationOutcome(
            status='noop',
            detail=f'{target_provider} is already available',
        )
    if not status.gpu_hardware_detected:
        return RemediationOutcome(
            status='skipped',
            detail='the approved GPU runtime is no longer applicable on this machine',
        )
    allowed = {
        ('onnxruntime-directml', 'dml'),
        ('onnxruntime-gpu', 'cuda'),
    }
    if (getattr(plan, 'package', None), getattr(plan, 'provider_mode', None)) not in allowed:
        return RemediationOutcome(
            status='error',
            detail='the approved GPU runtime plan is not a supported provider package',
        )
    hint = format_runtime_install_hint(plan, python_executable=sys.executable)
    if ctx.dry_run:
        return RemediationOutcome(status='fixed', detail=f'dry-run: would run {hint}')

    if os.name == 'nt' and 'onnxruntime' in sys.modules:
        # Loaded DLLs cannot be replaced on Windows; a force-reinstall here
        # would fail with a permission error after downloading the wheel.
        return RemediationOutcome(
            status='error',
            detail=(
                'onnxruntime is already loaded in this process; the runtime '
                'switch must happen before any model loads. Rerun from a '
                f'fresh process: {hint}'
            ),
        )

    remove_accel_cmd = [
        sys.executable,
        '-m',
        'pip',
        'uninstall',
        '-y',
        'onnxruntime-directml',
        'onnxruntime-gpu',
    ]
    ensure_metadata_cmd = [sys.executable, '-m', 'pip', 'install', 'onnxruntime']
    install_requirement = getattr(
        plan,
        'install_requirement',
        getattr(plan, 'package', ''),
    )
    install_accel_cmd = [
        sys.executable,
        '-m',
        'pip',
        'install',
        install_requirement,
    ]
    (
        restore_requirements,
        restore_labels,
        restore_providers,
    ) = _runtime_restore_requirements(status, target_provider)

    def failed(detail: str) -> RemediationOutcome:
        if not restore_requirements:
            return RemediationOutcome(status='error', detail=detail)
        restored, restore_error = _restore_runtime(
            restore_requirements,
            restore_providers,
        )
        if restored:
            labels = '/'.join(restore_labels)
            return RemediationOutcome(
                status='error',
                detail=f'{detail}; previous {labels} runtime restored',
            )
        return RemediationOutcome(
            status='error',
            detail=(
                f'{detail}; automatic runtime rollback failed: {restore_error}'
            ),
        )
    try:
        remove_accel = subprocess.run(
            remove_accel_cmd,
            capture_output=True,
            text=True,
            timeout=120.0,
            check=False,
        )
        # Modern pip returns 0 when packages are absent, but older pip
        # behaviour has varied. Treat a non-zero exit as a real blocker.
        if remove_accel.returncode != 0:
            return failed(
                (
                    f'pip uninstall accelerated runtimes failed with code '
                    f'{remove_accel.returncode}: '
                    f'{(remove_accel.stderr or remove_accel.stdout).strip()[:500]}'
                ),
            )
        ensure_metadata = subprocess.run(
            ensure_metadata_cmd,
            capture_output=True,
            text=True,
            timeout=300.0,
            check=False,
        )
        if ensure_metadata.returncode != 0:
            return failed(
                (
                    f'pip install onnxruntime failed with code '
                    f'{ensure_metadata.returncode}: '
                    f'{(ensure_metadata.stderr or ensure_metadata.stdout).strip()[:500]}'
                ),
            )
        install_accel = subprocess.run(
            install_accel_cmd,
            capture_output=True,
            text=True,
            timeout=300.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return failed(f'pip runtime switch failed: {exc}')

    if install_accel.returncode != 0:
        return failed(
            (
                f'pip install {install_requirement} failed with code {install_accel.returncode}: '
                f'{(install_accel.stderr or install_accel.stdout).strip()[:500]}'
            ),
        )
    verified, verify_error = _verify_runtime_provider(target_provider)
    if not verified:
        return failed(
            f'{target_provider} verification failed after install: {verify_error}'
        )
    return RemediationOutcome(
        status='fixed',
        detail=(
            f'installed {install_requirement}; set DAECORE_USE_GPU={plan.provider_mode} '
            'before the next cold refresh'
        ),
    )
