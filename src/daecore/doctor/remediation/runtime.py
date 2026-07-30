"""Runtime-pointer repair and GPU-runtime install remediations."""

from __future__ import annotations

import os
import subprocess
import sys

from daecore.doctor.remediation._common import (
    RemediationContext,
    RemediationOutcome,
)
from daecore.inference.accelerator import format_runtime_install_hint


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
    """Replace CPU-only ONNX Runtime with the recommended GPU runtime.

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
    if status.accelerated_providers:
        return RemediationOutcome(
            status='noop',
            detail=f'accelerated provider already available: {list(status.accelerated_providers)}',
        )
    plan = _pkg.choose_runtime_install(status)
    if plan is None:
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
    if status.accelerated_providers:
        return RemediationOutcome(
            status='noop',
            detail=f'accelerated provider already available: {list(status.accelerated_providers)}',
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
    install_accel_cmd = [
        sys.executable,
        '-m',
        'pip',
        'install',
        plan.package,
    ]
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
            return RemediationOutcome(
                status='error',
                detail=(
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
            return RemediationOutcome(
                status='error',
                detail=(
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
        return RemediationOutcome(status='error', detail=f'pip runtime switch failed: {exc}')

    if install_accel.returncode != 0:
        return RemediationOutcome(
            status='error',
            detail=(
                f'pip install {plan.package} failed with code {install_accel.returncode}: '
                f'{(install_accel.stderr or install_accel.stdout).strip()[:500]}'
            ),
        )
    return RemediationOutcome(
        status='fixed',
        detail=(
            f'installed {plan.package}; set DAECORE_USE_GPU={plan.provider_mode} '
            'before the next cold refresh'
        ),
    )
