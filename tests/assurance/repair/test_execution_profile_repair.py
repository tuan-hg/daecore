"""Execution-profile repair may promote or intentionally demote a runtime."""
import sys
from types import SimpleNamespace

from daecore.assurance.repair.actions.contracts import RemediationContext
from daecore.assurance.repair.actions.runtime import _apply_gpu_runtime_plan
from daecore.inference.accelerator import AcceleratorStatus, runtime_install_plan


def test_cpu_profile_repair_does_not_require_gpu_hardware(
    monkeypatch, tmp_path, doctor_fix_authority,
):
    status = AcceleratorStatus(
        providers=('DmlExecutionProvider', 'CPUExecutionProvider'),
        gpu_hardware_detected=False,
        gpu_hardware_detail=None,
        platform='win32',
    )
    calls = []
    monkeypatch.setattr(
        'daecore.assurance.repair.actions.runtime.subprocess.run',
        lambda command, **_kwargs: calls.append(command)
        or SimpleNamespace(returncode=0),
    )

    outcome = _apply_gpu_runtime_plan(
        RemediationContext(project_root=tmp_path, yes=True),
        runtime_install_plan('cpu'),
        status=status,
    )

    assert outcome.status == 'fixed'
    assert calls == [[
        sys.executable, '-m', 'daecore.cli', 'update', '--accelerator', 'cpu',
    ]]
