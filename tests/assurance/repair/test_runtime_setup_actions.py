"""Runtime and setup actions used by assurance repair recipes."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.assurance.repair.actions.contracts import RemediationContext  # noqa: E402
from daecore.assurance.repair.actions.runtime import _apply_gpu_runtime_plan  # noqa: E402
from daecore.assurance.repair.actions.setup import _remediate_setup_drift  # noqa: E402


class SetupDriftActionTests:
    def test_setup_drift_applies_only_safe_non_customized_setup_actions(
        self, monkeypatch, tmp_path,
    ):
        from daecore.setup import cli as setup_cli

        frozen_plan = object()
        applied = []
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.setup._resolve_setup_plan',
            lambda _ctx: frozen_plan,
        )
        monkeypatch.setattr(
            setup_cli,
            'apply_setup_plan',
            lambda plan: applied.append(plan) or 0,
        )

        outcome = _remediate_setup_drift(RemediationContext(project_root=tmp_path))

        assert outcome.status == 'fixed'
        assert outcome.detail == 'setup re-render succeeded'
        assert applied == [frozen_plan]

    def test_setup_drift_reports_nonzero_setup_exit(self, monkeypatch, tmp_path):
        from daecore.setup import cli as setup_cli

        frozen_plan = object()
        monkeypatch.setattr(
            'daecore.assurance.repair.actions.setup._resolve_setup_plan',
            lambda _ctx: frozen_plan,
        )
        monkeypatch.setattr(setup_cli, 'apply_setup_plan', lambda plan: 17)

        outcome = _remediate_setup_drift(RemediationContext(project_root=tmp_path))

        assert outcome.status == 'error'
        assert outcome.detail == 'setup re-render exited with code 17'


class GpuRuntimeActionTests:
    @staticmethod
    def _nvidia_cpu_status():
        from daecore.inference.accelerator import AcceleratorStatus

        return AcceleratorStatus(
            providers=('CPUExecutionProvider',),
            gpu_hardware_detected=True,
            gpu_hardware_detail='NVIDIA GeForce RTX 3060 Ti',
            platform='win32',
        )

    @staticmethod
    def _record_promotion(monkeypatch, *, returncode=0, raises=None):
        calls: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            calls.append(cmd)
            if raises is not None:
                raise raises

            class Result:
                pass

            Result.returncode = returncode
            return Result()

        monkeypatch.setattr(
            'daecore.assurance.repair.actions.runtime.subprocess.run', fake_run,
        )
        return calls

    @staticmethod
    def _cuda_plan():
        from daecore.inference.accelerator import runtime_install_plan

        return runtime_install_plan('cuda')

    def test_gpu_runtime_promotes_via_update_accelerator(
        self, monkeypatch, tmp_path,
    ):
        # The switch delegates to the promotion flow: side-by-side venv,
        # daemon stopped, provider verified, atomic flip. In-place pip
        # surgery on the live venv cannot succeed on Windows while the
        # daemon holds the ONNX DLLs, and a failed in-place switch left a
        # half-uninstalled runtime.
        status = self._nvidia_cpu_status()
        calls = self._record_promotion(monkeypatch, returncode=0)

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            self._cuda_plan(),
            status=status,
        )

        assert outcome.status == 'fixed'
        assert 'promotion' in outcome.detail
        (command,) = calls
        assert command[:3] == [sys.executable, '-m', 'daecore']
        assert command[-3:] == ['update', '--accelerator', 'cuda']

    def test_visible_provider_still_runs_the_fixed_runtime_gate(
        self, monkeypatch, tmp_path,
    ):
        from daecore.inference.accelerator import (
            AcceleratorStatus,
            runtime_install_plan,
        )

        status = AcceleratorStatus(
            providers=('DmlExecutionProvider', 'CPUExecutionProvider'),
            gpu_hardware_detected=True,
            gpu_hardware_detail='AMD Radeon RX 6800',
            platform='win32',
        )
        calls = self._record_promotion(monkeypatch, returncode=0)

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            runtime_install_plan('dml'),
            status=status,
        )

        assert outcome.status == 'fixed'
        assert calls[0][-3:] == ['update', '--accelerator', 'dml']

    def test_promotion_drift_exit_still_counts_as_switched(
        self, monkeypatch, tmp_path,
    ):
        # Exit 3 (DRIFT) means the promotion landed and a data migration
        # remains pending — the accelerator switch itself succeeded.
        status = self._nvidia_cpu_status()
        self._record_promotion(monkeypatch, returncode=3)

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            self._cuda_plan(),
            status=status,
        )

        assert outcome.status == 'fixed'

    def test_failed_promotion_reports_error_and_leaves_runtime_untouched(
        self, monkeypatch, tmp_path,
    ):
        status = self._nvidia_cpu_status()
        self._record_promotion(monkeypatch, returncode=1)

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            self._cuda_plan(),
            status=status,
        )

        assert outcome.status == 'error'
        assert 'exited 1' in outcome.detail

    def test_promotion_launch_failure_is_an_error(self, monkeypatch, tmp_path):
        status = self._nvidia_cpu_status()
        self._record_promotion(monkeypatch, raises=OSError('spawn failed'))

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            self._cuda_plan(),
            status=status,
        )

        assert outcome.status == 'error'
        assert 'failed to run' in outcome.detail

    def test_hardware_gone_at_apply_time_skips(self, monkeypatch, tmp_path):
        from daecore.inference.accelerator import (
            AcceleratorStatus,
            runtime_install_plan,
        )

        status = AcceleratorStatus(
            providers=('CPUExecutionProvider',),
            gpu_hardware_detected=False,
            gpu_hardware_detail=None,
            platform='win32',
        )
        plan = runtime_install_plan('cuda')

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            plan,
            status=status,
        )

        assert outcome.status == 'skipped'
        assert 'no longer applicable' in outcome.detail


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Run every test in this module under the registered doctor-fix
    capability; direct action calls reach guarded writers that
    refuse without an admitted operation."""
    yield
