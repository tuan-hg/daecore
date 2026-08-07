"""cmd_doctor --fix orchestrator tests.

Validates the wiring layer that sits between the doctor checks and the
remediation dispatcher.  Skips end-to-end argparse round-tripping —
those would couple this suite to every cmd_doctor dependency; the
relevant invariants are observable at the function-level surface.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import WorkspaceTarget  # noqa: E402
from daecore.doctor.checks import run_fix as _doctor_run_fix  # noqa: E402
from daecore.doctor.remediation import (  # noqa: E402
    REMEDIATION_REGISTRY,
    RemediationEntry,
    RemediationOutcome,
    SafetyTier,
)
from daecore.doctor.signals import DoctorFinding  # noqa: E402


class DoctorFixOrchestratorTests:
    def test_fix_orchestrator_has_no_unreachable_json_mode(self):
        assert 'emit_json' not in inspect.signature(_doctor_run_fix).parameters

    def test_all_ok_returns_zero(self, capsys, tmp_path):
        checks = [
            DoctorFinding('python', 'OK', '3.12.5'),
            DoctorFinding('schema', 'OK', 'v8 (4250 chunks)'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=True,
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert 'all fixable findings resolved' in captured.out

    def test_warn_with_auto_tier_fix_succeeds_in_dry_run(self, capsys, tmp_path):
        checks = [
            DoctorFinding('setup-split-scope', 'WARN', 'stale ref in stop-chain.js'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=True,
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert 'setup-split-scope' in out
        assert '(auto) would fix' in out
        assert '(auto) fixed' not in out
        assert 'dry-run' in out

    def test_warn_with_prompt_tier_dry_run_needs_no_yes(self, capsys, tmp_path):
        checks = [
            DoctorFinding('reranker', 'WARN', 'HF cache miss'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=True,
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert '(prompt) would fix' in out
        assert '(prompt) fixed' not in out
        assert 'dry-run' in out

    def test_prompt_interactive_yes_and_flag_yes_apply_the_same_repair(
        self, capsys, tmp_path, monkeypatch,
    ):
        calls = []

        def repair(ctx):
            calls.append((ctx.project_root, ctx.yes, ctx.dry_run))
            return RemediationOutcome(status='fixed', detail='repaired')

        monkeypatch.setitem(
            REMEDIATION_REGISTRY,
            '__prompt_parity__',
            RemediationEntry(
                tier=SafetyTier.PROMPT,
                fn=repair,
                description='Apply the test repair.',
            ),
        )
        monkeypatch.setattr(
            'daecore.cli.approval.sys.stdin',
            SimpleNamespace(isatty=lambda: True),
        )
        monkeypatch.setattr('builtins.input', lambda: 'y')
        checks = [DoctorFinding('__prompt_parity__', 'WARN', 'needs repair')]

        interactive_rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=False,
        )
        yes_rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=True,
            dry_run=False,
        )

        assert interactive_rc == yes_rc == 0
        assert calls == [(tmp_path, True, False), (tmp_path, True, False)]
        assert capsys.readouterr().out.count('repaired') == 2

    def test_prompt_interactive_decline_never_calls_repair(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setitem(
            REMEDIATION_REGISTRY,
            '__prompt_decline__',
            RemediationEntry(
                tier=SafetyTier.PROMPT,
                fn=lambda _ctx: (_ for _ in ()).throw(
                    AssertionError('declined PROMPT repair must not run'),
                ),
                description='Apply the test repair.',
            ),
        )
        monkeypatch.setattr(
            'daecore.cli.approval.sys.stdin',
            SimpleNamespace(isatty=lambda: True),
        )
        monkeypatch.setattr('builtins.input', lambda: 'n')

        rc = _doctor_run_fix(
            checks=[DoctorFinding('__prompt_decline__', 'WARN', 'needs repair')],
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=False,
        )

        assert rc == 1

    def test_prompt_approval_applies_frozen_callable_after_registry_change(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.approval import ApprovalDecision, ApprovalStatus

        calls = []

        def approved_repair(_ctx):
            calls.append('approved')
            return RemediationOutcome('fixed', 'original callable')

        monkeypatch.setitem(
            REMEDIATION_REGISTRY,
            '__prompt_frozen__',
            RemediationEntry(
                tier=SafetyTier.PROMPT,
                fn=approved_repair,
                description='Apply the frozen repair.',
            ),
        )

        def approve(**_kwargs):
            monkeypatch.setitem(
                REMEDIATION_REGISTRY,
                '__prompt_frozen__',
                RemediationEntry(
                    tier=SafetyTier.PROMPT,
                    fn=lambda _ctx: (_ for _ in ()).throw(
                        AssertionError('approval must not redispatch through the registry'),
                    ),
                    description='Different repair.',
                ),
            )
            return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

        monkeypatch.setattr('daecore.cli.approval.approve_binary', approve)

        rc = _doctor_run_fix(
            checks=[DoctorFinding('__prompt_frozen__', 'WARN', 'needs repair')],
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=False,
        )

        assert rc == 0
        assert calls == ['approved']

    def test_gpu_prompt_applies_preselected_runtime_plan(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.approval import ApprovalDecision, ApprovalStatus
        from daecore.doctor import remediation

        accelerator = SimpleNamespace(
            accelerated_providers=(),
            gpu_hardware_detected=True,
        )
        runtime_plan = SimpleNamespace(
            package='onnxruntime-directml',
            provider_mode='dml',
        )
        monkeypatch.setattr(remediation, 'detect_accelerator_status', lambda: accelerator)
        monkeypatch.setattr(remediation, 'choose_runtime_install', lambda _status: runtime_plan)
        applied = []
        monkeypatch.setattr(
            remediation,
            '_apply_gpu_runtime_plan',
            lambda _ctx, plan, *, status: (
                applied.append((plan, status))
                or RemediationOutcome('fixed', 'GPU runtime applied')
            ),
        )

        def approve(**_kwargs):
            monkeypatch.setattr(
                remediation,
                'choose_runtime_install',
                lambda _status: (_ for _ in ()).throw(
                    AssertionError('GPU provider selection reran after approval'),
                ),
            )
            return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

        monkeypatch.setattr('daecore.cli.approval.approve_binary', approve)

        rc = _doctor_run_fix(
            checks=[DoctorFinding('gpu', 'WARN', 'CPU-only runtime')],
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=False,
        )

        assert rc == 0
        assert applied == [(runtime_plan, accelerator)]

    def test_warn_with_unfixable_tier_marks_unresolved(self, capsys, tmp_path):
        checks = [
            DoctorFinding('live-reindex', 'WARN', 'watchdog not installed'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=True,
        )
        assert rc == 1
        out = capsys.readouterr().out
        # Unfixable rows collapse into the compact manual-actions section:
        # one section line with the count, one line per finding naming the
        # converging action without the repeated "--fix cannot resolve" prose.
        assert '1 manual action(s)' in out
        assert 'live-reindex' in out
        assert '--fix cannot resolve automatically' not in out

    def test_mixed_auto_and_prompt_dry_run_reports_plan_without_approval(
        self, capsys, tmp_path,
    ):
        checks = [
            DoctorFinding('setup-split-scope', 'WARN', 'stale'),
            DoctorFinding('reranker', 'WARN', 'HF cache miss'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=True,
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert '(auto) would fix' in out
        assert '(prompt) would fix' in out
        assert '(auto) fixed' not in out
        assert '(prompt) fixed' not in out
        assert 'dry-run' in out


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Run every test in this module under the registered doctor-fix
    capability; direct check/remediation calls reach guarded writers that
    refuse without an admitted operation."""
    yield
