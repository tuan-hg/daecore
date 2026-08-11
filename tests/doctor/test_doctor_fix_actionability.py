"""Doctor fix actionability and duplicate-manual-action contracts."""
from dataclasses import replace
from pathlib import Path

import pytest

from daecore.doctor.checks import WorkspaceTarget
from daecore.doctor.checks import run_fix as _doctor_run_fix
from daecore.doctor.signals import DoctorFinding


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    return home


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    yield


class DoctorFixActionabilityTests:
    def test_host_templates_arm_payload_resolves_the_tier(self, tmp_path):
        from daecore.doctor.remediation import (
            RemediationContext,
            SafetyTier,
            resolve_remediation,
        )

        ctx = RemediationContext(project_root=tmp_path, dry_run=True)
        auto = resolve_remediation(
            'host-templates', 'WARN', ctx=ctx,
            payload={'arms': ['sentinel-orphans', 'split-scope']},
        )
        assert auto.entry.tier == SafetyTier.AUTO
        assert auto.execution_key == f'host-templates@{tmp_path}'
        prompt = resolve_remediation(
            'host-templates', 'WARN', ctx=ctx,
            payload={'arms': ['sentinel-orphans', 'template-drift']},
        )
        assert prompt.entry.tier == SafetyTier.PROMPT
        bare = resolve_remediation('host-templates', 'WARN', ctx=ctx)
        assert bare.entry.tier == SafetyTier.PROMPT

    def test_host_templates_auto_arms_run_in_dry_run(
        self, tmp_path, fake_home,
    ):
        from daecore.doctor.remediation import (
            RemediationContext,
            SafetyTier,
            apply_resolved_remediation,
            resolve_remediation,
        )

        ctx = RemediationContext(project_root=tmp_path, dry_run=True)
        plan = resolve_remediation(
            'host-templates', 'WARN', ctx=ctx,
            payload={'arms': ['split-scope']},
        )
        assert plan.entry.tier == SafetyTier.AUTO
        outcome = apply_resolved_remediation(plan, ctx=ctx)
        assert outcome.status == 'fixed'
        assert 'dry-run' in outcome.detail
        assert '--migrate' not in outcome.detail

    def test_mcp_json_repair_runs_only_after_explicit_yes(
        self, tmp_path, fake_home, monkeypatch,
    ):
        from daecore.doctor.remediation import RemediationContext, dispatch
        from daecore.doctor.remediation import setup_drift as repair

        applied: list[object] = []
        frozen_plan = object()
        monkeypatch.setattr(repair, 'collect_setup_sentinel_issues', lambda _root: [])
        monkeypatch.setattr(repair, '_resolve_setup_plan', lambda _ctx: frozen_plan)
        monkeypatch.setattr(
            'daecore.setup.cli.apply_setup_plan',
            lambda plan: applied.append(plan) or 0,
        )

        refused = dispatch(
            'host-templates', 'WARN',
            ctx=RemediationContext(project_root=tmp_path, yes=False),
            payload={'arms': ['mcp-json']},
        )
        assert refused.status == 'prompt-required'
        assert applied == []

        accepted = dispatch(
            'host-templates', 'WARN',
            ctx=RemediationContext(project_root=tmp_path, yes=True),
            payload={'arms': ['mcp-json']},
        )
        assert accepted.status == 'fixed'
        assert applied == [frozen_plan]

    def test_warn_with_auto_tier_fix_succeeds_in_dry_run(self, capsys, tmp_path):
        checks = [
            DoctorFinding(
                'host-templates', 'WARN', 'stale ref in stop-chain.js',
                payload={'arms': ['split-scope']},
            ),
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
        assert 'host-templates' in out
        assert '(auto) would fix' in out
        assert '(auto) fixed' not in out
        assert 'dry-run' in out

    def test_info_findings_are_never_fix_actionable(
        self, tmp_path, monkeypatch,
    ):
        # INFO is useful context, not a defect. It may include optional advice,
        # but the fix pass must neither resolve, prompt, nor apply for it.
        from daecore.doctor import remediation

        monkeypatch.setattr(
            remediation,
            'detect_accelerator_status',
            lambda: pytest.fail('INFO findings must not be resolved for repair'),
        )
        monkeypatch.setattr(
            'daecore.cli.approval.approve_binary',
            lambda **_kwargs: pytest.fail('INFO findings must not prompt'),
        )

        rc = _doctor_run_fix(
            checks=[DoctorFinding('gpu', 'INFO', 'indexing uses DirectML')],
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=True,
            dry_run=False,
        )

        assert rc == 0

    def test_manual_action_keeps_the_full_instruction(self, capsys, tmp_path):
        instruction = (
            'Codex config is invalid. Hand-fix the TOML syntax error '
            '(or remove the file and re-run daecore setup --host codex --yes).'
        )
        finding = DoctorFinding(
            'host-templates',
            'WARN',
            'Codex config could not be parsed',
            payload={'manual_actions': [instruction]},
        )

        rc = _doctor_run_fix(
            checks=[finding],
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=False,
        )

        assert rc == 1
        out = capsys.readouterr().out
        assert instruction in out

    def test_declined_prompt_blocks_auto_sibling_with_same_execution_key(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.approval import ApprovalDecision, ApprovalStatus
        from daecore.doctor import remediation

        calls: list[str] = []

        def _record_apply(_ctx):
            calls.append('applied')
            return remediation.RemediationOutcome('fixed', 'synthetic repair')

        monkeypatch.setitem(
            remediation.REMEDIATION_REGISTRY,
            'host-templates',
            replace(
                remediation.REMEDIATION_REGISTRY['host-templates'],
                fn=_record_apply,
            ),
        )
        monkeypatch.setattr(
            'daecore.cli.approval.approve_binary',
            lambda **_kwargs: ApprovalDecision(
                ApprovalStatus.DECLINED, 'declined for this root',
            ),
        )
        checks = [
            DoctorFinding(
                'host-templates', 'WARN', 'template drift',
                payload={'arms': ['template-drift']},
            ),
            DoctorFinding(
                'host-templates', 'WARN', 'split scope',
                payload={'arms': ['split-scope']},
            ),
        ]

        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            targets=[WorkspaceTarget(root=tmp_path)],
            yes=False,
            dry_run=False,
        )

        assert rc == 1
        assert calls == []

    def test_identical_manual_actions_across_workspaces_list_once(
        self, capsys, tmp_path,
    ):
        """A per-workspace UNFIXABLE finding must not repeat the same manual
        action once per workspace — the operator needs each distinct action
        exactly once."""
        roots = []
        for name in ('a', 'b'):
            root = tmp_path / name
            root.mkdir()
            roots.append(root)
        targets = [
            WorkspaceTarget(root=roots[0], label='a', workspace_id='ws-a'),
            WorkspaceTarget(root=roots[1], label='b', workspace_id='ws-b'),
        ]
        checks = [
            DoctorFinding(
                'salience-relay', 'ACTIVATION', 'relay not wired',
                workspace=t.label, workspace_id=t.workspace_id,
            )
            for t in targets
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            targets=targets,
            yes=False,
            dry_run=True,
        )
        assert rc == 1
        out = capsys.readouterr().out
        assert '1 manual action(s)' in out
        assert out.count('salience-relay') == 1
