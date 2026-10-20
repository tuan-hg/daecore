from __future__ import annotations

from types import SimpleNamespace

import pytest

import daecore.cli.commands.relocate as relocate_command
from daecore.home_activation import apply_activation
from tests.term.shape import closing_verdicts

pytestmark = pytest.mark.usefixtures("isolated_home_profiles")


def test_relocation_keeps_the_plan_shown_before_approval(
    tmp_path, monkeypatch, isolated_home_profiles,
):
    from daecore import approval, home_activation
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.relay_support import identity

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'keep')
    profiles = [isolated_home_profiles / name for name in ('.bashrc', '.zshrc')]
    for profile in profiles:
        profile.write_bytes(b'# before approval\n')
    changed = (
        b'# >>> daecore home >>>\nexport DAECORE_HOME=/chosen-after-preview\n'
        b'# <<< daecore home <<<\n'
    )

    def approve(**_kwargs):
        for profile in profiles:
            profile.write_bytes(changed)
        return approval.ApprovalDecision(approval.ApprovalStatus.APPROVED)

    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(approval, 'approve_binary', approve)
    monkeypatch.setattr(home_activation, 'apply_activation', apply_activation)
    result = relocate_command.cmd_relocate_home(SimpleNamespace(
        to=str(target), dry_run=False, yes=False, json=False,
    ))
    assert result == 1
    assert (source / 'operator-note').read_bytes() == b'keep'
    assert not target.exists()
    assert not tuple(tmp_path.glob('source.backup-*'))
    assert read_maintenance_manifest() is None
    assert all(profile.read_bytes() == changed for profile in profiles)


def test_disallowed_relocation_never_enters_apply_stage(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.daemon import relocation

    source = tmp_path / "source"
    target = tmp_path / "target"
    refusal = relocation.RelocatePlan(
        source=source,
        target=target,
        allowed=False,
        reason="target filesystem refused (drive-remote)",
        action_hint="choose a local target",
    )
    monkeypatch.setattr(
        relocation,
        "plan_relocate_home",
        lambda _source, _target: refusal,
    )
    monkeypatch.setattr(
        relocation,
        "move_home_payload",
        lambda *_args, **_kwargs: pytest.fail("apply must not run"),
    )

    rc = relocate_command.cmd_relocate_home(
        SimpleNamespace(
            to=str(target),
            dry_run=False,
        )
    )

    captured = capsys.readouterr()
    assert rc == 1
    assert "Relocation preflight refused" in captured.err
    assert "apply:" not in captured.out
    from tests.term.shape import closing_verdicts
    assert any(row.startswith('Failed — target filesystem refused') for row in closing_verdicts(captured.out))


def test_relocate_dry_run_has_one_connected_lifecycle_verdict(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.daemon import relocation

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    plan = relocation.RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="local filesystem accepted",
        action_hint=None,
    )
    monkeypatch.setattr(relocation, "plan_relocate_home", lambda *_a: plan)
    monkeypatch.setattr(
        relocation,
        "relocate_home",
        lambda *_a, **_kw: pytest.fail('a preview must not enter the fenced workflow'),
    )

    code = relocate_command.cmd_relocate_home(
        SimpleNamespace(
            to=str(target),
            dry_run=True,
        )
    )

    rendered = capsys.readouterr().out
    assert code == 0
    assert rendered.count("┌  Moving storage to ") == 1
    assert sum(v.startswith("Complete —") for v in closing_verdicts(rendered)) == 1


def test_relocate_live_move_renders_one_success_and_reports_activation(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.daemon import relocation

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    plan = relocation.RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="local filesystem accepted",
        action_hint=None,
    )
    result = relocation.RelocateResult(
        source=source,
        target=target,
        moved=True,
        dry_run=False,
        detail=f"moved DAECORE_HOME to {target}",
        activated=True,
    )
    monkeypatch.setattr(relocation, "plan_relocate_home", lambda *_a: plan)
    monkeypatch.setattr(
        relocation,
        "relocate_home",
        lambda *_a, **_kw: result,
    )

    code = relocate_command.cmd_relocate_home(
        SimpleNamespace(
            to=str(target),
            dry_run=False,
            yes=True,
            json=False,
        )
    )

    rendered = capsys.readouterr().out
    assert code == 0
    assert sum(v.startswith("Complete —") for v in closing_verdicts(rendered)) == 1
