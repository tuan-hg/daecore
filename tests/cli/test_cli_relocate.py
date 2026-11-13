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
    assert not (source / 'daecore.retired.json').exists()
    assert read_maintenance_manifest() is None
    assert all(profile.read_bytes() == changed for profile in profiles)


@pytest.mark.parametrize('as_json', [True, False])
def test_a_lock_fault_goes_to_the_command_boundary_in_both_outputs(monkeypatch, tmp_path, capsys, as_json):
    import errno

    from daecore import approval
    from daecore._exclusive_lock import OperationAdmissionLockError, lock_fault
    from daecore.daemon.fence import MaintenanceFenceError
    from daecore.daemon.relocation import coordinator

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    plan = coordinator.RelocatePlan(source=source, target=target, allowed=True,
                                   reason='local filesystem accepted', action_hint=None)
    fault = OperationAdmissionLockError.from_fault('operation admission lock', OSError(errno.EACCES, 'denied'))

    def denied(_plan):
        raise MaintenanceFenceError(f'offline maintenance entry failed: {fault}') from fault

    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setattr(coordinator, 'plan_relocate_home', lambda *_a: plan)
    monkeypatch.setattr(coordinator, 'relocate_home', denied)
    monkeypatch.setattr(approval, 'approve_binary',
                        lambda **_k: approval.ApprovalDecision(approval.ApprovalStatus.APPROVED))
    # Rerunning cannot cure it, so neither output reports it as an ordinary relocation failure.
    with pytest.raises(MaintenanceFenceError) as raised:
        relocate_command.cmd_relocate_home(SimpleNamespace(to=str(target), dry_run=False, yes=True, json=as_json))
    assert lock_fault(raised.value) is fault
    captured = capsys.readouterr()
    assert 'Relocation failed' not in captured.err and '"moved"' not in captured.out


def test_a_lock_fault_before_relocation_begins_keeps_its_code_in_json(monkeypatch, tmp_path, capsys):
    import errno
    import json

    from daecore._exclusive_lock import OperationAdmissionLockError
    from daecore.cli.results import emit_command_failure

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'source'))
    fault = OperationAdmissionLockError.from_fault('operation admission gate', OSError(errno.EACCES, 'denied'))
    # Admission refused before the command began: the shape is relocation's own, and it still names the code.
    emit_command_failure(SimpleNamespace(cmd='relocate', to=str(tmp_path / 'target'), dry_run=True), fault,
                         code=fault.code, retryable=fault.retryable)
    payload = json.loads(capsys.readouterr().out)
    assert (payload['code'], payload['retryable'], payload['moved']) == ('operation_lock_failed', False, False)
    assert payload['detail'] == str(fault)


def test_disallowed_relocation_never_enters_apply_stage(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.daemon.relocation import coordinator

    source = tmp_path / "source"
    target = tmp_path / "target"
    refusal = coordinator.RelocatePlan(
        source=source,
        target=target,
        allowed=False,
        reason="target filesystem refused (drive-remote)",
        action_hint="choose a local target",
    )
    monkeypatch.setattr(
        coordinator,
        "plan_relocate_home",
        lambda _source, _target: refusal,
    )
    monkeypatch.setattr(
        coordinator,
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
    assert any(row.startswith('Failed — Target filesystem refused') for row in closing_verdicts(captured.out))


def test_relocate_dry_run_has_one_connected_lifecycle_verdict(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.daemon.relocation import coordinator

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    plan = coordinator.RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="local filesystem accepted",
        action_hint=None,
    )
    monkeypatch.setattr(coordinator, "plan_relocate_home", lambda *_a: plan)
    monkeypatch.setattr(
        coordinator,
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
    assert sum(line.startswith("Moving storage to ") for line in rendered.splitlines()) == 1
    assert sum(v.startswith("Complete —") for v in closing_verdicts(rendered)) == 1


def test_relocate_live_move_renders_one_success_and_reports_activation(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.daemon.relocation import coordinator

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    plan = coordinator.RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="local filesystem accepted",
        action_hint=None,
    )
    result = coordinator.RelocateResult(
        source=source,
        target=target,
        moved=True,
        dry_run=False,
        detail=f"moved DAECORE_HOME to {target}",
        activated=True,
    )
    monkeypatch.setattr(coordinator, "plan_relocate_home", lambda *_a: plan)
    monkeypatch.setattr(
        coordinator,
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
