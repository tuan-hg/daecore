from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import daecore.cli.commands.relocate as relocate_command
from daecore.daemon.relocation.outcome import RelocatePlan, RelocateResult
from tests._helpers.live_rows import note_row
from tests.term.shape import closing_verdicts


def _args(target, **flags):
    """The parsed arguments for `daecore relocate TARGET`, with any of its options."""
    return SimpleNamespace(**{'path': str(target), 'to': None, 'dry_run': False, 'yes': False, 'json': False,
                              **flags})


def _allowed(source, target, **changes):
    return RelocatePlan(source=source, target=target, allowed=True, reason='local filesystem accepted',
                        action_hint=None, payload_bytes=2048, **changes)


def _recorded(monkeypatch, tmp_path, *, service='running', raised=None):
    """A move whose location was recorded, with the service in ``service``; the plan and the move are stubbed."""
    from daecore.daemon.relocation import coordinator, planning

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setattr(planning, 'plan_relocate_home', lambda *_a: _allowed(source, target))

    def relocate(plan, *, copied_bytes=None):
        for done in (1024, 2048) if copied_bytes is not None else ():
            copied_bytes(done, 2048)  # The terminal shows the copy's progress; JSON passes no reporter.
        if raised is not None:
            raise raised
        return RelocateResult(source, target, moved=True, dry_run=False, detail='recorded',
                              activated=True, service=service, plan=plan)

    monkeypatch.setattr(coordinator, 'relocate_home', relocate)
    return source, target


def test_the_folder_is_given_as_an_argument_or_with_to():
    from daecore.cli.parser.builder import build_parser

    parser = build_parser()
    for argv in (['relocate', 'D:/Daecore'], ['relocate', '--to', 'D:/Daecore']):
        args = parser.parse_args(argv)
        assert (args.path or args.to) == 'D:/Daecore'
    for argv in (['relocate'], ['relocate', 'D:/Daecore', '--to', 'E:/Daecore']):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)


def test_relocation_keeps_the_plan_shown_before_approval(tmp_path, monkeypatch):
    """What changed after the preview is never moved under the old approval."""
    from daecore import approval, home_pointer
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.relay_support import home_location, identity

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'keep')
    home_pointer.record_home(source)
    before = home_location.home_pointer_path().read_bytes()

    def approve(**_kwargs):
        # Another program saves the variable for the account while the preview is on screen.
        monkeypatch.setattr(home_pointer, 'saved_variable',
                            lambda name: str(tmp_path / 'chosen-after-preview') if name == 'DAECORE_HOME' else None)
        return approval.ApprovalDecision(approval.ApprovalStatus.APPROVED)

    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(approval, 'approve_binary', approve)
    result = relocate_command.cmd_relocate_home(_args(target))
    assert result == 1
    assert (source / 'operator-note').read_bytes() == b'keep'
    assert not target.exists()
    assert not (source / 'daecore.retired.json').exists()
    assert read_maintenance_manifest() is None
    assert home_location.home_pointer_path().read_bytes() == before


def test_a_declined_move_is_cancelled_and_a_refused_one_did_not_finish(tmp_path, monkeypatch, capsys):
    """Approval reads as it does for every reviewed plan: a no cancels, and no terminal to ask on names why."""
    from daecore import approval
    from daecore.daemon.relocation import coordinator, planning

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setattr(planning, 'plan_relocate_home', lambda *_a: _allowed(source, target))
    monkeypatch.setattr(coordinator, 'relocate_home', lambda *_a, **_k: pytest.fail('an unapproved move ran'))

    monkeypatch.setattr(approval, 'approve_binary',
                        lambda **_k: approval.ApprovalDecision(approval.ApprovalStatus.DECLINED, 'declined'))
    assert relocate_command.cmd_relocate_home(_args(target)) == 1
    declined = capsys.readouterr()
    assert closing_verdicts(declined.out) == ['Cancelled — Nothing was moved']
    assert '✗' not in declined.out + declined.err

    monkeypatch.setattr(approval, 'approve_binary', lambda **_k: approval.ApprovalDecision(
        approval.ApprovalStatus.REFUSED, 'no terminal to ask on; pass --yes to approve without asking'))
    assert relocate_command.cmd_relocate_home(_args(target)) == 1
    refused = capsys.readouterr().out
    assert '✗ Not approved — no terminal to ask on; pass --yes to approve without asking' in refused
    assert closing_verdicts(refused) == ['Move did not finish — Nothing was moved']
    assert not target.exists()


def test_relocation_refuses_in_a_terminal_that_sets_the_home_variable(tmp_path, monkeypatch, capsys):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(source))

    result = relocate_command.cmd_relocate_home(_args(target, yes=True))

    captured = capsys.readouterr()
    assert result == 1 and not target.exists()
    assert 'DAECORE_HOME is set in this terminal' in captured.err
    assert 'unset DAECORE_HOME' in captured.err


@pytest.mark.parametrize('as_json', [True, False])
def test_a_lock_fault_goes_to_the_command_boundary_in_both_outputs(monkeypatch, tmp_path, capsys, as_json):
    import errno

    from daecore import approval
    from daecore._exclusive_lock import OperationAdmissionLockError, lock_fault
    from daecore.daemon.fence import MaintenanceFenceError
    from daecore.daemon.relocation import coordinator, planning

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    fault = OperationAdmissionLockError.from_fault('operation admission lock', OSError(errno.EACCES, 'denied'))

    def denied(_plan, **_kwargs):
        raise MaintenanceFenceError(f'offline maintenance entry failed: {fault}') from fault

    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setattr(planning, 'plan_relocate_home', lambda *_a: _allowed(source, target))
    monkeypatch.setattr(coordinator, 'relocate_home', denied)
    monkeypatch.setattr(approval, 'approve_binary',
                        lambda **_k: approval.ApprovalDecision(approval.ApprovalStatus.APPROVED))
    # Rerunning cannot cure it, so neither output reports it as an ordinary relocation failure.
    with pytest.raises(MaintenanceFenceError) as raised:
        relocate_command.cmd_relocate_home(_args(target, yes=True, json=as_json))
    assert lock_fault(raised.value) is fault
    captured = capsys.readouterr()
    assert 'Move failed' not in captured.err and '"storage"' not in captured.out


def test_a_lock_fault_before_relocation_begins_keeps_its_code_in_json(monkeypatch, tmp_path, capsys):
    import errno

    from daecore._exclusive_lock import OperationAdmissionLockError
    from daecore.cli.results import emit_command_failure

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'source'))
    fault = OperationAdmissionLockError.from_fault('operation admission gate', OSError(errno.EACCES, 'denied'))
    # Admission refused before the command began: the shape is relocation's own, and it still names the code.
    emit_command_failure(SimpleNamespace(cmd='relocate', path=str(tmp_path / 'target'), to=None, dry_run=True),
                         fault, code=fault.code, retryable=fault.retryable)
    payload = json.loads(capsys.readouterr().out)
    assert (payload['code'], payload['retryable'], payload['storage']) == ('operation_lock_failed', False, 'not_moved')
    assert payload['detail'] == str(fault)


def test_disallowed_relocation_never_enters_apply_stage(monkeypatch, tmp_path, capsys):
    from daecore.daemon.relocation import coordinator, planning

    source, target = tmp_path / 'source', tmp_path / 'target'
    refusal = RelocatePlan(source=source, target=target, allowed=False,
                                       reason='target filesystem refused (drive-remote)',
                                       action_hint='choose a local target')
    monkeypatch.setattr(planning, 'plan_relocate_home', lambda _source, _target: refusal)
    monkeypatch.setattr(coordinator, 'relocate_home', lambda *_args, **_kwargs: pytest.fail('apply must not run'))

    rc = relocate_command.cmd_relocate_home(_args(target))

    captured = capsys.readouterr()
    assert rc == 1
    assert 'Move refused — target filesystem refused (drive-remote)' in captured.err
    assert any(row.startswith('Move did not finish — Nothing was moved') for row in closing_verdicts(captured.out))


def test_relocate_dry_run_has_one_connected_lifecycle_verdict(monkeypatch, tmp_path, capsys):
    from daecore.daemon.relocation import coordinator, planning

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    monkeypatch.setattr(planning, 'plan_relocate_home', lambda *_a: _allowed(source, target))
    monkeypatch.setattr(coordinator, 'relocate_home',
                        lambda *_a, **_kw: pytest.fail('a preview must not enter the fenced workflow'))

    code = relocate_command.cmd_relocate_home(_args(target, dry_run=True))

    rendered = capsys.readouterr().out
    assert code == 0
    assert sum(line.startswith('Moving Daecore to ') for line in rendered.splitlines()) == 1
    # The plan reads as aligned rows.
    assert any(line.split() == ['From', str(source), '(2', 'KiB)'] for line in rendered.splitlines())
    assert [verdict for verdict in closing_verdicts(rendered)] == ['Preview only — Nothing was moved']


def test_relocate_live_move_renders_one_success_with_its_four_parts(monkeypatch, tmp_path, capsys):
    from daecore.daemon.relocation import last_move
    from daecore.setup import assurance_provider

    _source, target = _recorded(monkeypatch, tmp_path)
    monkeypatch.setattr(assurance_provider, 'inspect_host_integrations', lambda: SimpleNamespace(
        entries_inside_home=(), entries_naming_old_home=()))
    monkeypatch.setattr(last_move, 'old_folder', lambda: None)

    code = relocate_command.cmd_relocate_home(_args(target, yes=True))

    rendered = capsys.readouterr().out
    assert code == 0
    for row in (f'Storage — moved to {target}', 'Service — running at the new folder',
                'Connections — agent apps need no change'):
        assert row in rendered
    assert closing_verdicts(rendered) == [f'Daecore moved — Daecore now runs from {target}']


def test_a_row_names_each_slow_step_around_the_move(monkeypatch, tmp_path):
    """Planning reads every file's size and the result reads every agent's files, so neither may look frozen."""
    from daecore.daemon.relocation import last_move, planning
    from daecore.setup import assurance_provider

    _source, target = _recorded(monkeypatch, tmp_path)
    seen = []
    note_row(monkeypatch, planning, 'plan_relocate_home', seen)
    note_row(monkeypatch, assurance_provider, 'inspect_host_integrations', seen, returns=SimpleNamespace(
        entries_inside_home=(), entries_naming_old_home=()))
    note_row(monkeypatch, last_move, 'old_folder', seen, returns=None)

    assert relocate_command.cmd_relocate_home(_args(target, yes=True)) == 0

    assert seen == [('plan_relocate_home', 'Checking the move'),
                    ('inspect_host_integrations', 'Checking agent connections'),
                    ('old_folder', 'Checking agent connections')]


def test_the_result_names_hand_edited_entries_and_the_old_copy_in_both_outputs(monkeypatch, tmp_path, capsys):
    from daecore.daemon.relocation import last_move
    from daecore.setup import assurance_provider

    source, target = _recorded(monkeypatch, tmp_path)
    edited = tmp_path / 'host' / 'config.toml'
    monkeypatch.setattr(assurance_provider, 'inspect_host_integrations', lambda: SimpleNamespace(
        entries_inside_home=(), entries_naming_old_home=(edited,)))
    waiting = last_move.OldFolder(path=source, moved_to=target, payload_bytes=2048, removed=False,
                                  waiting='a file is open in another program', left=(), more=False)
    monkeypatch.setattr(last_move, 'old_folder', lambda: waiting)

    assert relocate_command.cmd_relocate_home(_args(target, yes=True)) == 0
    rendered = capsys.readouterr().out
    assert '1 file edited by hand still points inside a Daecore folder' in rendered and str(edited) in rendered
    assert f'Old copy — {source} · being removed · 2 KiB · waiting: a file is open in another program' in rendered

    assert relocate_command.cmd_relocate_home(_args(target, yes=True, json=True)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload['storage'], payload['service'], payload['connections']) == ('moved', 'running', [str(edited)])
    assert payload['old_copy'] == waiting.as_dict()


@pytest.mark.parametrize('as_json', [False, True])
def test_a_service_that_does_not_start_after_the_move_fails_the_command(monkeypatch, tmp_path, capsys, as_json):
    """The storage moved, so nothing is undone; the command says so and names the fix."""
    _source, target = _recorded(monkeypatch, tmp_path, service='failed')

    assert relocate_command.cmd_relocate_home(_args(target, yes=True, json=as_json)) == 1

    rendered = capsys.readouterr().out
    if as_json:
        payload = json.loads(rendered)
        assert (payload['ok'], payload['storage'], payload['service']) == (False, 'moved', 'failed')
    else:
        assert '✗ Service — did not start at the new folder' in rendered and 'fix: daecore restart' in rendered
        assert closing_verdicts(rendered) == [f'Moved, but Daecore is not running — Its files are now in {target}']


def test_a_failure_after_the_move_is_recorded_reports_the_storage_as_moved(monkeypatch, tmp_path, capsys):
    """Past the commit point the move stands: it is finished when Daecore next starts, never undone."""
    from daecore.daemon.relocation.coordinator import MoveCommittedError

    _source, target = _recorded(monkeypatch, tmp_path, raised=MoveCommittedError('finishing it failed'))

    assert relocate_command.cmd_relocate_home(_args(target, yes=True)) == 1

    captured = capsys.readouterr()
    assert f'Storage — moved to {target}' in captured.out and 'Move failed' not in captured.err
    assert closing_verdicts(captured.out) == [f'Moved, but Daecore is not running — Its files are now in {target}']


def test_a_move_on_one_drive_renames_through_the_whole_command(monkeypatch, tmp_path, capsys):
    """Through the real entry point: nothing the command does after the rename writes to the old name."""
    import sys

    from daecore import home_pointer
    from daecore.cli import main
    from daecore.relay_support import home_location, identity

    source, target = tmp_path / 'source', tmp_path / 'moved' / 'daecore'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserve')
    home_pointer.record_home(source)
    monkeypatch.delenv('DAECORE_HOME', raising=False)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'relocate', str(target), '--yes'])

    with pytest.raises(SystemExit) as finished:
        main()

    rendered = capsys.readouterr().out
    assert finished.value.code == 0, rendered
    assert f'Storage — moved to {target} by renaming the folder' in rendered
    assert 'Old copy — none: the folder itself moved' in rendered
    assert closing_verdicts(rendered) == [f'Daecore moved — Daecore now runs from {target}']
    assert home_location.daecore_home() == target
    assert (target / 'operator-note').read_bytes() == b'preserve'
    assert not source.exists()


def test_a_rename_preview_shows_no_copy_and_no_old_copy(monkeypatch, tmp_path, capsys):
    from daecore.daemon.relocation import planning

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setattr(planning, 'plan_relocate_home', lambda *_a: _allowed(source, target, method='rename'))

    assert relocate_command.cmd_relocate_home(_args(target, dry_run=True)) == 0

    rendered = capsys.readouterr().out
    rows = [line.strip() for line in rendered.splitlines()]
    assert 'How the folder is renamed on its drive; nothing is copied' in [' '.join(row.split()) for row in rows]
    assert not any(row.startswith(('Space', 'Afterwards')) for row in rows)


def test_a_refused_rename_says_the_home_was_copied_and_why_in_both_outputs(monkeypatch, tmp_path, capsys):
    from dataclasses import replace

    from daecore.daemon.relocation import coordinator, last_move, planning
    from daecore.setup import assurance_provider

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(source))
    renaming = _allowed(source, target, method='rename')
    monkeypatch.setattr(planning, 'plan_relocate_home', lambda *_a: renaming)
    monkeypatch.setattr(coordinator, 'relocate_home', lambda plan, *, copied_bytes=None: RelocateResult(
        source, target, moved=True, dry_run=False, detail='copied', activated=True, service='running',
        plan=replace(plan, method='copy'), rename_refused='a file in it is open'))
    monkeypatch.setattr(assurance_provider, 'inspect_host_integrations', lambda: SimpleNamespace(
        entries_inside_home=(), entries_naming_old_home=()))
    monkeypatch.setattr(last_move, 'old_folder', lambda: None)

    assert relocate_command.cmd_relocate_home(_args(target, yes=True)) == 0
    rendered = capsys.readouterr().out
    assert (f'Storage — moved to {target} by copying, because the folder could not be renamed '
            '(a file in it is open)') in rendered
    assert 'Old copy — none' not in rendered

    assert relocate_command.cmd_relocate_home(_args(target, yes=True, json=True)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload['method'], payload['rename_refused']) == ('copy', 'a file in it is open')
