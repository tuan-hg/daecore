"""`daecore sync connect` and `daecore sync disconnect`: their plans, approvals and outcomes."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore import exit_codes
from daecore.cli.commands.sync import cmd_sync
from tests.cli.test_sync_command import _args, _rows


def test_unknown_source_connect_fails_without_writing(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    with (
        patch('daecore.workspace.registry.load_registry', return_value=SimpleNamespace(workspaces=())),
        patch('daecore.memory.consent.consent_state', return_value={}),
        patch('daecore.sync.discovery.read_native_discovery', return_value=()),
        patch('daecore.memory.consent.save_consent_entries') as save_consent,
    ):
        rc = cmd_sync(_args(action='connect', source_ref='missing-source', yes=True))

    assert rc == exit_codes.FAILED
    save_consent.assert_not_called()


def test_connect_rejects_paths_and_internal_keys(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    for source_ref in (r'C:\users\me\.codex', 'imported:codex', 'src_deadbeef'):
        rc = cmd_sync(_args(action='connect', source_ref=source_ref, yes=True))
        assert rc == exit_codes.FAILED


@pytest.mark.parametrize('retry_helps', [True, False], ids=['transient', 'the-users-choice'])
def test_a_connect_names_itself_as_the_repair_only_when_connecting_again_can_help(
    tmp_path, monkeypatch, capsys, retry_helps,
):
    from daecore.sync.consent import ConnectPlan, ConsentOutcome

    plan = ConnectPlan(
        source_ref='codex', source_id='src_test', consent_key='imported:codex', kind='codex',
        paths=(str(tmp_path / 'codex'),), segments=((str(tmp_path / 'codex'), ''),), workspace_id=None,
        display_attribution='codex', already_current=False, mirror_path='native-import/codex',
        consent_revision='missing', fingerprint='fp',
    )
    error = 'codex: the agent memory kept from earlier installs carries 2 source identities, so it stays hidden'
    outcome = ConsentOutcome(plan=plan, reconciled=False, lifecycle='pending',
                             detail='consent committed; initial reconciliation is incomplete', errors=[error],
                             retry_helps=retry_helps)
    with (
        patch('daecore.sync.consent.plan_connect', return_value=plan),
        patch('daecore.sync.consent.apply_connect', return_value=outcome),
    ):
        rc = cmd_sync(_args(action='connect', source_ref='codex', json_mode=True, yes=True))

    assert rc == exit_codes.PARTIAL
    payload = json.loads(capsys.readouterr().out)
    assert payload['repair'] == ('daecore sync connect codex' if retry_helps else None)


def test_json_connect_without_yes_does_not_write(tmp_path, monkeypatch, capsys):
    from daecore.sync.consent import ConnectPlan

    plan = ConnectPlan(
        source_ref='codex',
        source_id='src_test',
        consent_key='imported:codex',
        kind='codex',
        paths=(str(tmp_path / 'codex'),),
        segments=((str(tmp_path / 'codex'), ''),),
        workspace_id=None,
        display_attribution='codex',
        already_current=False,
        mirror_path='native-import/codex',
        consent_revision='missing',
        fingerprint='fp',
    )
    with (
        patch('daecore.sync.consent.plan_connect', return_value=plan),
        patch('daecore.sync.consent.apply_connect') as apply_connect,
    ):
        rc = cmd_sync(_args(action='connect', source_ref='codex', json_mode=True))

    assert rc == exit_codes.USAGE
    apply_connect.assert_not_called()
    payload = json.loads(capsys.readouterr().out)
    assert payload['ok'] is False


def test_interactive_connect_decline_does_not_print_a_json_remedy(
    tmp_path,
    capsys,
):
    from daecore.sync.consent import ConnectPlan

    plan = ConnectPlan(
        source_ref='codex',
        source_id='src_test',
        consent_key='imported:codex',
        kind='codex',
        paths=(str(tmp_path / 'codex'),),
        segments=((str(tmp_path / 'codex'), ''),),
        workspace_id=None,
        display_attribution='Codex',
        already_current=False,
        mirror_path='Codex mirror',
        consent_revision='missing',
        fingerprint='fp',
    )
    from daecore.approval import ApprovalDecision, ApprovalStatus

    declined = ApprovalDecision(ApprovalStatus.DECLINED, 'operator declined the plan')
    with (
        patch('daecore.sync.consent.plan_connect', return_value=plan),
        patch('daecore.cli.commands.sync._approve_plan', return_value=declined),
        patch('daecore.sync.consent.apply_connect') as apply_connect,
    ):
        rc = cmd_sync(_args(action='connect', source_ref='codex'))

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert 'JSON' not in captured.out
    assert 'Cancelled' in captured.out and 'Nothing was connected' in captured.out
    apply_connect.assert_not_called()


def test_connect_with_auto_off_leaves_policy_unchanged(tmp_path, monkeypatch):
    from daecore.sync.consent import ConnectPlan, ConsentOutcome

    plan = ConnectPlan(
        source_ref='codex',
        source_id='src_test',
        consent_key='imported:codex',
        kind='codex',
        paths=(str(tmp_path / 'codex'),),
        segments=((str(tmp_path / 'codex'), ''),),
        workspace_id=None,
        display_attribution='codex',
        already_current=False,
        mirror_path='native-import/codex',
        consent_revision='missing',
        fingerprint='fp',
    )
    outcome = ConsentOutcome(
        plan=plan,
        reconciled=True,
        lifecycle='current',
        detail='consented and mirrored',
    )
    with (
        patch('daecore.sync.consent.plan_connect', return_value=plan),
        patch('daecore.sync.consent.apply_connect', return_value=outcome),
        patch('daecore.daemon.sync_policy.replace_sync_policy') as write_policy,
    ):
        rc = cmd_sync(_args(action='connect', source_ref='codex', yes=True))

    assert rc == exit_codes.OK
    write_policy.assert_not_called()


def test_json_connect_with_yes_keeps_stdout_machine_only(
    tmp_path,
    monkeypatch,
    capsys,
):
    from daecore.sync.consent import ConnectPlan, ConsentOutcome

    plan = ConnectPlan(
        source_ref='codex',
        source_id='src_test',
        consent_key='imported:codex',
        kind='codex',
        paths=(str(tmp_path / 'codex'),),
        segments=((str(tmp_path / 'codex'), ''),),
        workspace_id=None,
        display_attribution='codex',
        already_current=False,
        mirror_path='codex mirror',
        consent_revision='missing',
        fingerprint='fp',
        file_count=3,
    )
    outcome = ConsentOutcome(
        plan=plan,
        reconciled=True,
        lifecycle='current',
        detail='consented and mirrored',
    )
    with (
        patch('daecore.sync.consent.plan_connect', return_value=plan),
        patch('daecore.sync.consent.apply_connect', return_value=outcome),
    ):
        rc = cmd_sync(_args(
            action='connect',
            source_ref='codex',
            json_mode=True,
            yes=True,
        ))

    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    assert json.loads(captured.out)['ok'] is True
    assert json.loads(captured.out)['sources'][0]['file_count'] == 3
    # The review a person reads goes to stderr; stdout holds only the JSON.
    assert 'Codex · 3 files' not in captured.out
    assert 'Codex · 3 files' in captured.err


def test_disconnect_dry_run_never_revokes_or_cleans_the_source(
    tmp_path, capsys,
):
    from daecore.sync.consent import DisconnectPlan

    plan = DisconnectPlan(
        source_ref='codex',
        source_id='src_test',
        consent_key='imported:codex',
        kind='codex',
        paths=(str(tmp_path / 'codex'),),
        segments=((str(tmp_path / 'codex'), ''),),
        workspace_id=None,
        display_attribution='Codex',
        already_disconnected=False,
        mirror_path='Codex mirror',
        consent_revision='existing',
        fingerprint='fp',
        record_ids=tuple(f'imp_{index}' for index in range(7)),
    )
    with (
        patch('daecore.sync.consent.plan_disconnect', return_value=plan),
        patch('daecore.sync.consent.apply_disconnect') as apply_disconnect,
    ):
        rc = cmd_sync(_args(
            action='disconnect',
            source_ref='codex',
            dry_run=True,
            json_mode=True,
        ))

    assert rc == exit_codes.OK
    apply_disconnect.assert_not_called()
    payload = json.loads(capsys.readouterr().out)
    assert payload['dry_run'] is True
    assert payload['sources'][0]['source_ref'] == 'codex'
    assert payload['sources'][0]['record_count'] == 7


def test_connect_consent_then_mirror_failure_is_partial(tmp_path, monkeypatch):
    from daecore.sync.consent import ConnectPlan, ConsentOutcome

    plan = ConnectPlan(
        source_ref='codex',
        source_id='src_test',
        consent_key='imported:codex',
        kind='codex',
        paths=(str(tmp_path / 'codex'),),
        segments=((str(tmp_path / 'codex'), ''),),
        workspace_id=None,
        display_attribution='codex',
        already_current=False,
        mirror_path='native-import/codex',
        consent_revision='existing',
        fingerprint='fp',
    )
    outcome = ConsentOutcome(
        plan=plan,
        reconciled=False,
        lifecycle='pending',
        detail='consent committed; initial reconciliation failed',
        errors=['boom'],
    )
    with (
        patch('daecore.sync.consent.plan_connect', return_value=plan),
        patch('daecore.sync.consent.apply_connect', return_value=outcome),
    ):
        rc = cmd_sync(_args(action='connect', source_ref='codex', yes=True))

    assert rc == exit_codes.PARTIAL


def _codex_plan(tmp_path):
    from daecore.sync.consent import ConnectPlan

    return ConnectPlan(
        source_ref='codex', source_id='src_test', consent_key='imported:codex', kind='codex',
        paths=(str(tmp_path / 'codex'),), segments=((str(tmp_path / 'codex'), ''),), workspace_id=None,
        display_attribution='Codex', already_current=False, mirror_path='Codex mirror', consent_revision='missing',
        fingerprint='fp', file_count=3,
    )


def test_disconnecting_a_source_whose_folders_are_gone_still_reviews_it(tmp_path, monkeypatch, capsys):
    from daecore.sync.consent import DisconnectPlan

    monkeypatch.setenv('NO_COLOR', '1')
    plan = DisconnectPlan(source_ref='codex', source_id='src_test', consent_key='imported:codex', kind='codex',
                          paths=(), segments=(), workspace_id=None, display_attribution='Codex',
                          already_disconnected=False, mirror_path='Codex mirror', consent_revision='r1',
                          fingerprint='fp', record_ids=('mem_1',))
    with patch('daecore.sync.consent.plan_disconnect', return_value=plan):
        cmd_sync(_args(action='disconnect', source_ref='codex', dry_run=True))

    rows = _rows(capsys.readouterr().out)
    assert 'Folders 0 folders' in rows, rows


def test_connect_names_every_folder_it_reads(tmp_path, monkeypatch, capsys):
    from dataclasses import replace

    from daecore.sync.consent import ConsentOutcome

    monkeypatch.setenv('NO_COLOR', '1')
    folders = (str(tmp_path / 'one'), str(tmp_path / 'two'))
    plan = replace(_codex_plan(tmp_path), paths=folders, segments=tuple((folder, '') for folder in folders))
    outcome = ConsentOutcome(plan=plan, reconciled=True, lifecycle='current', detail='consented and mirrored')
    with (
        patch('daecore.sync.consent.plan_connect', return_value=plan),
        patch('daecore.sync.consent.apply_connect', return_value=outcome),
    ):
        assert cmd_sync(_args(action='connect', source_ref='codex', yes=True)) == exit_codes.OK

    rows = _rows(capsys.readouterr().out)
    at = rows.index(f'Folders {folders[0]}')
    assert rows[at + 1] == folders[1], rows


@pytest.mark.parametrize('how', ['--yes', 'no terminal', '--dry-run', 'unknown source'])
def test_connect_shows_its_plan_as_review_rows_then_one_verdict(tmp_path, monkeypatch, capsys, how):
    from daecore.memory.consent import SourceConsentError
    from daecore.sync.consent import ConsentOutcome

    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setattr('sys.stdin', SimpleNamespace(isatty=lambda: False))
    plan = _codex_plan(tmp_path)
    outcome = ConsentOutcome(plan=plan, reconciled=True, lifecycle='current', detail='consented and mirrored')
    planned = ({'side_effect': SourceConsentError("unknown source_ref 'codex'")} if how == 'unknown source'
               else {'return_value': plan})
    with (
        patch('daecore.sync.consent.plan_connect', **planned),
        patch('daecore.sync.consent.apply_connect', return_value=outcome) as apply_connect,
    ):
        rc = cmd_sync(_args(action='connect', source_ref='codex', yes=how == '--yes', dry_run=how == '--dry-run'))

    rows = _rows(capsys.readouterr().out)
    marked = [row for row in rows if row.startswith(('✓', '✗', '▲', '‒'))]
    if how == 'unknown source':
        # The problem shows once on its own row, its fix beneath it, before the verdict.
        assert marked == [marked[0], marked[1]] and marked[0].startswith('✗ Cannot connect that source — unknown')
        assert rows[rows.index(marked[0]) + 1] == 'fix: daecore sources', rows
        assert marked[1].startswith('✗ Connect did not finish') and 'Nothing was connected' in rows
        assert rc == exit_codes.FAILED
        return
    # The plan reads as aligned rows, as setup's review does, never as a warning.
    assert 'Source Codex · 3 files' in rows and f'Folder {tmp_path / "codex"}' in rows, rows
    if how == '--yes':
        assert '· Approve — approved by --yes' in rows
        assert marked == [next(row for row in marked if row.startswith('✓ Codex connected'))], rows
        assert '3 files mirrored' in rows and rc == exit_codes.OK
    elif how == 'no terminal':
        # The reason is told once, on the approval's own row.
        assert marked[0].startswith('✗ Not approved — ') and marked[1].startswith('✗ Connect did not finish')
        assert len(marked) == 2 and 'Nothing was connected' in rows and rc == exit_codes.FAILED
        apply_connect.assert_not_called()
    else:
        assert marked == [next(row for row in marked if row.startswith('✓ Preview only'))], rows
        assert 'Nothing was connected' in rows and rc == exit_codes.OK
        apply_connect.assert_not_called()


def test_connect_keeps_its_machine_words_under_json(tmp_path, capsys):
    from daecore.sync.consent import ConsentOutcome

    plan = _codex_plan(tmp_path)
    outcome = ConsentOutcome(plan=plan, reconciled=True, lifecycle='current', detail='consented and mirrored')
    with (
        patch('daecore.sync.consent.plan_connect', return_value=plan),
        patch('daecore.sync.consent.apply_connect', return_value=outcome),
    ):
        assert cmd_sync(_args(action='connect', source_ref='codex', json_mode=True, yes=True)) == exit_codes.OK

    payload = json.loads(capsys.readouterr().out)
    # The screen's words are its own; scripts read the same summary as before.
    assert payload['summary'] == 'consented and mirrored'
    assert not {'title', 'note', 'problem'} & set(payload)
