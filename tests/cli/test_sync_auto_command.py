"""`daecore sync auto` and `daecore sync off`: saving the setting, restarting and undoing a failed change."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore import exit_codes
from daecore.cli.commands.sync import cmd_sync
from daecore.daemon.sync_policy import (
    SyncPolicy,
    SyncPolicyError,
    SyncPolicyWrite,
    read_sync_policy,
)
from daecore.memory.native_import import NativeImportReport
from tests.cli.test_sync_command import _args, _catchup_home


def test_sync_auto_enables_only_after_every_lane_succeeds(
    tmp_path, monkeypatch, capsys,
):
    native = SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=tmp_path / 'codex',
        readable=True,
    )
    with (
        _catchup_home(tmp_path, monkeypatch, native=(native,)),
        patch(
            'daecore.cli.commands.retrieval.refresh.cmd_refresh',
            return_value=exit_codes.FAILED,
        ),
        patch(
            'daecore.sync.reattach.import_native_sources',
            return_value=NativeImportReport(records_imported=1),
        ),
        patch('daecore.daemon.sync_policy.replace_sync_policy') as write_policy,
        patch('daecore.cli.commands.restart.cmd_restart') as restart,
    ):
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.PARTIAL
    write_policy.assert_not_called()
    restart.assert_not_called()
    rendered = capsys.readouterr()
    assert 'Synced in part' in rendered.out and 'automatic sync was not turned on' in rendered.out


@contextmanager
def _auto_sync_seams(
    tmp_path, monkeypatch, *, restart_rc=exit_codes.OK, saved_policy=False, daemon_alive=True,
):
    recorded: list[tuple[str, object]] = []
    with (
        _catchup_home(tmp_path, monkeypatch),
        patch(
            'daecore.cli.commands.retrieval.refresh.cmd_refresh',
            return_value=exit_codes.OK,
        ),
        patch('daecore.cli.commands.sync._daemon_running', return_value=daemon_alive),
        patch(
            'daecore.daemon.sync_policy.restore_sync_policy_preimage',
            side_effect=lambda payload, **_kwargs: recorded.append(('restore', payload)),
        ),
        patch(
            'daecore.daemon.sync_policy.replace_sync_policy',
            side_effect=lambda **kw: (
                recorded.append(('write', kw['automatic'])),
                SyncPolicyWrite(
                    policy=SyncPolicy(
                        automatic=kw['automatic'], source='operator',
                    ),
                    preimage=b'prior-policy',
                    previous=SyncPolicy(
                        automatic=saved_policy, source='persisted',
                    ),
                    previous_readable=True,
                ),
            )[-1],
        ),
        patch(
            'daecore.cli.commands.restart.cmd_restart',
            side_effect=lambda _a, **_flow: recorded.append(('restart', None)) or restart_rc,
        ),
    ):
        yield recorded


def test_sync_auto_persists_then_restarts_after_success(tmp_path, monkeypatch):
    with _auto_sync_seams(tmp_path, monkeypatch, saved_policy=False) as recorded:
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.OK
    assert recorded == [('write', True), ('restart', None)]


def test_sync_auto_restart_failure_restores_prior_policy(tmp_path, monkeypatch, capsys):
    with _auto_sync_seams(tmp_path, monkeypatch, restart_rc=exit_codes.FAILED) as recorded:
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.FAILED
    assert recorded == [
        ('write', True),
        ('restart', None),
        ('restore', b'prior-policy'),
    ]
    rendered = capsys.readouterr().out
    assert 'did not become active' in rendered or 'prior policy' in rendered


def test_sync_auto_restart_failure_restores_a_corrupt_policy_byte_for_byte(
    tmp_path, monkeypatch,
):
    from daecore.daemon.sync_policy import sync_policy_path

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    original = b'{operator-owned-but-unreadable\r\n'
    sync_policy_path().write_bytes(original)
    with (
        patch('daecore.sync.catchup.catch_up_all', return_value=[]),
        patch('daecore.cli.commands.sync._daemon_running', return_value=True),
        patch(
            'daecore.cli.commands.restart.cmd_restart',
            return_value=exit_codes.FAILED,
        ),
    ):
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.FAILED
    assert sync_policy_path().read_bytes() == original


def test_sync_auto_does_not_start_a_stopped_daemon(tmp_path, monkeypatch):
    with _auto_sync_seams(tmp_path, monkeypatch, saved_policy=False, daemon_alive=False) as recorded:
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.OK
    assert recorded == [('write', True)]


def test_sync_off_writes_policy_without_catch_up(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    with (
        patch('daecore.sync.catchup.catch_up_all') as catch_up,
        patch('daecore.cli.commands.sync._daemon_running', return_value=True),
        patch(
            'daecore.daemon.sync_policy.replace_sync_policy',
            return_value=SyncPolicyWrite(
                policy=SyncPolicy(automatic=False, source='operator'),
                preimage=None,
                previous=SyncPolicy(automatic=True, source='default'),
                previous_readable=True,
            ),
        ) as write_policy,
        patch('daecore.cli.commands.restart.cmd_restart', return_value=exit_codes.OK) as restart,
        patch(
            'daecore.sync.snapshot.load_source_snapshot',
            return_value=SimpleNamespace(sources=(), pending_unknown=False),
        ),
    ):
        rc = cmd_sync(_args('off'))

    assert rc == exit_codes.OK
    catch_up.assert_not_called()
    write_policy.assert_called_once_with(automatic=False)
    restart.assert_called_once()


def test_default_on_policy_does_not_write_a_file(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    policy = read_sync_policy()
    assert policy.automatic is True
    assert policy.source == 'default'
    assert not (home / 'sync-policy.json').exists()


def test_unreadable_policy_fails_closed(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    (home / 'sync-policy.json').write_text('{not json', encoding='utf-8')
    with pytest.raises(SyncPolicyError):
        read_sync_policy()


def test_json_policy_restart_keeps_human_progress_off_stdout(capsys):
    from daecore.cli.commands.sync import _restart

    def rendered_restart(_args):
        print('human restart progress')
        return exit_codes.OK

    with patch(
        'daecore.cli.commands.restart.cmd_restart',
        side_effect=rendered_restart,
    ):
        rc = _restart(_args('auto', json_mode=True))

    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    assert captured.out == ''
    assert 'human restart progress' in captured.err
