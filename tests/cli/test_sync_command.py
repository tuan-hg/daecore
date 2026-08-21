from __future__ import annotations

import argparse
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest

from daecore.cli import exit_codes
from daecore.cli.parser import _build_command_handlers, build_parser
from daecore.cli.sync_commands import cmd_sync
from daecore.daemon.sync_policy import SyncPolicyError


def _args(mode: str = 'manual') -> argparse.Namespace:
    return argparse.Namespace(sync_mode=mode, config=None)


@contextmanager
def _registered_workspace():
    """Keep catch-up tests independent of the developer machine's registry."""
    with (
        patch(
            'daecore.workspace.registry.load_registry',
            return_value=SimpleNamespace(enabled_workspaces=lambda: (object(),)),
        ),
        patch(
            'daecore.config.load_config',
            return_value=SimpleNamespace(index_path='index.db'),
        ),
        patch(
            'daecore.config.application.hard_refresh_required',
            return_value=False,
        ),
    ):
        yield


def test_sync_parser_defaults_to_manual_and_modes_are_exclusive():
    parser = build_parser()

    assert parser.parse_args(['sync']).sync_mode == 'manual'
    assert parser.parse_args(['sync', '--auto']).sync_mode == 'auto'
    assert parser.parse_args(['sync', '--off']).sync_mode == 'off'
    assert parser.parse_args(['sync', '--status']).sync_mode == 'status'
    assert 'sync' in _build_command_handlers()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(['sync', '--auto', '--off'])
    assert exc.value.code == exit_codes.USAGE


def test_bare_sync_reconciles_corpus_then_native_memory():
    order = []
    refresh_calls = []
    with (
        _registered_workspace(),
        patch(
            'daecore.cli.retrieval_commands.refresh.cmd_refresh',
            side_effect=lambda child: (
                refresh_calls.append(child),
                order.append('corpus'),
                exit_codes.OK,
            )[-1],
        ),
        patch(
            'daecore.cli.memory_commands.verbs.cmd_memory_sync_native',
            side_effect=lambda _args: order.append('native') or exit_codes.OK,
        ),
        patch('daecore.cli.restart_commands.cmd_restart') as restart,
        patch('daecore.daemon.sync_policy.write_sync_policy') as write_policy,
    ):
        rc = cmd_sync(_args())

    assert rc == exit_codes.OK
    assert order == ['corpus', 'native']
    assert refresh_calls[0].cold is False
    restart.assert_not_called()
    write_policy.assert_not_called()


def test_fresh_install_treats_an_empty_workspace_registry_as_caught_up():
    with (
        patch(
            'daecore.workspace.registry.load_registry',
            return_value=SimpleNamespace(enabled_workspaces=lambda: ()),
        ),
        patch(
            'daecore.cli.retrieval_commands.refresh.cmd_refresh',
            side_effect=AssertionError('no corpus exists to refresh'),
        ),
        patch(
            'daecore.cli.memory_commands.verbs.cmd_memory_sync_native',
            return_value=exit_codes.OK,
        ) as native,
        patch('daecore.cli.restart_commands.cmd_restart', return_value=exit_codes.OK),
        patch(
            'daecore.daemon.sync_policy.read_sync_policy',
            return_value=SimpleNamespace(automatic=True),
        ),
        patch('daecore.daemon.sync_policy.write_sync_policy') as write_policy,
    ):
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.OK
    native.assert_called_once()
    write_policy.assert_called_once_with(automatic=True)


def test_sync_auto_enables_only_after_every_source_catches_up(capsys):
    with (
        _registered_workspace(),
        patch(
            'daecore.cli.retrieval_commands.refresh.cmd_refresh',
            return_value=exit_codes.FAILED,
        ),
        patch(
            'daecore.cli.memory_commands.verbs.cmd_memory_sync_native',
        ) as native,
        patch('daecore.daemon.sync_policy.write_sync_policy') as write_policy,
        patch('daecore.cli.restart_commands.cmd_restart') as restart,
    ):
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.FAILED
    native.assert_not_called()
    write_policy.assert_not_called()
    restart.assert_not_called()
    rendered = capsys.readouterr()
    assert 'corpus' in (rendered.out + rendered.err).lower()
    assert 'daecore refresh --all' in rendered.err


def test_sync_refuses_to_hide_a_hard_swap_behind_catch_up(capsys):
    with (
        _registered_workspace(),
        patch(
            'daecore.config.application.hard_refresh_required',
            return_value=True,
        ),
        patch(
            'daecore.cli.retrieval_commands.refresh.cmd_refresh',
        ) as refresh,
        patch(
            'daecore.cli.memory_commands.verbs.cmd_memory_sync_native',
        ) as native,
    ):
        rc = cmd_sync(_args())

    assert rc == exit_codes.FAILED
    refresh.assert_not_called()
    native.assert_not_called()
    rendered = capsys.readouterr().err
    assert 'configuration did not synchronize' in rendered
    assert 'daecore refresh' in rendered


@pytest.mark.parametrize(('mode', 'said', 'unsaid'), [
    ('manual', 'native memory was not attempted', 'automatic-sync policy'),
    ('auto', 'saved automatic-sync policy was not changed', 'was not enabled'),
])
def test_a_failed_sync_reports_only_what_the_operator_asked_about(capsys, mode, said, unsaid):
    """A catch-up never mentioned the policy; a mode change is all about it."""
    with (
        _registered_workspace(),
        patch('daecore.cli.retrieval_commands.refresh.cmd_refresh', return_value=exit_codes.FAILED),
        patch('daecore.daemon.sync_policy.write_sync_policy') as write_policy,
    ):
        assert cmd_sync(_args(mode)) == exit_codes.FAILED
    write_policy.assert_not_called()
    rendered = capsys.readouterr().err
    assert said in rendered
    assert unsaid not in rendered
def test_sync_auto_persists_then_restarts_after_success():
    events = []
    with (
        _registered_workspace(),
        patch(
            'daecore.cli.retrieval_commands.refresh.cmd_refresh',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.cli.memory_commands.verbs.cmd_memory_sync_native',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.daemon.sync_policy.read_sync_policy',
            return_value=SimpleNamespace(automatic=False),
        ),
        patch(
            'daecore.daemon.sync_policy.write_sync_policy',
            side_effect=lambda **kwargs: events.append(('write', kwargs['automatic'])),
        ) as write_policy,
        patch(
            'daecore.cli.restart_commands.cmd_restart',
            side_effect=lambda _args: events.append(('restart', None)) or exit_codes.OK,
        ),
    ):
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.OK
    assert events == [('write', True), ('restart', None)]
    assert write_policy.call_args_list == [call(automatic=True)]


def test_sync_auto_repairs_an_unreadable_policy_after_catch_up():
    writes = []
    with (
        _registered_workspace(),
        patch(
            'daecore.cli.retrieval_commands.refresh.cmd_refresh',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.cli.memory_commands.verbs.cmd_memory_sync_native',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.daemon.sync_policy.read_sync_policy',
            side_effect=SyncPolicyError('broken JSON'),
        ),
        patch(
            'daecore.daemon.sync_policy.write_sync_policy',
            side_effect=lambda **kwargs: writes.append(kwargs['automatic']),
        ),
        patch(
            'daecore.cli.restart_commands.cmd_restart',
            return_value=exit_codes.OK,
        ),
    ):
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.OK
    assert writes == [True]


def test_sync_auto_restart_failure_restores_effective_off_state(capsys):
    writes = []
    with (
        _registered_workspace(),
        patch(
            'daecore.cli.retrieval_commands.refresh.cmd_refresh',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.cli.memory_commands.verbs.cmd_memory_sync_native',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.daemon.sync_policy.read_sync_policy',
            side_effect=SyncPolicyError('broken JSON'),
        ),
        patch(
            'daecore.daemon.sync_policy.write_sync_policy',
            side_effect=lambda **kwargs: writes.append(kwargs['automatic']),
        ),
        patch(
            'daecore.cli.restart_commands.cmd_restart',
            return_value=exit_codes.FAILED,
        ),
    ):
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.FAILED
    assert writes == [True, False]
    assert 'off state was restored' in capsys.readouterr().err


def test_sync_off_disables_background_work_without_running_a_sync():
    with (
        patch('daecore.cli.sync_commands._catch_up') as catch_up,
        patch('daecore.cli.sync_commands._daemon_running', return_value=True),
        patch('daecore.daemon.sync_policy.write_sync_policy') as write_policy,
        patch(
            'daecore.cli.restart_commands.cmd_restart',
            return_value=exit_codes.OK,
        ) as restart,
    ):
        rc = cmd_sync(_args('off'))

    assert rc == exit_codes.OK
    catch_up.assert_not_called()
    write_policy.assert_called_once_with(automatic=False)
    restart.assert_called_once()


def test_sync_off_restart_failure_renders_as_failure(capsys):
    with (
        patch('daecore.cli.sync_commands._catch_up') as catch_up,
        patch('daecore.cli.sync_commands._daemon_running', return_value=True),
        patch('daecore.daemon.sync_policy.write_sync_policy'),
        patch(
            'daecore.cli.restart_commands.cmd_restart',
            return_value=exit_codes.FAILED,
        ),
    ):
        rc = cmd_sync(_args('off'))

    assert rc == exit_codes.FAILED
    catch_up.assert_not_called()
    rendered = capsys.readouterr().err
    assert '✗' in rendered
    assert '▲' not in rendered


def test_sync_status_reads_durable_pauses_while_daemon_is_down(
    tmp_path, monkeypatch, capsys,
):
    from daecore.server.watcher_state import latch_corpus_pause

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    latch_corpus_pause(
        scope='*',
        reason='global_config_invalid',
        detail='invalid authority',
        required_action='fix ~/.daecore/daecore.toml and save it',
    )
    with (
        patch(
            'daecore.daemon.sync_policy.read_sync_policy',
            return_value=SimpleNamespace(automatic=True, source='default'),
        ),
        patch(
            'daecore.daemon.status.build_snapshot',
            return_value={'alive': False},
        ),
    ):
        rc = cmd_sync(_args('status'))

    rendered = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'paused workspaces' in rendered
    assert '1' in rendered
    assert 'fix ~/.daecore/daecore.toml and save it' in rendered


def test_sync_status_lists_each_recovery_action_without_truncating(
    monkeypatch, capsys,
):
    monkeypatch.setenv('COLUMNS', '60')
    actions = [
        'fix ~/.daecore/daecore.toml and save it',
        'repair the automatic-sync policy with daecore sync --off',
        'run daecore sync after restoring C:/workspace-three',
    ]
    snapshot = {
        'alive': True,
        'live_updates': {
            'corpus': {
                'state': 'active',
                'paused_scopes': len(actions),
                'pauses': [
                    {
                        'scope': f'ws-{index}',
                        'reason': 'global_config_custody_failed',
                        'required_action': action,
                    }
                    for index, action in enumerate(actions)
                ],
            },
            'native_memory': {'state': 'active'},
        },
    }
    with (
        patch(
            'daecore.daemon.sync_policy.read_sync_policy',
            return_value=SimpleNamespace(automatic=True, source='operator'),
        ),
        patch('daecore.daemon.status.build_snapshot', return_value=snapshot),
    ):
        rc = cmd_sync(_args('status'))

    rendered = capsys.readouterr().out
    assert rc == exit_codes.OK
    for action in actions:
        assert action in rendered


def test_sync_status_lists_detected_but_unconsented_native_sources(
    tmp_path, monkeypatch, capsys,
):
    """A detected native source without consent is listed with its file
    count and the exact consent command, so discovery is actionable."""
    memories = tmp_path / 'user-home' / '.codex' / 'memories'
    memories.mkdir(parents=True)
    (memories / 'raw_memories.md').write_text('remembered', encoding='utf-8')
    (memories / 'memory_summary.md').write_text('summary', encoding='utf-8')
    monkeypatch.setenv('HOME', str(tmp_path / 'user-home'))
    monkeypatch.setenv('USERPROFILE', str(tmp_path / 'user-home'))
    monkeypatch.delenv('CODEX_HOME', raising=False)
    with (
        patch(
            'daecore.daemon.sync_policy.read_sync_policy',
            return_value=SimpleNamespace(automatic=True, source='default'),
        ),
        patch(
            'daecore.daemon.status.build_snapshot',
            return_value={'alive': False},
        ),
    ):
        rc = cmd_sync(_args('status'))

    rendered = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'unconsented native source' in rendered
    assert 'codex' in rendered
    assert '(2 files)' in rendered
    assert 'daecore memory sync-native --confirm-detected' in rendered


def test_sync_status_omits_consented_sources_from_the_unconsented_list(
    tmp_path, monkeypatch, capsys,
):
    memories = tmp_path / 'user-home' / '.codex' / 'memories'
    memories.mkdir(parents=True)
    (memories / 'raw_memories.md').write_text('remembered', encoding='utf-8')
    monkeypatch.setenv('HOME', str(tmp_path / 'user-home'))
    monkeypatch.setenv('USERPROFILE', str(tmp_path / 'user-home'))
    monkeypatch.delenv('CODEX_HOME', raising=False)
    with (
        patch(
            'daecore.daemon.sync_policy.read_sync_policy',
            return_value=SimpleNamespace(automatic=True, source='default'),
        ),
        patch(
            'daecore.daemon.status.build_snapshot',
            return_value={'alive': False},
        ),
        patch(
            'daecore.memory.native_import.consent_state',
            return_value={'imported:codex': {'enabled': True}},
        ),
    ):
        rc = cmd_sync(_args('status'))

    rendered = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'unconsented native source' not in rendered
