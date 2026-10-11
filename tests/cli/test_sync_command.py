from __future__ import annotations

import argparse
import dataclasses
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore import exit_codes
from daecore.cli.commands.sync import cmd_sync
from daecore.cli.dispatch import _validate_sync_args
from daecore.cli.handlers import _build_command_handlers
from daecore.cli.parser import build_parser
from daecore.daemon.sync_policy import (
    SyncPolicy,
    SyncPolicyError,
    SyncPolicyWrite,
    read_sync_policy,
)


def _args(
    mode: str = 'manual',
    *,
    action: str | None = None,
    source_ref: str | None = None,
    json_mode: bool = False,
    dry_run: bool = False,
    yes: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        sync_mode=mode,
        sync_action=action,
        source_ref=source_ref,
        json=json_mode,
        dry_run=dry_run,
        yes=yes,
    )


def _entry(workspace_id='ws-one', source_ref='demo@aaaaaaaa', display_name='demo'):
    return SimpleNamespace(
        workspace_id=workspace_id,
        source_ref=source_ref,
        display_name=display_name,
        disabled=False,
        root_path='C:/tmp/demo',
    )


@contextmanager
def _catchup_home(tmp_path, monkeypatch, *, entries=None, native=()):
    from daecore.sync.identity import consent_identity_fields

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    workspace = _entry() if entries is None else None
    enabled = tuple(entries) if entries is not None else ((workspace,) if workspace else ())
    registry = SimpleNamespace(
        workspaces=enabled,
        enabled_workspaces=lambda: enabled,
    )
    consent = {
        source.consent_key: {
            'enabled': True,
            **consent_identity_fields(kind=source.kind, consent_key=source.consent_key),
        }
        for source in native
    }
    with (
        patch('daecore.workspace.registry.load_registry', return_value=registry),
        patch(
            'daecore.config.load_config',
            return_value=SimpleNamespace(index_path=str(tmp_path / 'index.db'), embedder_model='test-embedder'),
        ),
        patch('daecore.config.hard_refresh_required', return_value=False),
        patch(
            'daecore.memory.native_import.discover_native_memory_sources',
            return_value=list(native),
        ),
        patch(
            'daecore.memory.native_import.select_consented_native_memory_sources',
            return_value=list(native),
        ),
        patch('daecore.memory.consent.consent_state', return_value=consent),
        patch('daecore.sync.catchup.persist_native_discovery'),
    ):
        yield registry


def test_sync_parser_defaults_and_removed_flags_are_unparseable():
    parser = build_parser()

    bare = parser.parse_args(['sync'])
    assert (bare.sync_mode, bare.sync_action, bare.source_ref) == ('manual', None, None)
    assert parser.parse_args(['sync', '--auto']).sync_mode == 'auto'
    assert parser.parse_args(['sync', '--off']).sync_mode == 'off'
    assert parser.parse_args(['sync', 'status']).sync_action == 'status'
    assert parser.parse_args(['sync', 'connect', 'codex']).source_ref == 'codex'
    assert parser.parse_args(['sync', 'disconnect', 'codex']).sync_action == 'disconnect'
    assert 'sync' in _build_command_handlers()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(['sync', '--auto', '--off'])
    assert exc.value.code == exit_codes.USAGE
    for removed in ('--status', '--connect', '--disconnect'):
        with pytest.raises(SystemExit) as removed_exc:
            parser.parse_args(['sync', removed])
        assert removed_exc.value.code == exit_codes.USAGE


def test_sync_validation_rejects_illegal_combinations():
    parser = build_parser()
    args = parser.parse_args(['sync', 'status', '--auto'])
    with pytest.raises(SystemExit) as exc:
        _validate_sync_args(parser, args)
    assert exc.value.code == exit_codes.USAGE
    args = parser.parse_args(['sync', 'connect'])
    with pytest.raises(SystemExit):
        _validate_sync_args(parser, args)
    args = parser.parse_args(['sync', '--dry-run'])
    with pytest.raises(SystemExit):
        _validate_sync_args(parser, args)


def test_bare_sync_does_not_restart_and_does_not_write_policy(
    tmp_path, monkeypatch,
):
    refresh_calls = []
    with (
        _catchup_home(tmp_path, monkeypatch),
        patch(
            'daecore.cli.commands.retrieval.refresh.cmd_refresh',
            side_effect=lambda child: refresh_calls.append(child) or exit_codes.OK,
        ),
        patch('daecore.cli.commands.restart.cmd_restart') as restart,
        patch('daecore.daemon.sync_policy.replace_sync_policy') as write_policy,
        patch(
            'daecore.memory.native_import.discover_native_memory_sources',
            return_value=[],
        ) as discover,
        patch('daecore.sync.catchup.persist_native_discovery') as persist,
    ):
        rc = cmd_sync(_args())

    assert rc == exit_codes.OK
    assert refresh_calls[0].cold is False
    assert refresh_calls[0]._workspace_id == 'ws-one'
    assert refresh_calls[0]._skip_daemon_restart is True
    restart.assert_not_called()
    write_policy.assert_not_called()
    discover.assert_called_once_with(include_empty=True)
    persist.assert_called_once()
    assert persist.call_args.kwargs['complete_scan'] is True


def test_bare_sync_reports_new_sources_without_granting_consent(
    tmp_path,
    monkeypatch,
    capsys,
):
    source = SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=tmp_path / 'codex' / 'memories',
        files=(),
    )
    discovered = SimpleNamespace(
        consent_key='imported:codex',
        source_ref='codex',
    )
    with (
        _catchup_home(tmp_path, monkeypatch, entries=()),
        patch(
            'daecore.memory.native_import.discover_native_memory_sources',
            return_value=[source],
        ),
        patch(
            'daecore.memory.native_import.select_consented_native_memory_sources',
            return_value=[],
        ),
        patch(
            'daecore.sync.catchup.persist_native_discovery',
            return_value=(discovered,),
        ),
    ):
        rc = cmd_sync(_args())

    rendered = capsys.readouterr()
    assert rc == exit_codes.OK
    assert 'additional sources are available' in rendered.out
    assert 'native codex' in rendered.out
    assert 'daecore sync connect codex' in rendered.err


def test_empty_registry_catch_up_is_success(tmp_path, monkeypatch):
    with (
        _catchup_home(tmp_path, monkeypatch, entries=()),
        patch(
            'daecore.cli.commands.retrieval.refresh.cmd_refresh',
            side_effect=AssertionError('no corpus exists to refresh'),
        ),
        patch('daecore.daemon.sync_policy.replace_sync_policy') as write_policy,
        patch('daecore.cli.commands.restart.cmd_restart') as restart,
    ):
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.OK
    write_policy.assert_called_once_with(automatic=True)
    restart.assert_not_called()


def test_native_configuration_failure_preserves_discovered_unconnected_sources(
    tmp_path, monkeypatch, capsys,
):
    source = SimpleNamespace(kind='codex', consent_key='imported:codex')
    available = SimpleNamespace(consent_key='imported:claude', source_ref='claude')
    with (
        _catchup_home(tmp_path, monkeypatch, entries=(), native=(source,)),
        patch('daecore.sync.catchup.persist_native_discovery', return_value=(available,)),
        patch('daecore.config.load_config', side_effect=ValueError('unreadable config')),
    ):
        rc = cmd_sync(_args(json_mode=True))

    payload = json.loads(capsys.readouterr().out)
    assert rc == exit_codes.FAILED
    lanes = {row['lane_id']: row for row in payload['lanes']}
    assert lanes['imported:claude']['applicable'] is False
    assert lanes['imported:claude']['next_action'] == 'daecore sync connect claude'
    assert lanes['native-config']['ok'] is False
    assert lanes['native-config']['detail'] == 'unreadable config'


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
            'daecore.memory.native_import.import_native_memory_sources',
            return_value=SimpleNamespace(errors=(), records_imported=1, records_updated=0),
        ),
        patch('daecore.daemon.sync_policy.replace_sync_policy') as write_policy,
        patch('daecore.cli.commands.restart.cmd_restart') as restart,
    ):
        rc = cmd_sync(_args('auto'))

    assert rc == exit_codes.PARTIAL
    write_policy.assert_not_called()
    restart.assert_not_called()
    rendered = capsys.readouterr()
    assert 'only some applicable sources synchronized' in (rendered.out + rendered.err)


@pytest.mark.parametrize('json_mode', [False, True], ids=['human', 'json'])
def test_a_native_item_too_large_to_mirror_warns_without_failing_the_sync(
    tmp_path, monkeypatch, capsys, json_mode,
):
    from daecore.memory.native_import import NativeImportReport, SkippedItem

    native = SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=tmp_path / 'codex',
        readable=True,
    )
    skipped = SkippedItem(tmp_path / 'codex' / 'raw_memories.md', 'over the 16777216-byte limit for one file')
    with (
        _catchup_home(tmp_path, monkeypatch, native=(native,)),
        patch(
            'daecore.cli.commands.retrieval.refresh.cmd_refresh',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.memory.native_import.import_native_memory_sources',
            return_value=NativeImportReport(skipped=[skipped]),
        ),
    ):
        assert cmd_sync(_args(json_mode=json_mode)) == exit_codes.OK

    out = capsys.readouterr().out
    if json_mode:
        payload = json.loads(out)
        # Lanes gained `warnings`: the exact machine contract is at version 2.
        assert payload['schema_version'] == 2
        [lane] = [lane for lane in payload['lanes'] if lane['lane_id'] == 'imported:codex']
        assert (lane['ok'], lane['detail'], lane['warnings']) == (True, 'current', [f'skipped {skipped}'])
    else:
        assert 'skipped' in out and 'raw_memories.md' in out


def test_hard_refresh_is_one_failed_corpus_lane(tmp_path, monkeypatch, capsys):
    with (
        _catchup_home(tmp_path, monkeypatch),
        patch('daecore.config.hard_refresh_required', return_value=True),
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh') as refresh,
    ):
        rc = cmd_sync(_args())

    assert rc == exit_codes.FAILED
    refresh.assert_not_called()
    rendered = capsys.readouterr().err
    assert 'hard configuration change' in rendered or 'configuration' in rendered
    assert 'daecore refresh --all' in rendered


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
            side_effect=lambda _a: recorded.append(('restart', None)) or restart_rc,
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
    rendered = capsys.readouterr().err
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


def test_status_is_read_only(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    with (
        patch('daecore.workspace.registry.load_registry', return_value=SimpleNamespace(workspaces=())),
        patch('daecore.memory.consent.consent_state', return_value={}),
        patch('daecore.sync.discovery.read_native_discovery', return_value=()),
        patch('daecore.daemon.status.build_snapshot', return_value={'alive': False}),
        patch('daecore.sync.discovery.persist_native_discovery') as persist,
        patch('daecore.daemon.sync_policy.replace_sync_policy') as write_policy,
        patch('daecore.memory.native_import.discover_native_memory_sources') as discover,
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh') as refresh,
    ):
        rc = cmd_sync(_args(action='status'))

    assert rc == exit_codes.OK
    persist.assert_not_called()
    write_policy.assert_not_called()
    discover.assert_not_called()
    refresh.assert_not_called()
    assert not (tmp_path / 'home' / 'sync-policy.json').exists()


def test_status_intentionally_off_stays_ok_when_pending_is_unknown(
    tmp_path, monkeypatch,
):
    from daecore.sync.snapshot import SourceSnapshot

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    snapshot = SourceSnapshot(
        policy=SyncPolicy(automatic=False, source='operator'),
        policy_readable=True,
        daemon_alive=False,
        watcher={'corpus': {'state': 'not_running'}},
        sources=(),
        pending_unknown=True,
        generated_at='2026-08-29T00:00:00+00:00',
    )
    with patch('daecore.sync.snapshot.load_source_snapshot', return_value=snapshot):
        rc = cmd_sync(_args(action='status'))
    assert rc == exit_codes.OK


def test_status_names_native_items_the_daemon_could_not_mirror(tmp_path, monkeypatch, capsys):
    from daecore.sync.snapshot import SourceSnapshot

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    snapshot = SourceSnapshot(
        policy=SyncPolicy(automatic=True, source='operator'),
        policy_readable=True,
        daemon_alive=True,
        watcher={'native_memory': {
            'state': 'active', 'skipped': ['C:/memories/raw_memories.md: passage 3 is too large'],
            'skipped_count': 4,
        }},
        sources=(),
        pending_unknown=False,
        generated_at='2026-10-09T00:00:00+00:00',
    )
    with patch('daecore.sync.snapshot.load_source_snapshot', return_value=snapshot):
        rc = cmd_sync(_args(action='status'))

    out = capsys.readouterr().out
    # A size refusal is a warning: syncing again cannot repair it.
    assert rc == exit_codes.OK
    assert 'raw_memories.md: passage 3 is too large' in out
    assert '3 more not shown' in out


@pytest.mark.parametrize(('given_up_count', 'record_unreadable', 'exit_code'), [
    (0, False, exit_codes.OK), (3, False, exit_codes.DRIFT), (0, True, exit_codes.DRIFT),
])
def test_status_names_workspace_admission_and_corpus_files_the_daemon_gave_up_on(
    tmp_path, monkeypatch, capsys, given_up_count, record_unreadable, exit_code,
):
    from daecore.sync.snapshot import SourceRecord, SourceSnapshot

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    workspace = SourceRecord(
        source_id='ws-test', source_ref='notes', kind='corpus', family='workspace', workspace_id='ws-test',
        display_attribution='notes', paths=(str(tmp_path),), consent='not_applicable', enabled='enabled',
        availability='available', lifecycle='current', last_reconciled_at=None, imported_count=None,
        indexed_count=None, watcher={'state': 'active', 'family': 'corpus'}, repair=None,
    )
    snapshot = SourceSnapshot(
        policy=SyncPolicy(automatic=True, source='operator'),
        policy_readable=True,
        daemon_alive=True,
        watcher={'corpus': {
            'state': 'active', 'queue_depth': 0, 'inflight': 0, 'dirty_scopes': 0, 'blocked_scopes': 0,
            'worker_running': True, 'readmission_pending': ['ws-test'], 'readmission_pending_count': 1,
            'given_up_paths': ['C:/notes/broken.md'] if given_up_count else [], 'given_up_count': given_up_count,
            'given_up_record_unreadable': record_unreadable,
        }},
        sources=(workspace,),
        pending_unknown=False,
        generated_at='2026-10-09T00:00:00+00:00',
    )
    with patch('daecore.sync.snapshot.load_source_snapshot', return_value=snapshot):
        rc = cmd_sync(_args(action='status'))

    out = capsys.readouterr().out
    # Admission again heals itself; a file the daemon gave up on stays stale until it changes.
    assert rc == exit_code
    assert '1 workspace(s) being admitted again' in out
    assert ('C:/notes/broken.md' in out, '2 more not shown' in out) == (bool(given_up_count),) * 2
    # A record the daemon cannot read may name more such files.
    assert ('record could not be read' in out) == record_unreadable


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
    with (
        patch('daecore.sync.consent.plan_connect', return_value=plan),
        patch('daecore.cli.commands.sync._approve_plan', return_value=False),
        patch('daecore.sync.consent.apply_connect') as apply_connect,
    ):
        rc = cmd_sync(_args(action='connect', source_ref='codex'))

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert 'JSON' not in captured.err
    assert 'left unchanged' in captured.err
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
    assert 'Connect codex' not in captured.out
    assert 'Connect codex' in captured.err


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


@dataclasses.dataclass(frozen=True)
class _ResolvedWorkspace:
    workspace_id: str
    index_path: str = ''
    is_global: bool = False


@contextmanager
def _served_index(*, current=True, mismatched=(), unresolved=(), unresolvable=()):
    """A served index that matches every workspace except the ones named."""
    def resolve(entry, **_kwargs):
        if entry.workspace_id in unresolved:
            raise OSError('workspace settings cannot be read')
        return None if entry.workspace_id in unresolvable else _ResolvedWorkspace(entry.workspace_id)

    with (
        patch('daecore.retrieval.freshness.index_contracts_current', return_value=current),
        patch('daecore.retrieval.workspace_resolution.resolve_workspace_config', side_effect=resolve),
        patch(
            'daecore.retrieval.freshness.workspace_matches_index',
            side_effect=lambda config: config.workspace_id not in mismatched,
        ),
    ):
        yield

def _record_given_up(tmp_path, scopes) -> None:
    record = tmp_path / 'home' / 'watcher-given-up.json'
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(scopes if isinstance(scopes, str) else json.dumps({'schema_version': 1, 'scopes': scopes}),
                      encoding='utf-8')


def _two_workspaces():
    return _entry('ws-a', 'alpha@aaaaaaaa', 'alpha'), _entry('ws-b', 'beta@bbbbbbbb', 'beta')


def test_sync_rebuilds_nothing_when_the_index_matches_every_workspace(tmp_path, monkeypatch):
    with (
        _catchup_home(tmp_path, monkeypatch, entries=_two_workspaces()),
        _served_index(),
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh', side_effect=AssertionError('nothing to rebuild')),
    ):
        assert cmd_sync(_args()) == exit_codes.OK


@pytest.mark.parametrize('reason', ['mismatched', 'unresolved', 'unresolvable', 'given-up'])
def test_sync_refreshes_only_the_workspace_the_index_does_not_match(tmp_path, monkeypatch, reason):
    refreshed = []
    with (
        _catchup_home(tmp_path, monkeypatch, entries=_two_workspaces()),
        _served_index(**({} if reason == 'given-up' else {reason: {'ws-b'}})),
        patch(
            'daecore.cli.commands.retrieval.refresh.cmd_refresh',
            side_effect=lambda child: refreshed.append(child) or exit_codes.OK,
        ),
    ):
        if reason == 'given-up':
            _record_given_up(tmp_path, {'ws-a': [], 'ws-b': ['C:/beta/docs/a.md']})
        assert cmd_sync(_args()) == exit_codes.OK

    assert [(child.rebuild_global, child._workspace_id, child.cold) for child in refreshed] == [(False, 'ws-b', False)]


@pytest.mark.parametrize('cause', ['two-mismatched', 'index-not-current', 'unreadable-record', 'wildcard-record'])
def test_sync_catches_up_several_workspaces_in_one_build(tmp_path, monkeypatch, cause):
    refreshed = []
    with (
        _catchup_home(tmp_path, monkeypatch, entries=_two_workspaces()),
        _served_index(
            current=cause != 'index-not-current',
            mismatched={'ws-a', 'ws-b'} if cause == 'two-mismatched' else (),
        ),
        patch(
            'daecore.cli.commands.retrieval.refresh.cmd_refresh',
            side_effect=lambda child: refreshed.append(child) or exit_codes.OK,
        ),
    ):
        if cause == 'unreadable-record':
            _record_given_up(tmp_path, '{"schema_version": 1, "scopes": ')
        if cause == 'wildcard-record':
            _record_given_up(tmp_path, {'*': ['C:/beta/docs/a.md']})
        assert cmd_sync(_args()) == exit_codes.OK

    assert [(child.rebuild_global, child._workspace_id, child.cold) for child in refreshed] == [(True, None, False)]


def test_independent_lanes_return_partial_when_one_fails(tmp_path, monkeypatch):
    with (
        _catchup_home(tmp_path, monkeypatch, entries=_two_workspaces()),
        _served_index(mismatched={'ws-b'}),
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh', return_value=exit_codes.FAILED),
    ):
        rc = cmd_sync(_args())

    assert rc == exit_codes.PARTIAL


def test_unconsented_discovery_does_not_turn_total_failure_into_partial():
    from daecore.cli.commands.sync import _lanes_to_result
    from daecore.sync.result import LaneResult

    result = _lanes_to_result(
        'manual',
        [
            LaneResult(
                lane_id='ws-a', family='corpus', source_ref='alpha',
                ok=False, detail='failed', repair='daecore refresh',
            ),
            LaneResult(
                lane_id='new-agent', family='native', source_ref='codex',
                ok=True, detail='available; not connected',
                next_action='daecore sync connect codex', applicable=False,
            ),
        ],
        success='sources are current',
    )

    assert result.exit_code == exit_codes.FAILED


def test_json_manual_sync_routes_workspace_refresh_progress_to_stderr(
    capsys,
):
    entry = SimpleNamespace(workspace_id='ws-test', source_ref='workspace@abcd1234')
    registry = SimpleNamespace(enabled_workspaces=lambda: (entry,))

    def noisy_refresh(_args):
        print('workspace refresh progress')
        return exit_codes.OK

    with (
        patch('daecore.workspace.registry.load_registry', return_value=registry),
        patch('daecore.config.load_config', return_value=object()),
        patch('daecore.config.hard_refresh_required', return_value=False),
        patch(
            'daecore.cli.commands.retrieval.refresh.cmd_refresh',
            side_effect=noisy_refresh,
        ),
        patch('daecore.sync.catchup._catch_up_native', return_value=[]),
    ):
        rc = cmd_sync(_args(json_mode=True))

    rendered = capsys.readouterr()
    assert rc == exit_codes.OK
    assert json.loads(rendered.out)['ok'] is True
    assert 'workspace refresh progress' not in rendered.out
    assert 'workspace refresh progress' in rendered.err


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
