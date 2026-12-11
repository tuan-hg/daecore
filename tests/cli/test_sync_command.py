from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore import exit_codes, term
from daecore.cli.commands.sync import cmd_sync
from daecore.cli.dispatch import _validate_sync_args
from daecore.cli.handlers import _build_command_handlers
from daecore.cli.parser.builder import build_parser
from daecore.daemon.sync_policy import (
    SyncPolicy,
    SyncPolicyError,
    SyncPolicyWrite,
    read_sync_policy,
)
from daecore.memory.native_import import NativeImportReport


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
        availability='catchup',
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
        patch('daecore.sync.discovery.persist_native_discovery'),
    ):
        yield registry


def test_sync_parser_defaults_and_removed_flags_are_unparseable():
    parser = build_parser()

    bare = parser.parse_args(['sync'])
    assert (bare.sync_mode, bare.sync_action, bare.source_ref) == ('manual', None, None)
    assert parser.parse_args(['sync', '--auto']).sync_mode == 'auto'
    assert parser.parse_args(['sync', '--off']).sync_mode == 'off'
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
    args = parser.parse_args(['sync', 'connect', 'codex', '--auto'])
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
            side_effect=lambda child, **_flow: refresh_calls.append(child) or exit_codes.OK,
        ),
        patch('daecore.cli.commands.restart.cmd_restart') as restart,
        patch('daecore.daemon.sync_policy.replace_sync_policy') as write_policy,
        patch(
            'daecore.memory.native_import.discover_native_memory_sources',
            return_value=[],
        ) as discover,
        patch('daecore.sync.discovery.persist_native_discovery') as persist,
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
        paths=(),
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
            'daecore.sync.discovery.persist_native_discovery',
            return_value=(discovered,),
        ),
        # The source as `daecore sources` lists it, which names the row.
        patch('daecore.sync.snapshot.load_source_snapshot', return_value=SimpleNamespace(sources=(
            SimpleNamespace(as_dict=lambda: {'source_id': 'src-codex', 'kind': 'native', 'family': 'codex',
                                             'display_attribution': 'Codex', 'source_ref': 'codex'}),))),
    ):
        rc = cmd_sync(_args())

    rendered = capsys.readouterr()
    assert rc == exit_codes.OK
    # A found source is a choice, not a fault: one row says how to connect it, with no fix line.
    assert 'Codex — found, not connected; `daecore sync connect codex` connects it' in rendered.out
    assert 'native' not in rendered.out and 'fix:' not in rendered.out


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


def test_native_only_sync_imports_under_the_accepted_gpu_reserve(tmp_path, monkeypatch):
    from daecore.inference.memory_budget import gpu_reserve_mb

    native = SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=tmp_path / 'codex',
        readable=True,
    )
    seen = []

    def imported(_config, _sources):
        seen.append(gpu_reserve_mb())
        return NativeImportReport(records_imported=1)

    with (
        _catchup_home(tmp_path, monkeypatch, entries=(), native=(native,)),
        patch(
            'daecore.config.load_authority',
            return_value=SimpleNamespace(raw={'resources': {'gpu_reserve_mb': 96}}),
        ),
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh') as refresh,
        patch('daecore.sync.reattach.import_native_sources', side_effect=imported),
    ):
        rc = cmd_sync(_args())

    assert rc == exit_codes.OK
    refresh.assert_not_called()
    # No corpus refresh ran to apply the setting; the sync command applies it itself.
    assert seen == [96]


@pytest.mark.parametrize('action, mode', [(None, 'manual'), (None, 'auto'), ('connect', 'manual')])
def test_sync_refuses_model_work_when_its_settings_cannot_be_read(tmp_path, monkeypatch, action, mode):
    from daecore.config import AuthorityConfigError

    native = SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=tmp_path / 'codex',
        readable=True,
    )
    with (
        _catchup_home(tmp_path, monkeypatch, entries=(), native=(native,)),
        patch('daecore.config.load_authority', side_effect=AuthorityConfigError('settings unreadable')),
        patch('daecore.sync.reattach.import_native_sources') as imported,
    ):
        # A repair that lands later in the run must not let an import start unpinned.
        rc = cmd_sync(_args(mode, action=action, source_ref='codex', json_mode=True, yes=True))

    assert rc == exit_codes.FAILED
    imported.assert_not_called()


def test_native_configuration_failure_preserves_discovered_unconnected_sources(
    tmp_path, monkeypatch, capsys,
):
    source = SimpleNamespace(
        kind='codex', consent_key='imported:codex', workspace_id=None, files=(),
        path=tmp_path / 'codex' / 'memories', readable=True,
    )
    available = SimpleNamespace(consent_key='imported:claude', source_ref='claude', paths=())
    with (
        _catchup_home(tmp_path, monkeypatch, entries=(), native=(source,)),
        patch('daecore.sync.discovery.persist_native_discovery', return_value=(available,)),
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


def test_sync_connects_a_registered_workspace_before_choosing_what_to_import(tmp_path, monkeypatch):
    from daecore.memory.consent import consent_state
    from daecore.memory.native_import import (
        NativeImportReport,
        NativeMemoryFile,
        NativeMemorySource,
    )
    from daecore.sync import catchup

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    folder = tmp_path / 'claude' / 'memory'
    folder.mkdir(parents=True)
    source = NativeMemorySource(
        'claude-code', folder,
        (NativeMemoryFile(folder / 'feedback_rules.md', 'feedback_rules.md', 'feedback'),),
        'imported:claude-code:sample', workspace_id='ws-sample',
    )
    workspace = SimpleNamespace(workspace_id='ws-sample', display_name='sample')
    registry = SimpleNamespace(workspaces=(workspace,), enabled_workspaces=lambda: (workspace,))
    imported = []

    def record(_config, group):
        imported.extend(group)
        return NativeImportReport()

    with (
        patch('daecore.memory.native_import.discover_native_memory_sources', return_value=[source]),
        patch('daecore.sync.reattach.import_native_sources', record),
        patch('daecore.workspace.registry.load_registry', return_value=registry),
        patch('daecore.config.load_config', return_value=SimpleNamespace()),
    ):
        lanes = catchup._catch_up_native()

    assert consent_state()[source.consent_key]['enabled'] is True
    assert imported == [source]
    assert [lane.ok for lane in lanes] == [True]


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
    skipped = SkippedItem(tmp_path / 'codex' / 'MEMORY.md', 'over the 16777216-byte limit for one file')
    with (
        _catchup_home(tmp_path, monkeypatch, native=(native,)),
        patch(
            'daecore.cli.commands.retrieval.refresh.cmd_refresh',
            return_value=exit_codes.OK,
        ),
        patch(
            'daecore.sync.reattach.import_native_sources',
            return_value=NativeImportReport(skipped=[skipped]),
        ),
    ):
        assert cmd_sync(_args(json_mode=json_mode)) == exit_codes.OK

    out = capsys.readouterr().out
    if json_mode:
        payload = json.loads(out)
        # Lanes carry `warnings`, and the exact machine contract is at version 3.
        assert 'schema_version' not in payload
        [lane] = [lane for lane in payload['lanes'] if lane['lane_id'] == 'imported:codex']
        assert (lane['ok'], lane['detail'], lane['warnings']) == (True, 'current', [f'skipped {skipped}'])
    else:
        assert 'skipped' in out and 'MEMORY.md' in out


@pytest.mark.parametrize('needs_user', [False, True], ids=['transient', 'the-users-choice'])
def test_a_native_lane_offers_another_sync_only_for_an_error_it_can_clear(tmp_path, monkeypatch, capsys, needs_user):
    from daecore.memory.native_import import NativeImportReport

    native = SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None, path=tmp_path / 'codex',
                             readable=True)
    error = ('codex: the agent memory kept from earlier installs carries 2 source identities, so it stays hidden; '
             '`daecore sync disconnect codex` removes it' if needs_user else 'codex: the file is locked')
    report = NativeImportReport(errors=[error], needs_user=[error] if needs_user else [])
    with (
        _catchup_home(tmp_path, monkeypatch, native=(native,)),
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh', return_value=exit_codes.OK),
        patch('daecore.sync.reattach.import_native_sources', return_value=report),
    ):
        assert cmd_sync(_args(json_mode=True)) == exit_codes.PARTIAL

    payload = json.loads(capsys.readouterr().out)
    [lane] = [lane for lane in payload['lanes'] if lane['lane_id'] == 'imported:codex']
    assert (lane['ok'], lane['detail']) == (False, error)
    assert lane['repair'] == (None if needs_user else 'daecore sync')


def test_hard_refresh_is_one_failed_corpus_lane(tmp_path, monkeypatch, capsys):
    with (
        _catchup_home(tmp_path, monkeypatch),
        patch('daecore.config.hard_refresh_required', return_value=True),
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh') as refresh,
    ):
        rc = cmd_sync(_args())

    assert rc == exit_codes.FAILED
    refresh.assert_not_called()
    rows = _rows(capsys.readouterr().out)
    assert '✗ Settings — new settings need every index rebuilt' in rows
    assert 'fix: daecore refresh --all' in rows


def test_a_refresh_that_failed_inside_sync_keeps_its_own_fix(tmp_path, monkeypatch, capsys):
    """The refresh shows its cause and fix; sync then names the workspace once, without a second, different fix."""
    monkeypatch.setenv('NO_COLOR', '1')

    def refresh(*_args, **_kwargs):
        term.step('warn', 'The new index was not switched in', detail='another workspace changed',
                  fix='daecore refresh --all', stream=sys.stdout)
        return exit_codes.FAILED

    with (
        _catchup_home(tmp_path, monkeypatch),
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh', side_effect=refresh),
    ):
        cmd_sync(_args())

    rows = _rows(capsys.readouterr().out)
    assert [row for row in rows if row.startswith('fix:')] == ['fix: daecore refresh --all'], rows
    assert any(row.endswith('— indexing did not finish') for row in rows), rows


@pytest.mark.parametrize(('availability', 'words', 'fix'), [
    ('missing', 'its folder is missing',
     'restore its folder, or run `daecore add <new folder> --reattach demo` if it moved'),
    ('inaccessible', 'its folder cannot be read', 'give your account access to its folder, then run `daecore sync`'),
    ('removing', 'its removal did not finish', 'daecore remove demo'),
])
def test_a_workspace_sync_cannot_reach_names_the_fix_that_can(tmp_path, monkeypatch, capsys, availability, words,
                                                              fix):
    """Running sync again fixes none of these, so the fix names what does, on screen and for agents."""
    monkeypatch.setenv('NO_COLOR', '1')
    entry = SimpleNamespace(**{**vars(_entry()), 'availability': availability})
    with (
        _catchup_home(tmp_path, monkeypatch, entries=(entry,)),
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh') as refresh,
    ):
        cmd_sync(_args())

    rows = _rows(capsys.readouterr().out)
    problem = next(index for index, row in enumerate(rows) if row.endswith(f'— {words}'))
    assert rows[problem + 1] == f'fix: {fix}', rows
    refresh.assert_not_called()


def test_a_workspace_whose_index_stayed_busy_says_so_and_names_sync(tmp_path, monkeypatch, capsys):
    """Daecore's own update did not pause in time; running sync again is the fix."""
    from contextlib import nullcontext
    from dataclasses import dataclass

    from daecore.storage.index.generations import GenerationLeaseHeldError

    @dataclass(frozen=True)
    class Config:
        index_path: str
        embedder_model: str = 'test-embedder'
        repo_root: object = None
        workspace_id: object = None

    def held(*_args, **_kwargs):
        raise GenerationLeaseHeldError('generation lifecycle already active')

    serving = SimpleNamespace(file_turns=SimpleNamespace(check_workspace=held))
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('DAECORE_REFRESH_PRIORITY_WAIT_SEC', '0')
    entry = SimpleNamespace(**{**vars(_entry()), 'availability': 'available'})
    with (
        _catchup_home(tmp_path, monkeypatch, entries=(entry,)),
        patch('daecore.config.load_config', return_value=Config(index_path=str(tmp_path / 'index.db'))),
        patch('daecore.server.lifecycle.ServingContext', lambda _config: nullcontext(serving)),
        patch('daecore.retrieval.embedders.BuildEmbedderLease', lambda **_kw: SimpleNamespace(release=lambda: None)),
    ):
        cmd_sync(_args())

    rows = _rows(capsys.readouterr().out)
    problem = next(index for index, row in enumerate(rows) if row.endswith('— its index stayed busy'))
    assert rows[problem + 1] == 'fix: daecore sync', rows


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


@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
@pytest.mark.parametrize('changed', [(), ('ws-b',), ('ws-a', 'ws-b')], ids=['current', 'one', 'both'])
def test_sync_checks_every_workspace_and_settles_changed_files_without_a_build(tmp_path, changed):
    from contextlib import closing
    from hashlib import sha256

    from daecore.storage.index import connections, file_ledger, pointer
    from tests.indexing.test_ledger_candidate import _note, _Workspaces

    names = ('ws-a', 'ws-b')
    work = _Workspaces(tmp_path, {ws: {'file.md': _note(ws)} for ws in names})
    served = pointer.read_pointer(work.config.index_path)
    expected = {ws: _note(ws + ' edited') if ws in changed else _note(ws) for ws in names}
    for ws in changed:
        work.write(ws, 'file.md', expected[ws])
    with patch('daecore.memory.native_import.discover_native_memory_sources', return_value=[]):
        assert cmd_sync(_args()) == exit_codes.OK
    assert pointer.read_pointer(work.config.index_path) == served
    with closing(connections.open_db_readonly(served.path)) as conn:
        for ws in names:
            row = file_ledger.read_file(conn, ws, 'docs/file.md')
            assert row.verdict_fingerprint == sha256(expected[ws]).hexdigest()
            assert file_ledger.read_workspace(conn, ws).last_full_check_at


@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release', 'isolated_daecore_home')
def test_full_check_and_the_unread_new_file_report_separate_results_until_recovery(tmp_path, monkeypatch):
    from datetime import datetime
    from hashlib import sha256

    from daecore.retrieval import embedders, file_turns
    from daecore.status.sources import build_sources_snapshot
    from tests.indexing.test_sweep import _NOTE, _Embedder, _held_open, _Workspace

    work = _Workspace(tmp_path, {'docs/ready.md': _NOTE})
    key = 'docs/new.md'
    path = work.write(key, _NOTE)
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kw: _Embedder())
    with patch('daecore.memory.native_import.discover_native_memory_sources', return_value=[]):
        with _held_open(path):
            failed = cmd_sync(_args())
        first = work.workspace().last_full_check_at
        row = work.row(key)
        assert first and (row.verdict, row.verdict_fingerprint, row.queued_at) == (None, None, first)
        entry, = build_sources_snapshot(workspace='ws-a', source_path=key)['sources'][0]['decisions']['entries']
        assert (entry['state'], entry['attempt_cause'], entry['since']) == ('not_indexed_yet', 'input_unreadable', first)
        assert failed == exit_codes.FAILED

        monkeypatch.setattr(file_turns, 'utc_now', lambda: datetime.fromisoformat(row.next_attempt_at))
        assert cmd_sync(_args()) == exit_codes.OK
    assert datetime.fromisoformat(work.workspace().last_full_check_at) > datetime.fromisoformat(first)
    entry, = build_sources_snapshot(workspace='ws-a', source_path=key)['sources'][0]['decisions']['entries']
    assert (entry['state'], entry['attempt_cause'], entry['queued_at']) == ('indexed', None, None)
    recovered = work.row(key)
    assert entry['since'] == recovered.verdict_at and recovered.passage_count > 0
    assert recovered.verdict_fingerprint == sha256(_NOTE).hexdigest()


def test_independent_lanes_return_partial_when_one_fails(tmp_path, monkeypatch):
    entries = (_entry('ws-a'), _entry('ws-b'))
    with (
        _catchup_home(tmp_path, monkeypatch, entries=entries),
        patch('daecore.cli.commands.retrieval.refresh.cmd_refresh',
              side_effect=lambda child, **flow: exit_codes.FAILED if child._workspace_id == 'ws-b' else exit_codes.OK),
    ):
        assert cmd_sync(_args()) == exit_codes.PARTIAL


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
    entry = _entry('ws-test', 'workspace@abcd1234')
    registry = SimpleNamespace(enabled_workspaces=lambda: (entry,))

    def noisy_refresh(_args):
        print('workspace refresh progress')
        return exit_codes.OK

    with (
        patch('daecore.workspace.registry.load_registry', return_value=registry),
        patch('daecore.config.load_config', return_value=SimpleNamespace(index_path='index.db', embedder_model='test')),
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


def test_a_sync_that_prints_no_source_row_never_reads_the_source_list(tmp_path, monkeypatch, capsys):
    # Naming a lane reads the source list, so only a lane that prints may cost that wait.
    from daecore.sync.result import LaneResult

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    current = [LaneResult(lane_id='ws-a', family='corpus', source_ref='atlas@0a1b2c3d', ok=True, detail='current')]
    with (
        patch('daecore.sync.catchup.catch_up_all', return_value=current),
        patch('daecore.sync.snapshot.load_source_snapshot') as read_sources,
    ):
        rc = cmd_sync(_args())

    assert rc == exit_codes.OK
    assert not read_sources.called
    assert 'Sources are current' in capsys.readouterr().out


def _codex_plan(tmp_path):
    from daecore.sync.consent import ConnectPlan

    return ConnectPlan(
        source_ref='codex', source_id='src_test', consent_key='imported:codex', kind='codex',
        paths=(str(tmp_path / 'codex'),), segments=((str(tmp_path / 'codex'), ''),), workspace_id=None,
        display_attribution='Codex', already_current=False, mirror_path='Codex mirror', consent_revision='missing',
        fingerprint='fp', file_count=3,
    )


def _rows(text):
    return [' '.join(line.split()) for line in text.splitlines()]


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
