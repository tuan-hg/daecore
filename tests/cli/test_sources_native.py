from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore import exit_codes
from daecore.cli.commands.sources import cmd_sources
from daecore.daemon.sync_policy import SyncPolicy
from daecore.memory.consent import LIFECYCLE_CURRENT
from daecore.sync.snapshot import SourceSnapshot, load_source_snapshot
from daecore.sync.source_records import (
    LIFECYCLE_AVAILABLE,
    LIFECYCLE_UNAVAILABLE,
    LIFECYCLE_UNKNOWN,
    SourceRecord,
)


def _snapshot(*, consent=(), discovery=(), workspaces=(), watcher=None, daemon_alive=True):
    """The real snapshot over faked owners: policy, daemon, registry, consent and discovery."""
    with (
        patch(
            'daecore.sync.snapshot.read_sync_policy',
            return_value=SyncPolicy(automatic=True, source='default'),
        ),
        patch(
            'daecore.daemon.status.build_snapshot',
            return_value={'alive': daemon_alive, 'live_updates': watcher or {}},
        ),
        patch(
            'daecore.workspace.registry.load_registry',
            return_value=SimpleNamespace(workspaces=tuple(workspaces)),
        ),
        patch(
            'daecore.memory.consent.consent_state',
            return_value={entry['consent_key']: entry for entry in consent},
        ),
        patch('daecore.sync.snapshot.read_native_discovery', return_value=tuple(discovery)),
    ):
        return load_source_snapshot()


def _codex_consent(**fields):
    return {
        'consent_key': 'imported:codex',
        'source_id': 'src_test',
        'source_ref': 'codex',
        'kind': 'codex',
        'enabled': True,
        'lifecycle': LIFECYCLE_CURRENT,
        # A known count leaves pending-work evidence to the watcher alone.
        'imported_count': 1,
        **fields,
    }


def _consent_snapshot(
    watcher_state: str,
    *,
    readable: bool = True,
    daemon_alive: bool = True,
    unrecognized: tuple[str, ...] = (),
):
    discovered = SimpleNamespace(
        consent_key='imported:codex',
        source_id='src_test',
        source_ref='codex',
        readable=readable,
        scan_complete=True,
        paths=('C:/native/codex',),
        unrecognized=unrecognized,
    )
    return _snapshot(
        consent=[_codex_consent()],
        discovery=[discovered],
        watcher={'native_memory': {'state': watcher_state}},
        daemon_alive=daemon_alive,
    )


def _consent_record(watcher_state: str, **kwargs):
    (record,) = _consent_snapshot(watcher_state, **kwargs).sources
    return record


def test_unreadable_registry_keeps_native_evidence_and_unknown_consent_has_no_connect_advice():
    from daecore.memory.consent import NativeConsentError

    discovered = SimpleNamespace(
        consent_key='imported:codex', source_id='src_test', source_ref='codex', kind='codex',
        workspace_id=None, readable=True, scan_complete=True, paths=('C:/native/codex',),
        unrecognized=(),
    )
    with (
        patch('daecore.workspace.registry.load_registry', side_effect=ValueError('damaged registry')),
        patch('daecore.sync.snapshot.read_native_discovery', return_value=(discovered,)),
        patch('daecore.memory.consent.consent_state', side_effect=NativeConsentError('damaged consent')),
    ):
        snapshot = load_source_snapshot()
    assert snapshot.sections['workspaces'] == 'damaged registry'
    assert snapshot.sections['consent'] == 'damaged consent'
    assert snapshot.sections['discovery'] is None
    assert len(snapshot.sources) == 1
    source = snapshot.sources[0]
    assert source.source_ref == 'codex' and source.paths == discovered.paths
    assert source.consent == source.enabled == 'unknown'
    assert source.lifecycle == LIFECYCLE_UNKNOWN and source.repair is None


@pytest.mark.parametrize(
    'watcher_state',
    ['disabled', 'not_running', 'partial', 'paused', 'policy_error', 'stopping'],
)
def test_every_nonactive_watcher_state_is_actionable(watcher_state):
    record = _consent_record(watcher_state)

    assert record.lifecycle == LIFECYCLE_UNKNOWN
    assert record.repair == 'daecore sync --auto'


def test_stopped_demand_start_daemon_is_not_a_watcher_fault():
    snapshot = _consent_snapshot('not_running', daemon_alive=False)
    (record,) = snapshot.sources

    assert record.lifecycle == LIFECYCLE_CURRENT
    assert record.repair is None
    assert snapshot.pending_unknown is True
    assert not snapshot.needs_action and snapshot.error is None


def test_a_source_waiting_on_gone_folders_asks_no_repair_of_an_idle_watcher(monkeypatch):
    monkeypatch.setattr('daecore.sync.source_records.waiting_folders', lambda paths: {path: 1.0 for path in paths})
    consent = _codex_consent(source_paths=['C:/gone/memories'], source_segments={'C:/gone/memories': ''})

    (record,) = _snapshot(consent=(consent,), watcher={'native_memory': {'state': 'not_running'}}).sources

    assert record.lifecycle == 'missing' and record.repair is None


def test_live_pending_work_is_visible_without_failing_an_active_worker(capsys):
    record = _consent_record('active')
    watcher = {
        'native_memory': {
            'state': 'active',
            'queue_depth': 2,
            'inflight': 1,
            'dirty_scopes': 0,
            'blocked_scopes': 0,
            'worker_running': True,
        },
    }
    snapshot = SourceSnapshot(
        policy=SyncPolicy(automatic=True, source='persisted'),
        policy_readable=True,
        daemon_alive=True,
        watcher=watcher,
        sources=(record,),
        pending_unknown=False,
        generated_at='2026-08-30T00:00:00Z',
    )

    with patch('daecore.status.sources.load_source_snapshot', return_value=snapshot):
        rc = cmd_sources(SimpleNamespace(json=False))

    assert rc == exit_codes.OK
    rendered = capsys.readouterr().out
    assert 'Agent memory updates' in rendered
    assert '2 queued' in rendered
    assert '1 in progress' in rendered


def test_blocked_live_queue_is_drift_not_ordinary_progress():
    record = _consent_record('active')
    snapshot = SourceSnapshot(
        policy=SyncPolicy(automatic=True, source='persisted'),
        policy_readable=True,
        daemon_alive=True,
        watcher={
            'native_memory': {
                'state': 'active',
                'queue_depth': 1,
                'inflight': 0,
                'dirty_scopes': 0,
                'blocked_scopes': 1,
                'worker_running': True,
            },
        },
        sources=(record,),
        pending_unknown=False,
        generated_at='2026-08-30T00:00:00Z',
    )

    assert snapshot.needs_action


def test_source_unavailability_is_not_hidden_by_a_stopped_watcher():
    record = _consent_record('not_running', readable=False)

    assert record.lifecycle == LIFECYCLE_UNAVAILABLE
    assert record.repair == 'daecore sync'


def test_intentionally_disconnected_source_has_no_reconnect_hint():
    (record,) = _snapshot(
        consent=[_codex_consent(enabled=False, lifecycle='disconnected')],
        watcher={'native_memory': {'state': 'active'}},
    ).sources

    assert record.lifecycle == 'disconnected'
    assert record.repair is None


def test_a_disconnected_folder_keeps_its_reference_in_the_verbose_view(capsys):
    snapshot = _snapshot(
        consent=[_codex_consent(enabled=False, lifecycle='disconnected')],
        watcher={'native_memory': {'state': 'active'}},
    )
    with patch('daecore.status.sources.load_source_snapshot', return_value=snapshot):
        cmd_sources(SimpleNamespace(json=False, verbose=True))

    assert 'reference: codex' in ' '.join(capsys.readouterr().out.split())


def test_sources_does_not_scan_or_advertise_removed_consent_commands(
    tmp_path, monkeypatch, capsys,
) -> None:
    memories = tmp_path / 'user-home' / '.codex' / 'memories'
    memories.mkdir(parents=True)
    (memories / 'MEMORY.md').write_text('remembered', encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('HOME', str(tmp_path / 'user-home'))
    monkeypatch.setenv('USERPROFILE', str(tmp_path / 'user-home'))
    monkeypatch.delenv('CODEX_HOME', raising=False)
    with (
        patch(
            'daecore.workspace.registry.load_registry',
            return_value=SimpleNamespace(workspaces=()),
        ),
        patch(
            'daecore.memory.consent.consent_state',
            return_value={'imported:codex': {
                'enabled': False, 'kind': 'codex', 'lifecycle': 'disconnected',
                'source_id': 'src_' + '1' * 32, 'source_ref': 'codex', 'consent_key': 'imported:codex',
            }},
        ),
        patch('daecore.sync.discovery.read_native_discovery', return_value=()),
        patch('daecore.daemon.status.build_snapshot', return_value={'alive': False}),
        patch('daecore.memory.native_import.discover_native_memory_sources') as discover,
    ):
        rc = cmd_sources(
            SimpleNamespace(json=False)
        )

    rendered = capsys.readouterr().out + capsys.readouterr().err
    assert rc in {exit_codes.OK, exit_codes.DRIFT}
    discover.assert_not_called()
    assert 'daecore memory sync-native' not in rendered


def test_sources_reports_corrupt_consent_as_a_failure_without_crashing(
    tmp_path, monkeypatch, capsys,
):
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'external_imports.json').write_text('{broken', encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(home))
    with (
        patch(
            'daecore.workspace.registry.load_registry',
            return_value=SimpleNamespace(workspaces=()),
        ),
        patch('daecore.sync.discovery.read_native_discovery', return_value=()),
        patch('daecore.daemon.status.build_snapshot', return_value={'alive': False}),
    ):
        rc = cmd_sources(
            SimpleNamespace(json=False)
        )

    rendered = capsys.readouterr()
    assert rc == exit_codes.PARTIAL
    assert 'run `daecore setup`' in ' '.join(rendered.out.split())


def test_sources_reports_an_unreadable_registry_without_a_crash_frame(
    monkeypatch,
    capsys,
):
    message = (
        'daecore registry at C:/home/workspaces.toml has registry_version=2; '
        'this Daecore expects 3'
    )
    with (
        patch(
            'daecore.workspace.registry.load_registry',
            side_effect=ValueError(message),
        ),
        patch('daecore.daemon.status.build_snapshot', return_value={'alive': False}),
    ):
        rc = cmd_sources(SimpleNamespace(json=False))

    rendered = capsys.readouterr()
    assert rc == exit_codes.PARTIAL
    assert message in rendered.out + rendered.err


def test_sources_lists_newly_detected_source_with_copyable_connect_action(
    capsys,
):
    source_ref = 'claude:workspace@abcd1234'
    snapshot = SourceSnapshot(
        policy=SyncPolicy(automatic=True, source='default'),
        policy_readable=True,
        daemon_alive=True,
        watcher={'native_memory': {'state': 'active'}},
        sources=(SourceRecord(
            source_id='src_test',
            source_ref=source_ref,
            kind='native',
            family='claude',
            workspace_id='ws-test',
            display_attribution='workspace',
            paths=('C:/workspace',),
            consent='unconsented',
            enabled='disabled',
            availability='available',
            lifecycle=LIFECYCLE_AVAILABLE,
            last_reconciled_at=None,
            imported_count=None,
            indexed_count=None,
            watcher={'state': 'not_connected', 'family': 'native'},
            repair=f'daecore sync connect {source_ref}',
        ),),
        pending_unknown=False,
        generated_at='2026-08-30T00:00:00+00:00',
    )
    with patch('daecore.status.sources.load_source_snapshot', return_value=snapshot):
        assert cmd_sources(SimpleNamespace(json=False)) == exit_codes.OK
        plain = ' '.join(capsys.readouterr().out.split())
        rc = cmd_sources(SimpleNamespace(json=False, verbose=True))

    # One quiet line by default; -v names each folder and the command that connects it.
    assert '1 Claude Code memory folder found, not connected' in plain and '`daecore sources -v` for details' in plain
    assert source_ref not in plain
    rendered = capsys.readouterr()
    assert rc == exit_codes.OK
    assert 'Found, not connected' in rendered.out
    assert str(Path('C:/workspace')) in rendered.out
    assert f'connect: daecore sync connect {source_ref}' in rendered.out


def test_unreadable_unconnected_source_is_informational_not_drift(capsys):
    source_ref = 'claude:workspace@abcd1234'
    (record,) = _snapshot(
        discovery=[SimpleNamespace(
            consent_key='imported:claude-code:ws-test',
            source_id='src_test',
            source_ref=source_ref,
            kind='claude-code',
            workspace_id='ws-test',
            readable=False,
            paths=('C:/native/claude',),
            unrecognized=(),
        )],
        watcher={'native_memory': {'state': 'active'}},
    ).sources
    snapshot = SourceSnapshot(
        policy=SyncPolicy(automatic=True, source='default'),
        policy_readable=True,
        daemon_alive=True,
        watcher={'native_memory': {'state': 'active'}},
        sources=(record,),
        pending_unknown=False,
        generated_at='2026-08-30T00:00:00+00:00',
    )
    with patch('daecore.status.sources.load_source_snapshot', return_value=snapshot):
        rc = cmd_sources(SimpleNamespace(json=False))
        plain = capsys.readouterr()
        assert cmd_sources(SimpleNamespace(json=False, verbose=True)) == exit_codes.OK
        detailed = capsys.readouterr().out

    assert rc == exit_codes.OK
    assert record.lifecycle == LIFECYCLE_UNAVAILABLE
    assert record.watcher['state'] == 'not_connected'
    assert record.repair is None
    assert '1 Claude Code memory folder found, not connected' in ' '.join(plain.out.split())
    assert 'daecore sync' not in plain.err
    # An unreadable folder cannot be connected, so -v offers no command for it.
    assert '(folder unavailable)' in detailed and 'connect:' not in detailed


def test_persisted_missing_workspace_is_reported_without_probing_its_root(tmp_path, monkeypatch):
    from pathlib import Path

    root = tmp_path / 'missing'
    stat_path = Path.stat

    def no_probe(path, *args, **kwargs):
        if path == root:
            pytest.fail("source observation must not probe a workspace root")
        return stat_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", no_probe)
    entry = SimpleNamespace(
        workspace_id='ws-test',
        source_ref='workspace@abcd1234',
        display_name='workspace',
        root_path=str(root),
        disabled=False, availability='missing',
    )
    (record,) = _snapshot(workspaces=[entry], watcher={'corpus': {'state': 'active'}}).sources
    snapshot = SourceSnapshot(
        policy=SyncPolicy(automatic=True, source='default'),
        policy_readable=True,
        daemon_alive=True,
        watcher={'corpus': {'state': 'active'}},
        sources=(record,),
        pending_unknown=False,
        generated_at='2026-08-30T00:00:00+00:00',
    )

    assert record.availability == 'unavailable'
    assert record.lifecycle == LIFECYCLE_UNAVAILABLE
    assert snapshot.needs_action


@pytest.mark.parametrize(('state', 'fix'), [
    ('missing', 'restore its folder, or run `daecore add <new folder>` if it moved'),
    ('inaccessible', 'give your account access to its folder, then run `daecore sync`'),
    ('removing', 'daecore remove workspace'),
    ('catchup', 'daecore sync'),
])
def test_a_workspace_shows_a_fix_that_can_help(state, fix):
    """Syncing again finds the same missing folder."""
    entry = SimpleNamespace(workspace_id='ws-test', source_ref='workspace@abcd1234', display_name='workspace',
                            root_path='C:/work', disabled=False, availability=state)

    (record,) = _snapshot(workspaces=[entry], watcher={'corpus': {'state': 'active'}}).sources

    assert record.repair == fix and record.needs_action


def test_memory_of_a_removed_workspace_keeps_the_workspaces_name():
    entry = _codex_consent(consent_key='imported:claude-code:C--one', kind='claude-code', workspace_id='ws-goneaaaaaa',
                           source_ref='claude:one@goneaaaa', source_paths=['C:/m'], source_segments={'C:/m': ''})

    (record,) = _snapshot(consent=[entry]).sources

    assert record.display_attribution == 'one'


def test_sources_is_read_only(tmp_path, monkeypatch):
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
        rc = cmd_sources(SimpleNamespace(json=False))

    assert rc == exit_codes.OK
    persist.assert_not_called()
    write_policy.assert_not_called()
    discover.assert_not_called()
    refresh.assert_not_called()
    assert not (tmp_path / 'home' / 'sync-policy.json').exists()


def test_sources_intentionally_off_stays_ok_when_pending_is_unknown(
    tmp_path, monkeypatch, capsys,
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
    with patch('daecore.status.sources.load_source_snapshot', return_value=snapshot):
        rc = cmd_sources(SimpleNamespace(json=False))
    assert rc == exit_codes.OK
    assert 'the background service did not report the number yet' in ' '.join(capsys.readouterr().out.split())


def test_sources_names_native_items_the_daemon_could_not_mirror(tmp_path, monkeypatch, capsys):
    from daecore.sync.snapshot import SourceSnapshot

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    snapshot = SourceSnapshot(
        policy=SyncPolicy(automatic=True, source='operator'),
        policy_readable=True,
        daemon_alive=True,
        watcher={'native_memory': {
            'state': 'active', 'skipped': ['C:/memories/MEMORY.md: passage 3 is too large'],
            'skipped_count': 4,
            'failures': ['C:/memories/daily.md: file locked'], 'failure_count': 3,
        }},
        sources=(),
        pending_unknown=False,
        generated_at='2026-10-09T00:00:00+00:00',
    )
    with patch('daecore.status.sources.load_source_snapshot', return_value=snapshot):
        rc = cmd_sources(SimpleNamespace(json=False))

    out = capsys.readouterr().out
    # A size refusal is a warning: syncing again cannot repair it.
    assert rc == exit_codes.OK
    assert 'MEMORY.md: passage 3 is too large' in out
    assert '3 more not shown' in out
    assert 'Agent memory sync failed' in out and 'daily.md: file locked' in out
    assert '2 more not shown' in out


def test_only_the_verbose_view_names_what_a_memory_folder_holds_unrecognized(capsys):
    snapshot = _consent_snapshot('active', unrecognized=('a.txt', 'b/', 'c', 'd', 'e', 'f', 'g'))
    with patch('daecore.status.sources.load_source_snapshot', return_value=snapshot):
        cmd_sources(SimpleNamespace(json=False))
        quiet = capsys.readouterr().out
        cmd_sources(SimpleNamespace(json=False, verbose=True))
        verbose = ' '.join(capsys.readouterr().out.split())

    assert 'not recognized' not in quiet
    assert 'not recognized: a.txt, b/, c, d, e and 2 more' in verbose


def test_an_unconnected_folder_names_what_daecore_cannot_read_in_it(capsys):
    discovered = SimpleNamespace(
        consent_key='imported:codex', source_id='src_test', source_ref='codex', kind='codex',
        workspace_id=None, readable=True, scan_complete=True, paths=('C:/codex/memories_v9',),
        unrecognized=('memories_v9/',),
    )
    snapshot = _snapshot(discovery=[discovered])
    with patch('daecore.status.sources.load_source_snapshot', return_value=snapshot):
        cmd_sources(SimpleNamespace(json=False, verbose=True))

    assert 'not recognized: memories_v9/' in ' '.join(capsys.readouterr().out.split())
