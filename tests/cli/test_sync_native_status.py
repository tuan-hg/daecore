from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore import exit_codes
from daecore.cli.commands.sync import cmd_sync
from daecore.daemon.sync_policy import SyncPolicy
from daecore.memory.consent import LIFECYCLE_CURRENT
from daecore.sync.snapshot import (
    LIFECYCLE_AVAILABLE,
    LIFECYCLE_UNAVAILABLE,
    LIFECYCLE_UNKNOWN,
    SourceRecord,
    SourceSnapshot,
    load_source_snapshot,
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
):
    discovered = SimpleNamespace(
        consent_key='imported:codex',
        source_id='src_test',
        source_ref='codex',
        readable=readable,
        scan_complete=True,
        paths=('C:/native/codex',),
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
    assert snapshot.status_posture() == 'ok'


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

    with patch('daecore.sync.snapshot.load_source_snapshot', return_value=snapshot):
        rc = cmd_sync(SimpleNamespace(
            sync_action='status',
            sync_mode='manual',
            json=False,
        ))

    assert rc == exit_codes.OK
    rendered = capsys.readouterr().out
    assert 'native-memory updates' in rendered
    assert '2 queued' in rendered
    assert '1 in flight' in rendered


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

    assert snapshot.status_posture() == 'drift'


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


def test_status_does_not_scan_or_advertise_removed_consent_commands(
    tmp_path, monkeypatch, capsys,
) -> None:
    memories = tmp_path / 'user-home' / '.codex' / 'memories'
    memories.mkdir(parents=True)
    (memories / 'raw_memories.md').write_text('remembered', encoding='utf-8')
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
        rc = cmd_sync(
            SimpleNamespace(
                sync_mode='manual',
                sync_action='status',
                source_ref=None,
                json=False,
                dry_run=False,
                yes=False,
            )
        )

    rendered = capsys.readouterr().out + capsys.readouterr().err
    assert rc in {exit_codes.OK, exit_codes.DRIFT}
    discover.assert_not_called()
    assert 'daecore memory sync-native' not in rendered
    assert 'store import list' not in rendered
    assert 'store import detach' not in rendered


def test_status_reports_corrupt_consent_as_a_failure_without_crashing(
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
        rc = cmd_sync(
            SimpleNamespace(
                sync_mode='manual',
                sync_action='status',
                source_ref=None,
                json=False,
                dry_run=False,
                yes=False,
            )
        )

    rendered = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert 'consent is unreadable' in rendered.out + rendered.err


def test_status_reports_predecessor_registry_without_a_crash_frame(
    monkeypatch,
    capsys,
):
    message = (
        'daecore registry uses registry_version=1; convert the installation '
        'native-source state before opening it with this runtime'
    )
    with (
        patch(
            'daecore.workspace.registry.load_registry',
            side_effect=ValueError(message),
        ),
        patch('daecore.daemon.status.build_snapshot', return_value={'alive': False}),
    ):
        rc = cmd_sync(SimpleNamespace(
            sync_mode='manual',
            sync_action='status',
            source_ref=None,
            json=False,
            dry_run=False,
            yes=False,
        ))

    rendered = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert message in rendered.out + rendered.err


def test_status_lists_newly_detected_source_with_copyable_connect_action(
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
            watcher={'state': 'not_admitted', 'family': 'native'},
            repair=f'daecore sync connect {source_ref}',
        ),),
        pending_unknown=False,
        generated_at='2026-08-30T00:00:00+00:00',
    )
    with patch('daecore.sync.snapshot.load_source_snapshot', return_value=snapshot):
        rc = cmd_sync(SimpleNamespace(
            sync_mode='manual',
            sync_action='status',
            source_ref=None,
            json=False,
            dry_run=False,
            yes=False,
        ))

    rendered = capsys.readouterr()
    assert rc == exit_codes.OK
    assert 'additional sources are available' in rendered.out
    assert source_ref in rendered.out
    assert 'workspace: workspace' in rendered.out
    assert 'C:/workspace' in rendered.out
    assert f'daecore sync connect {source_ref}' in rendered.err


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
    with patch('daecore.sync.snapshot.load_source_snapshot', return_value=snapshot):
        rc = cmd_sync(SimpleNamespace(
            sync_mode='manual',
            sync_action='status',
            source_ref=None,
            json=False,
            dry_run=False,
            yes=False,
        ))

    rendered = capsys.readouterr()
    assert rc == exit_codes.OK
    assert record.lifecycle == LIFECYCLE_UNAVAILABLE
    assert record.repair is None
    assert source_ref in rendered.out
    assert 'daecore sync' not in rendered.err


def test_missing_workspace_root_is_reported_without_a_recursive_scan(tmp_path):
    entry = SimpleNamespace(
        workspace_id='ws-test',
        source_ref='workspace@abcd1234',
        display_name='workspace',
        root_path=str(tmp_path / 'missing'),
        disabled=False,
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
    assert snapshot.status_posture() == 'drift'
