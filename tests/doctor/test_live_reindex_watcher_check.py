"""Automatic-sync policy is a request, not proof the watcher is running.

This is the blind spot that let live reindex sit dead for 68 days while
configuration reported it on. The second blind spot is subtler: a lifecycle
event written by a process that is no longer serving describes a watcher that
no longer exists, so health has to be bound to the daemon now running.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore.daemon.runtime import RuntimeState
from daecore.daemon.sync_policy import SyncPolicy
from daecore.doctor.checks.live_reindex import (
    _check_live_reindex_watcher as _check_live_reindex_watcher_impl,
)
from daecore.doctor.checks.live_reindex import (
    _serving_daemon_pid,
)

DAEMON_PID = 4242


def _config(enabled: bool):
    return SimpleNamespace(
        automatic_sync=enabled,
        live_reindex=SimpleNamespace(),
    )


def _check_live_reindex_watcher(config):
    policy = SyncPolicy(
        automatic=config.automatic_sync,
        source='test',
    )
    with patch(
        'daecore.daemon.sync_policy.read_sync_policy',
        return_value=policy,
    ):
        return _check_live_reindex_watcher_impl(config)


@pytest.fixture
def reindex_log(tmp_path, monkeypatch):
    path = tmp_path / 'reindex_events.jsonl'
    monkeypatch.setattr(
        'daecore.observability.query_log.reindex_log_path', lambda: path,
    )
    monkeypatch.setattr(
        'daecore.doctor.checks.live_reindex._serving_daemon_pid',
        lambda: DAEMON_PID,
    )
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.sentinel_state',
        lambda **_kwargs: 'enabled',
    )
    return path


def _write(path, events):
    path.write_text(
        '\n'.join(json.dumps(e) for e in events) + '\n', encoding='utf-8',
    )


def test_enabled_but_never_started_warns(reindex_log):
    """The observed production state: enabled, silent, nothing surfaced."""
    _write(reindex_log, [
        {'kind': 'modified', 'source_path': 'docs/a.md'},
        {'kind': 'no_chunks', 'source_path': 'docs/b.md'},
    ])
    finding = _check_live_reindex_watcher(_config(True))
    assert finding.status == 'WARN'
    assert 'never reported starting' in finding.message
    assert 'daecore sync --auto' in finding.message


def test_absent_log_with_enabled_config_warns(reindex_log):
    assert not reindex_log.exists()
    assert _check_live_reindex_watcher(_config(True)).status == 'WARN'


def test_disabled_is_ok_not_a_warning(reindex_log):
    """Honestly off is a healthy state; only a false claim is a finding."""
    finding = _check_live_reindex_watcher(_config(False))
    assert finding.status == 'OK'
    assert 'off by operator policy' in finding.message


def test_lifecycle_disabled_reports_deliberate_pause_not_missing_daemon(
    reindex_log, monkeypatch,
):
    """A lifecycle fence owns daemon absence even when watcher config is on."""
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.sentinel_state',
        lambda **_kwargs: 'disabled',
    )
    monkeypatch.setattr(
        'daecore.doctor.checks.live_reindex._serving_daemon_pid', lambda: None,
    )

    finding = _check_live_reindex_watcher(_config(True))

    assert finding.status == 'INFO'
    assert 'deliberately disabled' in finding.message
    assert 'no daemon is running' not in finding.message
    assert finding.payload['lifecycle_state'] == 'disabled'


def test_durable_geometry_pause_is_reported_with_the_exact_owner_command(
    reindex_log, monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server.watcher_state import latch_corpus_pause

    latch_corpus_pause(
        scope='ws-a',
        reason='passage_geometry_drift',
        detail='active tokenizer contract changed',
        required_action='daecore refresh --all',
    )
    _write(reindex_log, [
        {'kind': 'watcher_started', 'pid': DAEMON_PID, 'watch_count': 2},
    ])

    finding = _check_live_reindex_watcher(_config(True))

    assert finding.status == 'WARN'
    assert 'passage geometry' in finding.message
    assert 'daecore refresh --all' in finding.message


def test_legacy_policy_pause_uses_sync_not_manual_refresh(
    reindex_log, monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server.watcher_state import latch_corpus_pause

    latch_corpus_pause(
        scope='ws-a',
        reason='workspace_policy_changed',
        detail='old runtime required a manual refresh',
        required_action='daecore refresh',
    )
    _write(reindex_log, [
        {'kind': 'watcher_started', 'pid': DAEMON_PID, 'watch_count': 2},
    ])

    finding = _check_live_reindex_watcher(_config(True))

    assert finding.status == 'WARN'
    assert 'retried automatically at daemon startup' in finding.message
    assert 'daecore sync' in finding.message
    assert 'daecore refresh' not in finding.message


def test_started_by_the_serving_daemon_is_ok(reindex_log):
    _write(reindex_log, [
        {'kind': 'watcher_failed', 'error': 'old failure', 'pid': DAEMON_PID},
        {'kind': 'watcher_started', 'pid': DAEMON_PID, 'watch_count': 3},
    ])
    finding = _check_live_reindex_watcher(_config(True))
    assert finding.status == 'OK'
    assert '3 watched' in finding.message


def test_started_event_in_rotated_segment_still_answers_for_daemon(reindex_log):
    _write(reindex_log.with_suffix('.jsonl.1'), [
        {'kind': 'watcher_started', 'pid': DAEMON_PID, 'watch_count': 3},
    ])
    _write(reindex_log, [
        {'kind': 'modified', 'source_path': 'docs/a.md'},
    ])

    finding = _check_live_reindex_watcher(_config(True))

    assert finding.status == 'OK'
    assert '3 watched' in finding.message


def test_last_lifecycle_event_wins_over_an_earlier_start(reindex_log):
    _write(reindex_log, [
        {'kind': 'watcher_started', 'pid': DAEMON_PID, 'watch_count': 2},
        {'kind': 'modified', 'source_path': 'docs/a.md'},
        {'kind': 'watcher_failed', 'error': 'observer thread died', 'pid': DAEMON_PID},
    ])
    finding = _check_live_reindex_watcher(_config(True))
    assert finding.status == 'WARN'
    assert 'observer thread died' in finding.message


def test_a_prior_daemons_success_never_vouches_for_this_one(reindex_log):
    """The defect Codex found: a stale start masks a boot that never happened.

    The enabled boot paths that return early — missing `watchdog`, no resolved
    watch specs — used to write nothing, so the previous daemon's
    `watcher_started` stayed last and read as current health.
    """
    _write(reindex_log, [
        {'kind': 'watcher_started', 'pid': DAEMON_PID - 1, 'watch_count': 2},
    ])
    finding = _check_live_reindex_watcher(_config(True))
    assert finding.status == 'WARN'
    assert 'not the daemon now serving' in finding.message


def test_later_foreign_process_event_does_not_override_serving_daemon(
    reindex_log,
):
    """Only the singleton daemon's lifecycle answers for its watcher."""
    _write(reindex_log, [
        {'kind': 'watcher_started', 'pid': DAEMON_PID, 'watch_count': 2},
        {'kind': 'watcher_started', 'pid': DAEMON_PID + 1, 'watch_count': 1},
    ])

    finding = _check_live_reindex_watcher(_config(True))

    assert finding.status == 'OK'
    assert '2 watched' in finding.message


def test_a_pre_upgrade_event_is_unverified_not_healthy(reindex_log):
    """Lifecycle events written before pids were stamped prove nothing."""
    _write(reindex_log, [{'kind': 'watcher_started'}])
    finding = _check_live_reindex_watcher(_config(True))
    assert finding.status == 'WARN'
    assert 'unidentified process' in finding.message


def test_a_watcher_watching_nothing_is_not_healthy(reindex_log):
    """Every `observer.schedule` can fail and the observer still starts."""
    _write(reindex_log, [
        {'kind': 'watcher_started', 'pid': DAEMON_PID, 'watch_count': 0},
    ])
    finding = _check_live_reindex_watcher(_config(True))
    assert finding.status == 'WARN'
    assert 'watching nothing' in finding.message


def test_a_partially_scheduled_watcher_is_not_healthy(reindex_log):
    """One healthy root cannot hide another root that failed to schedule."""
    _write(reindex_log, [
        {
            'kind': 'watcher_started',
            'pid': DAEMON_PID,
            'watch_count': 1,
            'requested_watch_count': 2,
        },
    ])

    finding = _check_live_reindex_watcher(_config(True))

    assert finding.status == 'WARN'
    assert 'only 1 of 2' in finding.message


def test_no_daemon_reports_unobservable_rather_than_healthy(reindex_log, monkeypatch):
    """`daemon-health` owns daemon liveness; this check must not double-report,
    and must not call an absent watcher fine."""
    monkeypatch.setattr(
        'daecore.doctor.checks.live_reindex._serving_daemon_pid', lambda: None,
    )
    _write(reindex_log, [
        {'kind': 'watcher_started', 'pid': DAEMON_PID, 'watch_count': 2},
    ])
    finding = _check_live_reindex_watcher(_config(True))
    assert finding.status == 'INFO'
    assert 'no daemon is running' in finding.message


def test_a_corrupt_line_does_not_break_the_check(reindex_log):
    reindex_log.write_text(
        '{not json but mentions watcher_started\n'
        + json.dumps({'kind': 'watcher_started', 'pid': DAEMON_PID, 'watch_count': 1})
        + '\n',
        encoding='utf-8',
    )
    assert _check_live_reindex_watcher(_config(True)).status == 'OK'


def test_non_object_json_does_not_break_the_check(reindex_log):
    reindex_log.write_text(
        '[]\n'
        + json.dumps({
            'kind': 'watcher_started',
            'pid': DAEMON_PID,
            'watch_count': 1,
        })
        + '\n',
        encoding='utf-8',
    )

    assert _check_live_reindex_watcher(_config(True)).status == 'OK'


def test_serving_pid_supports_the_daemons_normal_integer_pidfile(
    tmp_path, monkeypatch,
):
    """The daemon writes a bare integer outside the brief draining state."""
    (tmp_path / 'daemon.pid').write_text(str(DAEMON_PID), encoding='utf-8')
    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    monkeypatch.setattr(
        'daecore.daemon.runtime.health',
        lambda: SimpleNamespace(state=RuntimeState.UP, pid=DAEMON_PID),
    )

    assert _serving_daemon_pid() == DAEMON_PID


def test_stale_pidfile_without_the_live_singleton_lock_is_not_serving(
    tmp_path, monkeypatch,
):
    (tmp_path / 'daemon.pid').write_text(
        json.dumps({'state': 'alive', 'pid': DAEMON_PID}),
        encoding='utf-8',
    )
    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    monkeypatch.setattr(
        'daecore.daemon.runtime.health',
        lambda: SimpleNamespace(state=RuntimeState.ORPHAN, pid=DAEMON_PID),
    )

    assert _serving_daemon_pid() is None
