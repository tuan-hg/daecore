"""Durable scheduler regression coverage.

Covered invariants:

    1. timestamp persists across daemon restart
    2. bootstrap fires overdue task
    3. demand-shutdown-then-bootstrap-after-interval fires the task
    4. concurrent bootstrap reads don't double-fire

Tests construct fresh Scheduler instances per case (tmp_path-based state
file) so neither the singleton resolution nor the user's actual home
directory is touched.
"""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.config import UpdatesConfig
from daecore.daemon import release_notices
from daecore.daemon.scheduler import (
    DEFERRED,
    SCHEDULER_STATE_VERSION,
    Scheduler,
    default_state_path,
    read_status,
)
from daecore.operations.contract import Initiator
from daecore.operations.registry import (
    BACKGROUND_ENTRYPOINT_OPERATION_TYPES,
)
from daecore.operations.runtime import operation_scope
from tests._helpers.scheduler import recorded_task

pytestmark = pytest.mark.usefixtures('daemon_scheduler_authority')


def _under_scheduler_authority(callback):
    """Run one thread entry under the same scope used by the daemon loop."""
    with operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['daemon-scheduler'],
        initiator=Initiator.SCHEDULER,
    ):
        return callback()


@pytest.mark.parametrize('older_fails', [False, True])
def test_an_older_attempt_cannot_clear_or_replace_a_newer_failure(tmp_path, older_fails):
    from concurrent.futures import ThreadPoolExecutor


    scheduler = Scheduler(tmp_path / 'scheduler_state.json')
    started = threading.Event()
    finish = threading.Event()
    attempts = iter(range(3))

    def callback():
        attempt = next(attempts)
        if attempt == 0:
            raise ValueError('first attempt')
        if attempt == 1:
            started.set()
            assert finish.wait(5)
            if older_fails:
                raise KeyError('older attempt')
        else:
            raise OSError('newest attempt')

    scheduler.register('task', 300, callback)
    scheduler.replay_overdue(now=1000)
    with ThreadPoolExecutor(max_workers=1) as worker:
        earlier = worker.submit(_under_scheduler_authority, lambda: scheduler.replay_overdue(now=1300))
        try:
            assert started.wait(5)
            assert scheduler.replay_overdue(now=1600) == ['task']
        finally:
            finish.set()
        assert earlier.result(timeout=5) == ['task']
    assert read_status(tmp_path / 'scheduler_state.json')['failed_tasks'] == {
        'task': {'failed_at': 1600, 'retry_at': 1900, 'error_type': 'OSError'},
    }


def test_a_deferred_task_is_no_failure_and_runs_again_after_the_retry_delay(tmp_path):
    scheduler = Scheduler(tmp_path / 'scheduler_state.json')
    outcomes = [DEFERRED, None]
    scheduler.register('task', 3600, lambda: outcomes.pop(0))

    assert scheduler.replay_overdue(now=1000) == ['task']
    assert read_status(tmp_path / 'scheduler_state.json')['failed_tasks'] == {}

    assert scheduler.replay_overdue(now=1299) == []
    assert scheduler.replay_overdue(now=1300) == ['task']
    assert outcomes == []


def test_a_deferred_retry_keeps_the_real_failure_on_record(tmp_path):
    """A task that did not run has proved nothing, so only a real run may clear a failure."""
    scheduler = Scheduler(tmp_path / 'scheduler_state.json')
    outcomes = [OSError('real failure'), DEFERRED, None]

    def task():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    scheduler.register('task', 3600, task)
    expected = {'task': {'failed_at': 1000, 'retry_at': 1300, 'error_type': 'OSError'}}
    scheduler.replay_overdue(now=1000)
    assert read_status(tmp_path / 'scheduler_state.json')['failed_tasks'] == expected

    assert scheduler.replay_overdue(now=1300) == ['task']
    assert read_status(tmp_path / 'scheduler_state.json')['failed_tasks'] == expected

    assert scheduler.replay_overdue(now=1600) == ['task']
    assert read_status(tmp_path / 'scheduler_state.json')['failed_tasks'] == {}


def test_an_unsaved_task_outcome_does_not_skip_other_reserved_callbacks(tmp_path, monkeypatch):
    from daecore import operation_files

    path = tmp_path / 'scheduler_state.json'
    scheduler = Scheduler(path)
    ran = []
    replace_file = operation_files.replace_file

    def refuse_outcome(source, destination, **options):
        if destination == path and path.exists():
            raise PermissionError('outcome write unavailable')
        return replace_file(source, destination, **options)

    monkeypatch.setattr(operation_files, 'replace_file', refuse_outcome)

    def fail():
        raise OSError('first owner failed')

    scheduler.register('first', 300, fail)
    scheduler.register('second', 300, lambda: ran.append('second'))
    with pytest.raises(OSError, match='could not be (published|recorded)'):
        scheduler.replay_overdue(now=1000)
    assert ran == ['second']


class TimestampPersistenceTests:
    def test_replay_persists_across_restart(self, tmp_path):
        """A fresh Scheduler reads the prior instance's last_run from disk."""
        state = tmp_path / 'scheduler_state.json'
        s1 = Scheduler(state)
        s1.register('release_notice_refresh', 3600, lambda: None)
        assert s1.replay_overdue(now=1000.0) == ['release_notice_refresh']

        # Simulate daemon restart — drop the instance, build a new one.
        s2 = Scheduler(state)
        s2.register('release_notice_refresh', 3600, lambda: pytest.fail('recent task ran'))
        assert not s2.has_overdue(now=1001.0)
        assert s2.replay_overdue(now=1001.0) == []
        assert recorded_task(state, 'release_notice_refresh') == 1000.0

    def test_state_file_format_is_versioned(self, tmp_path):
        state = tmp_path / 'scheduler_state.json'
        s = Scheduler(state)
        s.register('decay_sweep', 3600, lambda: None)
        s.replay_overdue(now=42.0)

        body = json.loads(state.read_text(encoding='utf-8'))
        assert body['version'] == SCHEDULER_STATE_VERSION
        assert body['tasks'] == {'decay_sweep': 42.0}

class BootstrapReplayTests:
    def test_replay_fires_overdue_task(self, tmp_path):
        """Task whose `(now - last_run) >= interval` is fired exactly once."""
        state = tmp_path / 'scheduler_state.json'
        s = Scheduler(state)
        fired: list[str] = []
        s.register('release_notice_refresh', interval_sec=3600.0, callback=lambda: fired.append('hit'))
        # No prior last_run; treated as last_run=0 → guaranteed overdue.
        result = s.replay_overdue(now=1000.0)
        assert result == ['release_notice_refresh']
        assert fired == ['hit']

    def test_replay_does_not_fire_recent_task(self, tmp_path):
        state = tmp_path / 'scheduler_state.json'
        s = Scheduler(state)
        fired: list[str] = []
        s.register('decay_sweep', interval_sec=3600.0, callback=lambda: fired.append('hit'))
        assert s.replay_overdue(now=900.0) == ['decay_sweep']
        fired.clear()
        # Only 100 s elapsed against a 3600 s interval.
        result = s.replay_overdue(now=1000.0)
        assert result == []
        assert fired == []

    def test_idle_shutdown_then_bootstrap_after_interval_fires_task(self, tmp_path):
        """Simulates: daemon ran task, idle-shut for >interval, fresh daemon respawns."""
        state = tmp_path / 'scheduler_state.json'
        s1 = Scheduler(state)
        s1.register('release_notice_refresh', 3600, lambda: None)
        s1.replay_overdue(now=0.0)
        # Daemon spins down, a later demand starts a new daemon, and
        # an additional minute past the 1 h poll interval.
        s2 = Scheduler(state)
        fired: list[str] = []
        s2.register('release_notice_refresh', interval_sec=3600.0, callback=lambda: fired.append('hit'))
        result = s2.replay_overdue(now=8 * 3600 + 60)
        assert result == ['release_notice_refresh']
        assert fired == ['hit']

    def test_replay_records_now_on_fire_so_next_call_is_quiet(self, tmp_path):
        """After firing, replay_overdue is a no-op until the next interval lapses."""
        state = tmp_path / 'scheduler_state.json'
        s = Scheduler(state)
        fired: list[str] = []
        s.register('release_notice_refresh', interval_sec=3600.0, callback=lambda: fired.append('hit'))
        s.replay_overdue(now=1000.0)
        # Immediately re-running replay must NOT fire again.
        s.replay_overdue(now=1001.0)
        assert fired == ['hit']


class ConcurrentBootstrapTests:
    def test_concurrent_replay_does_not_double_fire(self, tmp_path):
        """A replay while another replay's callback runs neither waits for it nor fires the task again."""
        s = Scheduler(tmp_path / 'scheduler_state.json')
        fired: list[str] = []
        running = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def callback():
            fired.append('hit')
            running.set()
            release.wait(timeout=10.0)
            finished.set()

        s.register('release_notice_refresh', interval_sec=3600.0, callback=callback)
        results: dict[str, list[str]] = {}
        errors: list[BaseException] = []

        def replay(name: str) -> None:
            try:
                results[name] = _under_scheduler_authority(lambda: s.replay_overdue(now=1000.0))
            except BaseException as exc:  # noqa: BLE001 - the thread hands its failure to the test
                errors.append(exc)

        first = threading.Thread(target=replay, args=('first',))
        second = threading.Thread(target=replay, args=('second',))
        first.start()
        try:
            assert running.wait(timeout=5.0)
            second.start()
            second.join(timeout=5.0)
            # The second replay returned while the first callback was still held.
            assert not second.is_alive()
            assert not finished.is_set()
        finally:
            release.set()
            first.join(timeout=5.0)
            if second.ident is not None:
                second.join(timeout=5.0)

        assert not first.is_alive()
        assert errors == []
        assert results == {'first': ['release_notice_refresh'], 'second': []}
        assert fired == ['hit']

class StateFileCorruptionTests:
    def test_missing_state_file_treated_as_empty(self, tmp_path):
        state = tmp_path / 'absent.json'
        s = Scheduler(state)
        s.register('any_task', 3600, lambda: None)
        assert s.has_overdue(now=99.0)

    def test_corrupt_state_file_treated_as_empty(self, tmp_path):
        state = tmp_path / 'corrupt.json'
        state.write_text('{this is not valid json}', encoding='utf-8')
        s = Scheduler(state)
        # Replay replaces unreadable state with a successful recorded attempt.
        s.register('any_task', 3600, lambda: None)
        assert s.has_overdue(now=99.0)
        assert s.replay_overdue(now=99.0) == ['any_task']
        assert recorded_task(state, 'any_task') == 99.0

    def test_wrong_version_treated_as_empty(self, tmp_path):
        state = tmp_path / 'wrong_version.json'
        state.write_text(
            json.dumps({'version': 99, 'tasks': {'stale': 5.0}}),
            encoding='utf-8',
        )
        s = Scheduler(state)
        # Pre-existing data under an unsupported schema is ignored.
        s.register('stale', 3600, lambda: None)
        assert s.has_overdue(now=6.0)
        assert s.replay_overdue(now=6.0) == ['stale']
        assert recorded_task(state, 'stale') == 6.0


class CallbackErrorTests:
    def test_callback_error_schedules_near_term_retry(self, tmp_path):
        """A raising callback reschedules a near-term retry, not a full interval."""
        state = tmp_path / 'scheduler_state.json'
        s = Scheduler(state)

        def raising_callback():
            raise RuntimeError('intentional')

        s.register('release_notice_refresh', interval_sec=3600.0, callback=raising_callback)
        result = s.replay_overdue(now=1000.0)
        assert result == ['release_notice_refresh']
        # last_run is set to now - interval + RETRY_SEC so the next replay fires
        # after RETRY_SEC, not after a full interval.
        expected = 1000.0 - 3600.0 + Scheduler.RETRY_SEC
        assert recorded_task(state, 'release_notice_refresh') == expected

    def test_failed_callback_schedules_near_term_retry(self, tmp_path):
        """Retry-timing math: last_run = now - interval + RETRY_SEC."""
        state = tmp_path / 'scheduler_state.json'
        s = Scheduler(state)

        def raising_callback():
            raise ValueError('network error')

        # Use a 24-hour interval (release-notice refresh default) so the math is meaningful.
        s.register('bad-task', interval_sec=86400.0, callback=raising_callback)
        s.replay_overdue(now=1000.0)
        # After failure, next retry should fire in RETRY_SEC seconds, not 86400.
        expected = 1000.0 - 86400.0 + Scheduler.RETRY_SEC
        assert recorded_task(state, 'bad-task') == expected

    def test_successful_callback_does_not_apply_retry_offset(self, tmp_path):
        """Successful callback keeps last_run = now; retry offset only applies on failure."""
        state = tmp_path / 'scheduler_state.json'
        s = Scheduler(state)
        fired: list[str] = []
        s.register('good-task', interval_sec=3600.0, callback=lambda: fired.append('hit'))
        s.replay_overdue(now=5000.0)
        assert fired == ['hit']
        # On success, last_run must equal now exactly — no retry offset applied.
        assert recorded_task(state, 'good-task') == 5000.0


class FollowUpTests:
    def test_a_follow_up_brings_the_task_due_again_without_a_failure(self, tmp_path):
        state = tmp_path / 'scheduler_state.json'
        s = Scheduler(state)
        s.register('census', interval_sec=3600.0, callback=lambda: 30.0)

        assert s.replay_overdue(now=1000.0) == ['census']
        assert recorded_task(state, 'census') == 1000.0 - 3600.0 + 30.0
        assert json.loads(state.read_text(encoding='utf-8'))['failures'] == {}
        assert s.seconds_until_due(now=1000.0) == pytest.approx(30.0)
        assert s.replay_overdue(now=1020.0) == []
        assert s.replay_overdue(now=1030.0) == ['census']

    @pytest.mark.parametrize('value', [None, 0, -5.0, 3600.0, float('nan'), True, '30'])
    def test_any_other_return_keeps_the_full_interval(self, tmp_path, value):
        state = tmp_path / 'scheduler_state.json'
        s = Scheduler(state)
        s.register('task', interval_sec=3600.0, callback=lambda: value)

        s.replay_overdue(now=1000.0)

        assert recorded_task(state, 'task') == 1000.0

    def test_seconds_until_due_names_the_earliest_task(self, tmp_path):
        s = Scheduler(tmp_path / 'scheduler_state.json')
        s.register('hourly', interval_sec=3600.0, callback=lambda: None)
        s.register('quick', interval_sec=300.0, callback=lambda: None)
        assert s.seconds_until_due(now=1000.0) == 0.0

        s.replay_overdue(now=1000.0)

        assert s.seconds_until_due(now=1100.0) == pytest.approx(200.0)


def test_a_time_limited_census_is_retried_soon_at_most_three_times_in_a_row(monkeypatch):
    from daecore.daemon_process import resource_observation

    cut_short = iter([True, True, True, True, False, True])
    monkeypatch.setattr(resource_observation, 'refresh_resources', lambda *_a, **_k: next(cut_short))
    task = resource_observation.resource_observation_task(SimpleNamespace(), checkpoint_observer=None)

    delay = resource_observation.CUT_SHORT_RETRY_SEC
    assert [task() for _ in range(6)] == [delay, delay, delay, None, None, delay]


def test_the_scheduler_loop_wakes_for_a_census_follow_up(monkeypatch, tmp_path):
    import daecore.daemon_process.services as daemon_services
    from daecore.daemon_process import resource_observation

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
    monkeypatch.setattr('daecore.daemon.release_notices.start_release_notice_refresh', lambda: None)
    monkeypatch.setattr(daemon_services, '_SHORTEST_WAKE_SEC', 0.05)
    monkeypatch.setattr(resource_observation, 'CUT_SHORT_RETRY_SEC', 0.1)
    censuses = []
    finished = threading.Event()

    def census(*_args, **_kwargs):
        censuses.append(1)
        if len(censuses) == 2:
            finished.set()
        return len(censuses) == 1

    monkeypatch.setattr(resource_observation, 'refresh_resources', census)
    stop = threading.Event()
    daemon_services.start_scheduler(config=SimpleNamespace(updates=UpdatesConfig()), stop_event=stop, wake_sec=9999)
    try:
        assert finished.wait(5), 'the loop slept its full cadence instead of waking for the follow-up'
    finally:
        stop.set()


class DaemonCommandSchedulerWiringTests:
    def test_idle_scheduler_poll_does_not_enter_operation_scope(
        self, monkeypatch, tmp_path,
    ):
        from daecore.daemon_process.services import _replay_scheduler_if_due

        scheduler = Scheduler(tmp_path / 'state.json')
        scheduler.register('task', 3600.0, lambda: None)
        scheduler.replay_overdue()

        def unexpected_scope(_name):
            raise AssertionError('idle scheduler poll is not an execution')

        monkeypatch.setattr(
            'daecore.daemon.quiescence.background_mutation_unit',
            unexpected_scope,
        )

        assert _replay_scheduler_if_due(scheduler) == []

    def test_resource_observation_remains_when_release_and_cleanup_are_disabled(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '1')
        monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
        import daecore.daemon_process.services as daemon_services

        monkeypatch.setattr('daecore.daemon.release_notices.start_release_notice_refresh',
                            lambda: pytest.fail('disabled checks must not start a probe'))

        cfg = SimpleNamespace(updates=UpdatesConfig(check=False))

        stop = threading.Event()
        stop.set()
        scheduler = daemon_services.start_scheduler(config=cfg, stop_event=stop)
        assert set(scheduler._registered) == {'resource_observation', 'name_observation'}
        assert not (tmp_path / 'scheduler_state.json').exists()

    def test_a_task_the_daemon_cannot_admit_is_deferred_without_running(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
        import daecore.daemon_process.services as daemon_services

        @contextmanager
        def refused(_name):
            yield False

        monkeypatch.setattr('daecore.daemon.quiescence.background_mutation_unit', refused)
        stop = threading.Event()
        stop.set()
        scheduler = daemon_services.start_scheduler(
            config=SimpleNamespace(updates=UpdatesConfig(check=False)), stop_event=stop,
        )

        assert scheduler._registered['resource_observation'][1]() is DEFERRED

    def test_start_scheduler_registers_passive_release_refresh(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')

        import daecore.daemon_process.services as daemon_services

        cfg = SimpleNamespace(updates=UpdatesConfig(check=True))
        calls = []
        stop = threading.Event()
        stop.set()  # Resource-worker behavior has its own lifecycle test.

        from daecore.operations.context import current_operation_context
        from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

        def record_release_refresh():
            current = current_operation_context()
            calls.append(current.descriptor.operation_type if current else None)

        monkeypatch.setattr(
            release_notices,
            'start_release_notice_refresh',
            record_release_refresh,
        )

        scheduler = daemon_services.start_scheduler(
            config=cfg,
            stop_event=stop,
            wake_sec=9999.0,
        )
        stop.set()

        assert scheduler is not None
        assert calls == [BACKGROUND_ENTRYPOINT_OPERATION_TYPES['release-notice']]
        assert recorded_task(tmp_path / 'scheduler_state.json', 'release_notice_refresh') is not None

    def test_artifact_prune_runs_under_its_registered_operation(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)

        import daecore.daemon_process.services as daemon_services
        import daecore.storage.janitor as janitor
        from daecore.operations.context import current_operation_context
        from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

        observed = []
        stop = threading.Event()
        monkeypatch.setattr(release_notices, 'start_release_notice_refresh', lambda: None)

        def collect_disposable(_home, **_kwargs):
            current = current_operation_context()
            observed.append(current.descriptor.operation_type if current else None)
            return {'deleted': 0, 'skipped': 0, 'bytes_removed': 0}

        monkeypatch.setattr(janitor, 'collect_disposable', collect_disposable)
        scheduler = daemon_services.start_scheduler(
            config=SimpleNamespace(updates=UpdatesConfig(check=True)),
            stop_event=stop,
            wake_sec=9999.0,
        )
        stop.set()

        assert scheduler is not None
        assert observed == [BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune']]


def test_scheduler_stop_interrupts_its_idle_wait(monkeypatch, tmp_path):
    import daecore.daemon_process.services as daemon_services

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
    monkeypatch.setattr('daecore.daemon.release_notices.start_release_notice_refresh', lambda: None)
    monkeypatch.setattr('daecore.daemon_process.resource_observation.refresh_resources', lambda _, **_kwargs: None)
    create_thread = threading.Thread
    threads = []

    def thread(*args, **kwargs):
        value = create_thread(*args, **kwargs)
        threads.append(value)
        return value

    monkeypatch.setattr(threading, 'Thread', thread)
    stop = threading.Event()
    daemon_services.start_scheduler(config=SimpleNamespace(updates=UpdatesConfig()),
                                     stop_event=stop, wake_sec=9999)
    stop.set()
    assert len(threads) == 1
    threads[0].join(timeout=1)
    assert not threads[0].is_alive()


def test_quick_maintenance_runs_real_database_owners_when_daily_cleanup_is_not_due(tmp_path, monkeypatch):
    import time

    from daecore.admission.cache import (
        MAX_IDLE_SECONDS,
        AdmissionCachedDecision,
        AdmissionDecisionCache,
    )
    from daecore.daemon_process.services import start_scheduler
    from daecore.security.key_material import derive_index_key, resolve_master
    from daecore.sqlite_space import database_family_paths
    from daecore.storage.index import chunk_projection, connections

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
    cache = AdmissionDecisionCache(tmp_path / 'admission' / 'decisions.sqlite3',
                                   clock=lambda: time.time() - MAX_IDLE_SECONDS - 1)
    assert cache.store('a' * 64, 'b' * 64, AdmissionCachedDecision('admit', 'stage3', 'expired', .8, False))
    key = derive_index_key(resolve_master(home=tmp_path).key)
    from contextlib import closing

    base = tmp_path / 'index.db'
    with closing(connections.open_db(base, encryption_key=key)) as index:
        chunk_projection.init_schema(index, embed_dim=3)
        index.commit()
        path = index.payloads.catalog.path
    for member in database_family_paths(base):
        member.unlink(missing_ok=True)  # The retained root must reconcile a vanished descriptor.
    state = tmp_path / 'scheduler_state.json'
    prior = Scheduler(state)
    prior.register('artifact_prune', 86400, lambda: None)
    assert prior.replay_overdue() == ['artifact_prune']
    daily = recorded_task(state, 'artifact_prune')
    stop = threading.Event()
    stop.set()
    start_scheduler(config=SimpleNamespace(updates=UpdatesConfig(check=False), index_path=tmp_path / 'index.db'),
                    stop_event=stop)
    assert recorded_task(state, 'artifact_prune') == daily
    assert recorded_task(state, 'released_work_prune') is not None
    assert not path.exists()
    assert AdmissionDecisionCache(cache.path).lookup('a' * 64, 'b' * 64) is None
    receipts = [json.loads(line) for line in (tmp_path / 'prune_audit.jsonl').read_text().splitlines()]
    assert any(row['kind'] == 'cache_entries' and '1 unused admission decisions removed' in row['reason'] for row in receipts)


class DefaultStatePathTests:
    def test_default_state_path_uses_daecore_home_env_when_set(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        path = default_state_path()
        assert path == tmp_path / 'scheduler_state.json'

    def test_default_state_path_falls_back_to_home_daecore(self, monkeypatch, tmp_path):
        monkeypatch.delenv('DAECORE_HOME', raising=False)
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
        path = default_state_path()
        assert path == tmp_path / '.daecore' / 'scheduler_state.json'
