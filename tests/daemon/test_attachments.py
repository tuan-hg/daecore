"""Attachment registry — demand lifetime, grace, expiry, and keep_running."""
from __future__ import annotations

import os
import sys
import threading

import pytest

from daecore.daemon.attachments import (
    ATTACHMENT_KINDS,
    FINAL_DETACH_GRACE_SEC,
    AttachmentRegistry,
    get_registry,
    install_registry,
    reset_registry_for_tests,
)
from daecore.daemon.drain import DrainState
from daecore.daemon.pidfile import PIDFILE_SCHEMA, STATE_RUNNING, write_pidfile
from daecore.daemon_process import notes as daemon_notes
from daecore.daemon_process import stop as daemon_stop
from tests._helpers.broken_stream import BrokenStream


def test_background_wait_releases_only_after_the_last_request(monkeypatch):
    clock = _Clock()
    registry = AttachmentRegistry(monotonic=clock)
    registry.begin_request()
    registry.begin_request()
    waiting = threading.Event()
    observed = []
    wait = registry._cond.wait

    def observe(timeout):
        waiting.set()
        notified = wait(timeout)
        assert notified, 'the last completed request must wake waiting work'
        return notified

    monkeypatch.setattr(registry._cond, 'wait', observe)
    worker = threading.Thread(target=lambda: observed.append(registry.wait_for_quiet(5)))
    worker.start()
    try:
        assert waiting.wait(5)
        registry.end_request(content_call=True)
        clock.now += 3
        assert registry.wait_for_quiet(0) == 0
        assert registry.request_quiet() is None
    finally:
        registry.end_request()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert observed == [3]


class _Clock:
    """Injected monotonic clock so grace and expiry are deterministic."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch, _daecore_env_isolation):
    reset_registry_for_tests()
    constructor = AttachmentRegistry
    owned = []

    def tracked_registry(*args, **kwargs):
        registry = constructor(*args, **kwargs)
        owned.append(registry)
        return registry

    monkeypatch.setitem(globals(), 'AttachmentRegistry', tracked_registry)
    try:
        yield
    finally:
        reset_registry_for_tests()
        # Local registries are independent of the installed singleton. Their
        # evaluator must finish before the per-test home and logs are restored.
        for registry in owned:
            registry._stop_for_tests()
        for registry in owned:
            worker = registry._evaluator
            if worker is not None and worker is not threading.current_thread():
                worker.join(timeout=5)
                assert not worker.is_alive(), 'attachment evaluator outlived its test'


def _registry(**kwargs) -> tuple[AttachmentRegistry, _Clock]:
    clock = _Clock()
    kwargs.setdefault('grace_sec', 30.0)
    kwargs.setdefault('lease_ttl_sec', 30.0)
    registry = AttachmentRegistry(monotonic=clock, **kwargs)
    return registry, clock


def test_concurrent_retries_share_only_a_live_conversation():
    from concurrent.futures import ThreadPoolExecutor

    registry, clock = _registry()
    key = 'a' * 32
    with ThreadPoolExecutor(max_workers=8) as pool:
        leases = list(pool.map(lambda _: registry.acquire('conversation', lease_key=key), range(16)))
    first = leases[0]['attachment_id']
    assert {lease['attachment_id'] for lease in leases} == {first}
    assert registry.snapshot()['attachments']['conversation'] == 1
    clock.now += 29
    assert registry.acquire('conversation', lease_key=key)['attachment_id'] == first
    clock.now += 2
    assert registry.snapshot()['attachments']['conversation'] == 1
    assert registry.release(first)
    second = registry.acquire('conversation', lease_key=key)['attachment_id']
    assert second != first
    clock.now += 30
    third = registry.acquire('conversation', lease_key=key)['attachment_id']
    assert third not in {first, second}
    assert not registry.release(first) and registry.renew(second) is None
    assert registry.snapshot()['attachments']['conversation'] == 1


def test_one_finished_request_cannot_hide_another_and_expiry_needs_no_poll():
    registry, clock = _registry()
    registry.acquire('conversation')
    registry.begin_request()
    registry.begin_request()
    clock.now += 1
    registry.end_request(content_call=True)
    assert registry.request_quiet() is None
    clock.now += 1
    registry.end_request(content_call=True)
    assert registry.request_quiet() == (0, True)
    clock.now += 29
    assert registry.request_quiet() == (29, False)


def test_grace_constant_is_the_product_owned_thirty_seconds():
    # The final-detach grace is a product decision, not configuration; no
    # environment variable or config key may change it.
    assert FINAL_DETACH_GRACE_SEC == 30.0


def test_a_session_that_dies_without_releasing_leaves_the_count_within_thirty_seconds():
    # A host may terminate its relay outright, so no release ever arrives and
    # only the lease's own expiry ends that session. With the product lease
    # lifetime, status stops counting it within 30 seconds.
    clock = _Clock()
    registry = AttachmentRegistry(monotonic=clock)
    registry.acquire('conversation')
    assert registry.snapshot()['attachments']['conversation'] == 1
    clock.now += 30.0
    assert registry.snapshot()['attachments']['conversation'] == 0


class LeaseLifecycleTests:
    def test_acquire_renew_release_round_trip(self):
        registry, clock = _registry()
        lease = registry.acquire('conversation')
        assert lease is not None and lease['expires_in_sec'] == 30.0
        clock.now += 20
        renewed = registry.renew(lease['attachment_id'])
        assert renewed is not None
        clock.now += 20
        # Renewal extended past the original deadline.
        snap = registry.snapshot()
        assert snap['attachments']['conversation'] == 1
        assert registry.release(lease['attachment_id']) is True
        assert registry.release(lease['attachment_id']) is False

    def test_every_kind_is_grantable_and_unknown_kind_raises(self):
        registry, _clock = _registry()
        assert ATTACHMENT_KINDS == frozenset({'conversation', 'operation'})
        for kind in sorted(ATTACHMENT_KINDS):
            assert registry.acquire(kind) is not None
        with pytest.raises(ValueError):
            registry.acquire('job')

    def test_expired_lease_releases_without_any_call(self):
        # A crashed client stops renewing; its lease expires on its own.
        registry, clock = _registry()
        lease = registry.acquire('conversation')
        clock.now += 30.1
        assert registry.snapshot()['attachments']['conversation'] == 0
        assert lease['attachment_id'] in registry._leases
        assert registry.renew(lease['attachment_id']) is None


class FinalDetachTests:
    def _started(self, **kwargs):
        registry, clock = _registry(**kwargs)
        fired: list[str] = []
        registry.install_shutdown(fired.append)
        registry.mark_service_started()
        return registry, clock, fired

    def _evaluate(self, registry) -> float | None:
        # Drive the evaluator deterministically instead of racing its thread.
        with registry._cond:
            return registry._evaluate_locked()

    def test_grace_arms_only_when_empty_and_new_attachment_cancels(self):
        registry, clock, fired = self._started()
        assert self._evaluate(registry) == pytest.approx(30.0)
        clock.now += 20
        lease = registry.acquire('conversation')
        assert self._evaluate(registry) is None or self._evaluate(registry) > 0
        assert registry.snapshot()['grace_remaining_sec'] is None
        registry.release(lease['attachment_id'])
        # Fresh grace after the release — the earlier partial grace does not
        # carry over.
        assert self._evaluate(registry) == pytest.approx(30.0)
        assert not fired

    def test_in_flight_request_holds_the_daemon(self):
        registry, clock, fired = self._started()
        registry.begin_request()
        assert self._evaluate(registry) is None
        clock.now += 500
        assert self._evaluate(registry) is None
        registry.end_request()
        assert self._evaluate(registry) == pytest.approx(30.0)
        assert not fired

    def test_grace_expiry_fires_shutdown_exactly_once(self):
        registry, clock, fired = self._started()
        # Real evaluator thread: shrink grace so the test stays fast while the
        # arming/firing path is the production one.
        registry2 = AttachmentRegistry(grace_sec=0.05)
        done = threading.Event()
        registry2.install_shutdown(lambda reason: (fired.append(reason), done.set()))
        registry2.mark_service_started()
        assert done.wait(timeout=5.0), 'final-detach shutdown never fired'
        assert fired == ['final-detach']
        assert registry2.snapshot()['shutdown_pending'] is True
        # After shutdown begins, no new attachment is granted.
        assert registry2.acquire('conversation') is None
        assert registry2.renew('missing') is None

    def test_an_aborted_shutdown_reopens_and_retries_after_a_fresh_grace(self):
        registry = AttachmentRegistry(grace_sec=0.05)
        attempts: list[str] = []
        completed = threading.Event()

        def _shutdown(reason: str) -> bool:
            attempts.append(reason)
            if len(attempts) == 1:
                return False
            completed.set()
            return True

        registry.install_shutdown(_shutdown)
        registry.mark_service_started()

        assert completed.wait(timeout=5.0), 'deferred shutdown was never retried'
        assert attempts == ['final-detach', 'final-detach']
        assert registry.snapshot()['shutdown_pending'] is True

    @pytest.mark.parametrize('stream_state', ['open', 'closed', 'broken-pipe'])
    def test_a_shutdown_exception_reopens_and_retries(self, capsys, monkeypatch, stream_state):
        registry = AttachmentRegistry(grace_sec=0.05)
        attempts: list[str] = []
        completed = threading.Event()

        def _shutdown(reason: str) -> bool:
            attempts.append(reason)
            if len(attempts) == 1:
                raise RuntimeError('synthetic shutdown failure')
            completed.set()
            return True

        with monkeypatch.context() as patch:
            if stream_state != 'open':
                error = ValueError('closed') if stream_state == 'closed' else BrokenPipeError('gone')
                patch.setattr(sys, 'stderr', BrokenStream(error))
            registry.install_shutdown(_shutdown)
            registry.mark_service_started()
            assert completed.wait(timeout=5.0), 'the failed shutdown was not retried'
        assert attempts == ['final-detach', 'final-detach']
        captured = capsys.readouterr()
        if stream_state == 'open':
            assert 'retrying after grace' in captured.err
        assert captured.out == ''

    def test_keep_running_suppresses_final_detach(self):
        registry, clock = _registry(keep_running=True, grace_sec=0.05)
        fired: list[str] = []
        registry.install_shutdown(fired.append)
        registry.mark_service_started()

        assert self._evaluate(registry) is None
        clock.now += 1.0
        assert self._evaluate(registry) is None
        snap = registry.snapshot()
        assert snap['keep_running'] is True
        assert snap['grace_remaining_sec'] is None
        assert snap['shutdown_pending'] is False
        assert not fired

        control, control_clock = _registry(keep_running=False, grace_sec=0.05)
        control_fired: list[str] = []
        control_done = threading.Event()

        def shutdown_control(reason: str) -> None:
            control_fired.append(reason)
            control_done.set()

        control.install_shutdown(shutdown_control)
        control.mark_service_started()
        assert self._evaluate(control) == pytest.approx(0.05)
        control_clock.now += 1.0
        assert self._evaluate(control) <= 0
        control.mark_service_started()  # Wake the evaluator after advancing its clock.
        assert control_done.wait(timeout=5.0), 'nonresident control never shut down'
        assert control_fired == ['final-detach']
        assert control.snapshot()['shutdown_pending'] is True

    def test_keep_running_is_enforced_by_the_lifetime_decision(self):
        registry, _clock = _registry(keep_running=True)
        registry._service_started = True
        registry._shutdown = lambda _reason: True
        registry._grace_armed_at = 1.0

        assert self._evaluate(registry) is None
        assert registry._grace_armed_at is None

    def test_unpublished_pidfile_overrides_resident_mode(self):
        registry = AttachmentRegistry(keep_running=True, grace_sec=0.05)
        fired: list[str] = []
        done = threading.Event()
        registry.install_shutdown(lambda reason: (fired.append(reason), done.set()))

        registry.mark_service_started(force_nonresident=True)

        assert done.wait(timeout=5.0), 'unattachable resident daemon stayed alive'
        assert fired == ['final-detach']

    def test_service_not_started_never_arms_grace(self):
        registry, clock = _registry()
        fired: list[str] = []
        registry.install_shutdown(fired.append)
        clock.now += 500
        assert self._evaluate(registry) is None
        assert not fired

    def test_lease_expiry_starts_the_grace(self):
        registry, clock, fired = self._started()
        registry.acquire('conversation')
        clock.now += 20
        assert self._evaluate(registry) == pytest.approx(10.0)  # lease still live
        clock.now += 10.1  # lease expired
        assert self._evaluate(registry) == pytest.approx(30.0)
        clock.now += 30.1
        assert self._evaluate(registry) <= 0


class SnapshotTests:
    def test_snapshot_is_content_free(self):
        registry, clock = _registry()
        lease = registry.acquire('conversation')
        snap = registry.snapshot()
        # Counts and posture only: no lease ids or tokens.
        flat = repr(snap)
        assert lease['attachment_id'] not in flat
        assert 'who' not in flat
        assert snap['attachments'] == {'conversation': 1, 'operation': 0}
        assert snap['final_detach_grace_sec'] == 30.0
        assert snap['shutdown_pending'] is False

    def test_snapshot_reports_grace_remaining_while_armed(self):
        registry, clock = _registry()
        fired: list[str] = []
        registry.install_shutdown(fired.append)
        registry.mark_service_started()
        with registry._cond:
            registry._evaluate_locked()
        clock.now += 10
        remaining = registry.snapshot()['grace_remaining_sec']
        assert remaining == pytest.approx(20.0)


def test_module_singleton_install_and_reset():
    assert get_registry() is None
    registry = install_registry(AttachmentRegistry())
    assert get_registry() is registry
    reset_registry_for_tests()
    assert get_registry() is None


def test_failed_evaluator_start_does_not_poison_later_retry(monkeypatch):
    registry, _clock = _registry()
    real_start = threading.Thread.start
    monkeypatch.setattr(
        threading.Thread,
        'start',
        lambda _thread: (_ for _ in ()).throw(RuntimeError('thread unavailable')),
    )

    with pytest.raises(RuntimeError, match='thread unavailable'):
        registry.install_shutdown(lambda _reason: True)

    assert registry._evaluator is None
    monkeypatch.setattr(threading.Thread, 'start', real_start)
    registry._ensure_evaluator()
    assert registry._evaluator is not None
    registry._stop_for_tests()


def test_failed_evaluator_start_can_fall_back_to_the_calling_thread(monkeypatch):
    registry = AttachmentRegistry(grace_sec=0.0)
    fired: list[str] = []
    monkeypatch.setattr(
        threading.Thread,
        'start',
        lambda _thread: (_ for _ in ()).throw(RuntimeError('thread unavailable')),
    )

    with pytest.raises(RuntimeError, match='thread unavailable'):
        registry.install_shutdown(lambda reason: fired.append(reason))

    registry.supervise_in_current_thread(force_nonresident=True)

    assert fired == ['final-detach']
    assert registry.snapshot()['shutdown_pending'] is True


def test_aborted_shutdown_reuses_its_existing_evaluator_thread(monkeypatch):
    registry = AttachmentRegistry(grace_sec=0.01)
    attempts: list[str] = []
    completed = threading.Event()

    def _shutdown(reason: str) -> bool:
        attempts.append(reason)
        if len(attempts) == 1:
            return False
        completed.set()
        return True

    registry.install_shutdown(_shutdown)
    monkeypatch.setattr(
        threading.Thread,
        'start',
        lambda _thread: (_ for _ in ()).throw(RuntimeError('no more threads')),
    )
    registry.mark_service_started()

    assert completed.wait(timeout=5.0)
    assert attempts == ['final-detach', 'final-detach']


def _write_owned_pidfile(path) -> None:
    write_pidfile(path, {
        'schema': PIDFILE_SCHEMA,
        'state': STATE_RUNNING,
        'pid': os.getpid(),
    })


@pytest.fixture
def serving():
    from daecore.server.lifecycle import get_context

    return get_context()


@pytest.mark.parametrize('stderr_state', ['open', 'closed', 'broken-pipe', 'missing'])
def test_final_detach_publishes_draining_before_wait_and_exit(
    monkeypatch, tmp_path, serving, capsys, stderr_state,
):
    events: list[str] = []
    pidfile = tmp_path / 'daemon.pid'
    _write_owned_pidfile(pidfile)

    class _Controller:
        def request_drain(self):
            events.append('request-drain')
            return True

        def wait_for_drain(self):
            events.append('wait-for-drain')
            return DrainState.DRAINED

    class _Quiescence:
        def request_quiescence(self, reason):
            events.append(f'quiesce-{reason}')

        def wait_for_quiescence(self, *, timeout_sec):
            assert timeout_sec == 30.0
            events.append('wait-for-quiescence')
            return True

    monkeypatch.setattr('daecore.daemon.drain.get_controller', lambda: _Controller())
    monkeypatch.setattr(
        'daecore.daemon.quiescence.get_quiescence_controller',
        lambda: _Quiescence(),
    )
    monkeypatch.setattr(
        'daecore.server.maintenance.publish_pidfile_state_draining',
        lambda: events.append('publish-draining'),
    )
    monkeypatch.setattr(
        'daecore.server.watch.service.WatcherService.close',
        lambda *_a, **_k: events.append('stop-watchers'),
    )
    with monkeypatch.context() as streams:
        if stderr_state != 'open':
            streams.setattr(sys, 'stderr', {
                'closed': BrokenStream(ValueError('closed stderr')),
                'broken-pipe': BrokenStream(BrokenPipeError('broken stderr')),
                'missing': None,
            }[stderr_state])
        daemon_stop.drain_and_exit(
            pidfile,
            reason='final-detach',
            exit_process=lambda code: events.append(f'exit-{code}'),
        )

    assert events == [
        'request-drain',
        'publish-draining',
        'wait-for-drain',
        'quiesce-daemon shutdown: final-detach',
        'wait-for-quiescence',
        'stop-watchers',
        'exit-0',
    ]
    assert not pidfile.exists()
    captured = capsys.readouterr()
    assert captured.out == ''
    if stderr_state == 'open':
        assert 'daemon shutting down' in captured.err
        assert 'final-detach; a new attachment will demand-start a successor' in captured.err
    else:
        assert captured.err == ''


def test_final_detach_reopens_and_retries_when_durable_work_is_active(
    monkeypatch, tmp_path, serving,
):
    events: list[str] = []
    pidfile = tmp_path / 'daemon.pid'
    _write_owned_pidfile(pidfile)

    class _Controller:
        def request_drain(self):
            events.append('request-drain')
            return True

        def wait_for_drain(self):
            events.append('wait-for-drain')
            return DrainState.DRAINED

        def reopen_after_failed_maintenance(self):
            events.append('reopen-drain')
            return True

    class _Snapshot:
        active_units = (('automatic-index-build', 1),)

    class _Quiescence:
        def request_quiescence(self, _reason):
            events.append('admission-closed')

        def wait_for_quiescence(self, *, timeout_sec):
            assert timeout_sec == 30.0
            events.append('wait')
            return False

        def snapshot(self):
            return _Snapshot()

        def reopen_after_failed_maintenance(self):
            events.append('reopen-quiescence')
            return True

    monkeypatch.setattr('daecore.daemon.drain.get_controller', lambda: _Controller())
    monkeypatch.setattr(
        'daecore.daemon.quiescence.get_quiescence_controller',
        lambda: _Quiescence(),
    )
    monkeypatch.setattr(
        'daecore.server.maintenance.publish_pidfile_state_draining', lambda: None,
    )
    monkeypatch.setattr(
        'daecore.server.maintenance.publish_pidfile_state_running',
        lambda: events.append('publish-running'),
    )
    monkeypatch.setattr(
        'daecore.server.watch.service.WatcherService.close',
        lambda *_a, **_k: events.append('watchers-stopped'),
    )
    def note(_message, *, bounded):
        assert bounded is True
        events.append('waiting')

    monkeypatch.setattr(daemon_notes, 'stderr_note', note)

    completed = daemon_stop.drain_and_exit(
        pidfile, reason='final-detach',
        exit_process=lambda _code: events.append('exited'),
    )

    assert completed is False
    assert events == [
        'waiting', 'request-drain', 'wait-for-drain', 'admission-closed', 'wait',
        'reopen-quiescence', 'reopen-drain', 'publish-running', 'waiting',
    ]
    assert pidfile.exists()
    assert not serving.snapshot().stopping


def test_final_detach_reopens_instead_of_killing_a_forced_request(
    monkeypatch, tmp_path, serving,
):
    events: list[str] = []
    pidfile = tmp_path / 'daemon.pid'
    _write_owned_pidfile(pidfile)

    class _Controller:
        def request_drain(self):
            return True

        def wait_for_drain(self):
            return DrainState.FORCED

        def reopen_after_failed_maintenance(self):
            events.append('reopen-drain')
            return True

    monkeypatch.setattr('daecore.daemon.drain.get_controller', lambda: _Controller())
    monkeypatch.setattr(
        'daecore.server.maintenance.publish_pidfile_state_draining', lambda: None,
    )
    monkeypatch.setattr(
        'daecore.server.maintenance.publish_pidfile_state_running',
        lambda: events.append('publish-running'),
    )
    monkeypatch.setattr(
        'daecore.server.watch.service.WatcherService.close',
        lambda *_a, **_k: events.append('watchers-stopped'),
    )
    completed = daemon_stop.drain_and_exit(
        pidfile, reason='final-detach',
        exit_process=lambda _code: events.append('exited'),
    )

    assert completed is False
    assert events == ['reopen-drain', 'publish-running']
    assert pidfile.exists()
    assert not serving.snapshot().stopping


def _held_drain(monkeypatch, events, *, final):
    """Shutdown doubles for a drain the stop request's caller already holds."""
    class _Controller:
        def request_drain(self):
            events.append('request-drain')
            return False

        def wait_for_drain(self):
            events.append('wait-for-drain')
            return final

        def reopen_after_failed_maintenance(self):
            events.append('reopen-drain')
            return True

    class _Quiescence:
        def request_quiescence(self, reason):
            events.append(f'quiesce-{reason}')

        def wait_for_quiescence(self, *, timeout_sec):
            events.append('wait-for-quiescence')
            return True

    monkeypatch.setattr('daecore.daemon.drain.get_controller', lambda: _Controller())
    monkeypatch.setattr('daecore.daemon.quiescence.get_quiescence_controller', lambda: _Quiescence())
    monkeypatch.setattr(
        'daecore.server.maintenance.publish_pidfile_state_draining', lambda: events.append('publish-draining'),
    )
    monkeypatch.setattr(
        'daecore.server.maintenance.publish_pidfile_state_running', lambda: events.append('publish-running'),
    )
    monkeypatch.setattr('daecore.server.watch.service.WatcherService.close', lambda *_a, **_k: events.append('stop-watchers'))


def test_a_stop_request_completes_the_drain_its_caller_holds(monkeypatch, tmp_path, serving):
    events: list[str] = []
    pidfile = tmp_path / 'daemon.pid'
    _write_owned_pidfile(pidfile)
    _held_drain(monkeypatch, events, final=DrainState.DRAINED)

    daemon_stop.drain_and_exit(
        pidfile, reason='stop request', adopt=True,
        exit_process=lambda code: events.append(f'exit-{code}'),
    )

    assert events == [
        'request-drain', 'wait-for-drain', 'quiesce-daemon shutdown: stop request',
        'wait-for-quiescence', 'stop-watchers', 'exit-0',
    ]
    assert not pidfile.exists()


def test_a_failed_stop_request_leaves_its_callers_drain_alone(monkeypatch, tmp_path, serving):
    events: list[str] = []
    pidfile = tmp_path / 'daemon.pid'
    _write_owned_pidfile(pidfile)
    _held_drain(monkeypatch, events, final=DrainState.FORCED)

    completed = daemon_stop.drain_and_exit(
        pidfile, reason='stop request', adopt=True,
        exit_process=lambda code: events.append(f'exit-{code}'),
    )

    # The caller owns that drain, so nothing reopens admission or republishes the pidfile.
    assert completed is False
    assert events == ['request-drain', 'wait-for-drain']
    assert pidfile.exists()


def test_a_stop_request_runs_the_installed_shutdown_in_adopt_mode():
    registry = AttachmentRegistry(keep_running=True)
    assert registry.request_exit('stop request') is False
    done = threading.Event()
    calls = []
    registry.install_shutdown(lambda reason, adopt=False: (calls.append((reason, adopt)), done.set()))

    assert registry.request_exit('stop request') is True
    assert done.wait(5)
    assert calls == [('stop request', True)]
