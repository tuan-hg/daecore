"""Bounded watcher queue contract: coalescing, overload recovery, and lifecycle."""
from __future__ import annotations

import sys
import threading

import pytest

from daecore.server.change_queue import (
    CoalescingChangeQueue,
    QueueOutcome,
    QueueRetry,
)
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_shutdown_timeout_keeps_one_worker_and_retains_late_retry():
    entered, release = threading.Event(), threading.Event()
    applied, blocked = [], []

    def apply(key, _scope, _payload):
        applied.append(key)
        if key == 'first.md':
            entered.set()
            assert release.wait(5)
            return QueueOutcome.RETRY
        return QueueOutcome.APPLIED

    queue = CoalescingChangeQueue(
        name='bounded-close', quiet_seconds=0, max_wait_seconds=0, limit=4,
        apply=apply, recover=lambda *_a: QueueOutcome.APPLIED,
        on_exhausted=lambda *args: blocked.append(args),
    )
    try:
        queue.enqueue('first.md', scope='one', payload=None)
        assert entered.wait(5)
        queue.enqueue('second.md', scope='two', payload=None)
        with pytest.raises(TimeoutError, match='still running'):
            queue.close(drain=True, timeout=0.01)
        assert applied == ['first.md'], 'shutdown ran a second batch beside the live worker'
        assert not queue.enqueue('new.md', scope='three', payload=None)
        assert queue.snapshot().worker_running
    finally:
        release.set()
        queue.close(drain=True, timeout=5)
    assert applied == ['first.md', 'second.md']
    assert len(blocked) == 1 and blocked[0][0] == 'one'
    assert queue.snapshot().blocked_scopes == ('one',)
    assert not queue.snapshot().worker_running


@pytest.mark.parametrize('stage', ['construct', 'start'])
def test_failed_worker_start_retains_pending_changes_and_allows_retry(monkeypatch, stage):
    real_thread = threading.Thread
    real_start = threading.Thread.start
    failure = MemoryError if stage == 'construct' else RuntimeError
    attempts = 0
    applied = []
    done = threading.Event()

    def fail_once():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise failure('thread unavailable')

    def construct(*args, **kwargs):
        fail_once()
        return real_thread(*args, **kwargs)

    def start(thread):
        fail_once()
        real_start(thread)

    def apply(key, _scope, _payload):
        applied.append(key)
        if len(applied) == 2:
            done.set()
        return QueueOutcome.APPLIED

    if stage == 'construct':
        monkeypatch.setattr(threading, 'Thread', construct)
    else:
        monkeypatch.setattr(threading.Thread, 'start', start)
    queue = CoalescingChangeQueue(
        name='start-retry', quiet_seconds=0, max_wait_seconds=0, limit=4,
        apply=apply, recover=lambda *_a: QueueOutcome.APPLIED,
    )
    try:
        with pytest.raises(failure, match='unavailable'):
            queue.enqueue('first.md', scope='workspace', payload=None)
        assert queue.snapshot().pending_paths == 1
        assert not queue.snapshot().worker_running
        queue.enqueue('second.md', scope='workspace', payload=None)
        assert done.wait(5), 'retained changes never reached a replacement worker'
        assert applied == ['first.md', 'second.md']
    finally:
        queue.close(drain=True)


def _queue(*, limit=4):
    clock = _Clock()
    applied = []
    recovered = []
    overflows = []
    queue = CoalescingChangeQueue(
        name="test",
        quiet_seconds=2.0,
        max_wait_seconds=10.0,
        limit=limit,
        apply=lambda key, scope, payload: (
            applied.append((key, scope, payload)), QueueOutcome.APPLIED
        )[1],
        recover=lambda scope, payload: (
            recovered.append((scope, payload)), QueueOutcome.APPLIED
        )[1],
        on_overflow=lambda scope, dropped: overflows.append((scope, dropped)),
        clock=clock,
        autostart=False,
    )
    return queue, clock, applied, recovered, overflows


def test_same_path_coalesces_and_quiet_window_slides_without_moving_max_wait():
    queue, clock, applied, _recovered, _overflows = _queue()
    queue.enqueue("a.md", scope="ws-a", payload="A")
    clock.now = 1.0
    queue.enqueue("a.md", scope="ws-a", payload="A2")

    assert queue.snapshot().pending_paths == 1
    assert queue.drain_ready(now=2.5) == 0
    assert queue.drain_ready(now=3.0) == 1
    assert applied == [("a.md", "ws-a", "A2")]


def test_max_wait_bounds_a_continuously_modified_path():
    queue, clock, applied, _recovered, _overflows = _queue()
    queue.enqueue("hot.md", scope="ws-a", payload="v0")
    for second in range(1, 11):
        clock.now = float(second)
        queue.enqueue("hot.md", scope="ws-a", payload=f"v{second}")

    assert queue.drain_ready(now=10.0) == 1
    assert applied == [("hot.md", "ws-a", "v10")]


def test_overflow_discards_stale_paths_for_scope_and_recovers_once():
    queue, clock, applied, recovered, overflows = _queue(limit=2)
    queue.enqueue("a.md", scope="ws-a", payload="A")
    queue.enqueue("b.md", scope="ws-a", payload="A")
    queue.enqueue("c.md", scope="ws-a", payload="A-new")

    snapshot = queue.snapshot()
    assert snapshot.pending_paths == 0
    assert snapshot.dirty_scopes == ("ws-a",)
    assert overflows == [("ws-a", 2)]

    clock.now = 2.0
    assert queue.drain_ready(now=clock.now) == 1
    assert applied == []
    assert recovered == [("ws-a", "A-new")]


def test_dirty_scope_absorbs_later_events_without_rebuilding_a_path_backlog():
    queue, clock, _applied, recovered, _overflows = _queue(limit=1)
    queue.enqueue("a.md", scope="ws-a", payload="A")
    queue.enqueue("b.md", scope="ws-a", payload="A")
    for index in range(100):
        clock.now += 0.01
        queue.enqueue(f"storm-{index}.md", scope="ws-a", payload=f"v{index}")

    snapshot = queue.snapshot()
    assert snapshot.pending_paths == 0
    assert snapshot.dirty_scopes == ("ws-a",)
    assert queue.drain_ready(now=clock.now + 2.0) == 1
    assert recovered == [("ws-a", "v99")]


def test_overflow_is_scoped_and_does_not_discard_another_workspace():
    queue, _clock, applied, recovered, _overflows = _queue(limit=2)
    queue.enqueue("a.md", scope="ws-a", payload="A")
    queue.enqueue("b.md", scope="ws-b", payload="B")
    queue.enqueue("c.md", scope="ws-a", payload="A2")

    snapshot = queue.snapshot()
    assert snapshot.pending_paths == 1
    assert snapshot.dirty_scopes == ("ws-a",)
    assert queue.drain_ready(now=2.0) == 2
    assert applied == [("b.md", "ws-b", "B")]
    assert recovered == [("ws-a", "A2")]


def test_drain_now_flushes_each_path_or_dirty_scope_exactly_once():
    queue, _clock, applied, recovered, _overflows = _queue(limit=2)
    queue.enqueue("a.md", scope="ws-a", payload="A")
    queue.enqueue("b.md", scope="ws-b", payload="B")
    queue.enqueue("c.md", scope="ws-a", payload="A2")

    assert queue.drain_now() == 2
    assert applied == [("b.md", "ws-b", "B")]
    assert recovered == [("ws-a", "A2")]
    assert queue.snapshot().pending_paths == 0
    assert queue.snapshot().dirty_scopes == ()


def test_close_drain_surfaces_a_retry_instead_of_silently_discarding_it():
    applied = []
    exhausted = []
    queue = CoalescingChangeQueue(
        name='shutdown-drain',
        quiet_seconds=30.0,
        max_wait_seconds=60.0,
        limit=4,
        apply=lambda key, _scope, _payload: (
            applied.append(key), QueueOutcome.RETRY
        )[1],
        recover=lambda _scope, _payload: QueueOutcome.APPLIED,
        on_exhausted=lambda scope, attempts, reason: exhausted.append(
            (scope, attempts, reason)
        ),
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='A')

    queue.close(drain=True)

    snapshot = queue.snapshot()
    assert applied == ['a.md']
    assert snapshot.closed is True
    assert snapshot.pending_paths == 0
    assert snapshot.blocked_scopes == ('ws-a',)
    assert exhausted == [
        ('ws-a', 1, 'shutdown drain could not apply path a.md: callback requested retry'),
    ]


def test_failed_callback_is_requeued_with_backoff_instead_of_spinning():
    clock = _Clock()
    outcomes = [QueueOutcome.RETRY, QueueOutcome.APPLIED]
    applied = []
    queue = CoalescingChangeQueue(
        name='retry',
        quiet_seconds=2.0,
        max_wait_seconds=10.0,
        limit=4,
        apply=lambda key, scope, payload: (
            applied.append((clock.now, key)), outcomes.pop(0)
        )[1],
        recover=lambda _scope, _payload: True,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='A')

    clock.now = 2.0
    assert queue.drain_ready(now=clock.now) == 1
    assert queue.snapshot().pending_paths == 1
    assert queue.drain_ready(now=clock.now) == 0

    clock.now = 6.0
    assert queue.drain_ready(now=clock.now) == 1
    assert applied == [(2.0, 'a.md'), (6.0, 'a.md')]
    assert queue.snapshot().pending_paths == 0


def test_callback_exception_retries_instead_of_dropping_the_change():
    clock = _Clock()
    calls = []
    errors = []

    def _apply(key, _scope, _payload):
        calls.append(key)
        if len(calls) == 1:
            raise RuntimeError('transient failure')
        return QueueOutcome.APPLIED

    queue = CoalescingChangeQueue(
        name='exception-retry',
        quiet_seconds=1.0,
        max_wait_seconds=10.0,
        limit=4,
        apply=_apply,
        recover=lambda _scope, _payload: QueueOutcome.APPLIED,
        on_error=lambda kind, identity, error: errors.append(
            (kind, identity, type(error).__name__)
        ),
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='A')

    clock.now = 1.0
    assert queue.drain_ready(now=clock.now) == 1
    assert queue.snapshot().pending_paths == 1
    clock.now = 2.0
    assert queue.drain_ready(now=clock.now) == 1

    assert calls == ['a.md', 'a.md']
    assert errors == [('path', 'a.md', 'RuntimeError')]


def test_a_failing_observer_is_noted_and_never_stops_the_queue(capsys):
    clock = _Clock()

    def _observer(*_args):
        raise RuntimeError('observer down')

    def _recover(_scope, _payload):
        raise RuntimeError('recovery failed')

    queue = CoalescingChangeQueue(
        name='observed', quiet_seconds=1.0, max_wait_seconds=10.0, limit=1,
        apply=lambda _key, _scope, _payload: QueueOutcome.APPLIED, recover=_recover,
        on_overflow=_observer, on_error=_observer, on_exhausted=_observer,
        max_attempts=1, clock=clock, autostart=False,
    )
    assert queue.enqueue('a.md', scope='ws-a', payload='A')
    assert queue.enqueue('b.md', scope='ws-a', payload='A')
    clock.now = 1.0
    queue.drain_ready(now=clock.now)

    assert queue.snapshot().blocked_scopes == ('ws-a',)
    assert capsys.readouterr().err.count('observed queue could not report (observer down)') == 3


@BROKEN_STREAM_ERRORS
def test_a_broken_stderr_never_costs_a_failed_apply_its_retry(monkeypatch, stream_error):
    clock = _Clock()

    def _apply(_key, _scope, _payload):
        raise RuntimeError('apply down')

    def _observer(*_args):
        raise RuntimeError('observer down')

    queue = CoalescingChangeQueue(
        name='observed', quiet_seconds=1.0, max_wait_seconds=10.0, limit=4,
        apply=_apply, recover=lambda _scope, _payload: QueueOutcome.APPLIED,
        on_error=_observer, clock=clock, autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='A')
    monkeypatch.setattr(sys, 'stderr', BrokenStream(stream_error))

    clock.now = 1.0
    assert queue.drain_ready(now=clock.now) == 1

    assert queue.snapshot().pending_paths == 1


def test_path_retry_exhaustion_promotes_once_then_scope_failure_blocks():
    clock = _Clock()
    exhausted = []
    queue = CoalescingChangeQueue(
        name='bounded-retry',
        quiet_seconds=1.0,
        max_wait_seconds=10.0,
        limit=4,
        apply=lambda _key, _scope, _payload: QueueOutcome.RETRY,
        recover=lambda _scope, _payload: QueueOutcome.RETRY,
        on_exhausted=lambda scope, attempts, reason: exhausted.append(
            (scope, attempts, reason)
        ),
        max_attempts=2,
        retry_base_seconds=1.0,
        retry_max_seconds=2.0,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='A')

    for now in (1.0, 2.0, 4.0, 5.0):
        clock.now = now
        queue.drain_ready(now=now)

    snapshot = queue.snapshot()
    assert snapshot.pending_paths == 0
    assert snapshot.dirty_scopes == ()
    assert snapshot.blocked_scopes == ('ws-a',)
    assert exhausted == [('ws-a', 2, 'recovery callback requested retry')]


def test_full_queue_collapses_the_scope_using_capacity_not_new_workspace():
    queue, _clock, _applied, _recovered, overflows = _queue(limit=2)
    queue.enqueue('a.md', scope='ws-a', payload='A1')
    queue.enqueue('b.md', scope='ws-a', payload='A2')
    queue.enqueue('c.md', scope='ws-b', payload='B1')

    snapshot = queue.snapshot()
    assert snapshot.pending_paths == 1
    assert snapshot.dirty_scopes == ('ws-a',)
    assert overflows == [('ws-a', 2)]


def test_scope_retry_absorbs_paths_arriving_during_recovery():
    clock = _Clock()
    recovery_calls = []
    queue = None

    def _recover(scope, payload):
        recovery_calls.append((scope, payload))
        queue.enqueue('late.md', scope=scope, payload='newest')
        return QueueOutcome.RETRY

    queue = CoalescingChangeQueue(
        name='concurrent-recovery',
        quiet_seconds=1.0,
        max_wait_seconds=10.0,
        limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED,
        recover=_recover,
        max_attempts=3,
        retry_base_seconds=1.0,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='old')
    queue.enqueue('b.md', scope='ws-a', payload='overflow')

    clock.now = 1.0
    queue.drain_ready(now=clock.now)

    snapshot = queue.snapshot()
    assert recovery_calls == [('ws-a', 'overflow')]
    assert snapshot.pending_paths == 0
    assert snapshot.dirty_scopes == ('ws-a',)


def test_scope_exhaustion_absorbs_concurrent_paths_before_blocking():
    clock = _Clock()
    queue = None

    def _recover(scope, _payload):
        queue.enqueue('late.md', scope=scope, payload='newest')
        return QueueOutcome.RETRY

    queue = CoalescingChangeQueue(
        name='concurrent-exhaustion',
        quiet_seconds=1.0,
        max_wait_seconds=10.0,
        limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED,
        recover=_recover,
        max_attempts=1,
        retry_base_seconds=1.0,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='old')
    queue.enqueue('b.md', scope='ws-a', payload='overflow')

    clock.now = 1.0
    queue.drain_ready(now=clock.now)

    snapshot = queue.snapshot()
    assert snapshot.pending_paths == 0
    assert snapshot.dirty_scopes == ()
    assert snapshot.blocked_scopes == ('ws-a',)


def test_unblock_scope_rearms_with_fresh_bounded_attempts():
    clock = _Clock()
    calls = []

    def _recover(scope, payload):
        calls.append((scope, payload))
        return QueueOutcome.RETRY if len(calls) == 1 else QueueOutcome.APPLIED

    queue = CoalescingChangeQueue(
        name='unblock',
        quiet_seconds=1.0,
        max_wait_seconds=10.0,
        limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED,
        recover=_recover,
        max_attempts=1,
        retry_base_seconds=1.0,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='old')
    queue.enqueue('b.md', scope='ws-a', payload='overflow')
    clock.now = 1.0
    queue.drain_ready(now=clock.now)
    assert queue.snapshot().blocked_scopes == ('ws-a',)
    # Blocked scopes retain payloads without re-arming.
    assert queue.enqueue('c.md', scope='ws-a', payload='newest') is True
    assert queue.snapshot().pending_paths == 0

    assert queue.unblock_scope('ws-a') is True
    assert queue.unblock_scope('ws-a') is False
    snapshot = queue.snapshot()
    assert snapshot.blocked_scopes == ()
    assert snapshot.dirty_scopes == ('ws-a',)

    clock.now = 2.0
    queue.drain_ready(now=clock.now)
    assert calls[-1] == ('ws-a', 'newest')
    assert queue.snapshot().blocked_scopes == ()


def test_a_change_after_the_cooldown_rearms_a_blocked_scope():
    clock = _Clock()
    calls, rearmed = [], []

    def _recover(scope, payload):
        calls.append((scope, payload))
        return QueueOutcome.RETRY if len(calls) == 1 else QueueOutcome.APPLIED

    queue = CoalescingChangeQueue(
        name='cooldown',
        quiet_seconds=1.0,
        max_wait_seconds=10.0,
        limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED,
        recover=_recover,
        on_rearmed=rearmed.append,
        max_attempts=1,
        retry_base_seconds=1.0,
        blocked_cooldown_seconds=30.0,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='old')
    queue.enqueue('b.md', scope='ws-a', payload='overflow')
    clock.now = 1.0
    queue.drain_ready(now=clock.now)
    assert queue.snapshot().blocked_scopes == ('ws-a',)

    # Inside the cooldown a change is held; the scope stays blocked.
    clock.now = 30.9
    assert queue.enqueue('c.md', scope='ws-a', payload='inside') is True
    assert queue.snapshot().blocked_scopes == ('ws-a',)
    assert rearmed == []

    clock.now = 31.0
    assert queue.enqueue('d.md', scope='ws-a', payload='after') is True
    assert rearmed == ['ws-a']
    snapshot = queue.snapshot()
    assert snapshot.blocked_scopes == () and snapshot.dirty_scopes == ('ws-a',)
    # The re-armed recovery waits out its quiet window like any new change.
    queue.drain_ready(now=31.5)
    assert len(calls) == 1
    queue.drain_ready(now=32.0)
    assert calls[-1] == ('ws-a', 'after')
    assert queue.snapshot().blocked_scopes == ()


def test_a_change_held_during_the_cooldown_rearms_the_scope_when_it_ends():
    clock = _Clock()
    calls, rearmed = [], []

    def _recover(scope, payload):
        calls.append((scope, payload))
        return QueueOutcome.RETRY if len(calls) == 1 else QueueOutcome.APPLIED

    queue = CoalescingChangeQueue(
        name='held',
        quiet_seconds=1.0,
        max_wait_seconds=10.0,
        limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED,
        recover=_recover,
        on_rearmed=rearmed.append,
        max_attempts=1,
        retry_base_seconds=1.0,
        blocked_cooldown_seconds=30.0,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='old')
    queue.enqueue('b.md', scope='ws-a', payload='overflow')
    clock.now = 1.0
    queue.drain_ready(now=clock.now)
    clock.now = 30.0
    queue.enqueue('c.md', scope='ws-a', payload='repaired')
    clock.now = 30.5
    queue.enqueue('d.md', scope='ws-a', payload='newest')
    queue.drain_ready(now=30.9)
    assert queue.snapshot().blocked_scopes == ('ws-a',) and rearmed == []
    # No further change arrives; the held ones re-arm one recovery at the
    # cooldown's end, after their own quiet window.
    queue.drain_ready(now=31.0)
    assert rearmed == ['ws-a'] and len(calls) == 1
    queue.drain_ready(now=31.5)
    assert calls == [('ws-a', 'overflow'), ('ws-a', 'newest')]
    assert queue.snapshot().blocked_scopes == ()


def test_a_change_during_the_failed_attempt_is_held_until_the_cooldown_ends():
    clock = _Clock()
    calls = []
    queue = None

    def _recover(scope, payload):
        calls.append(payload)
        if len(calls) == 1:
            queue.enqueue('late.md', scope=scope, payload='concurrent')
            return QueueOutcome.RETRY
        return QueueOutcome.APPLIED

    queue = CoalescingChangeQueue(
        name='held-late', quiet_seconds=1.0, max_wait_seconds=10.0, limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED, recover=_recover,
        max_attempts=1, retry_base_seconds=1.0, blocked_cooldown_seconds=30.0,
        clock=clock, autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='old')
    queue.enqueue('b.md', scope='ws-a', payload='overflow')
    clock.now = 1.0
    queue.drain_ready(now=clock.now)
    assert queue.snapshot().blocked_scopes == ('ws-a',)
    queue.drain_ready(now=30.9)
    assert calls == ['overflow']
    queue.drain_ready(now=31.0)
    assert calls == ['overflow', 'concurrent']


def test_the_worker_wakes_for_a_held_change_with_no_later_event():
    recovered = threading.Event()
    calls = []

    def _recover(_scope, payload):
        calls.append(payload)
        if len(calls) == 1:
            return QueueOutcome.RETRY
        recovered.set()
        return QueueOutcome.APPLIED

    queue = CoalescingChangeQueue(
        name='held-worker', quiet_seconds=0.01, max_wait_seconds=0.05, limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED, recover=_recover,
        max_attempts=1, retry_base_seconds=0.01, blocked_cooldown_seconds=0.3,
    )
    try:
        queue.enqueue('a.md', scope='ws-a', payload='old')
        queue.enqueue('b.md', scope='ws-a', payload='overflow')
        for _ in range(500):
            if queue.snapshot().blocked_scopes:
                break
            threading.Event().wait(0.01)
        queue.enqueue('c.md', scope='ws-a', payload='repaired')
        assert recovered.wait(5)
        assert calls == ['overflow', 'repaired']
    finally:
        queue.close(timeout=5)


def test_a_shutdown_drain_finishes_and_keeps_a_held_change_blocked():
    calls = []

    def _recover(_scope, payload):
        calls.append(payload)
        return QueueOutcome.RETRY

    queue = CoalescingChangeQueue(
        name='held-shutdown', quiet_seconds=0.01, max_wait_seconds=0.05, limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED, recover=_recover,
        max_attempts=1, retry_base_seconds=0.01, blocked_cooldown_seconds=60.0,
    )
    queue.enqueue('a.md', scope='ws-a', payload='old')
    queue.enqueue('b.md', scope='ws-a', payload='overflow')
    for _ in range(500):
        if queue.snapshot().blocked_scopes:
            break
        threading.Event().wait(0.01)
    queue.enqueue('c.md', scope='ws-a', payload='held')
    queue.close(drain=True, timeout=2)
    assert calls == ['overflow']
    assert queue.snapshot().blocked_scopes == ('ws-a',)


def test_scope_retry_merger_reconciles_narrowed_payload_with_concurrent_paths():
    clock = _Clock()
    calls = []
    merges = []
    queue = None

    def _recover(scope, payload):
        calls.append((scope, payload))
        if len(calls) == 1:
            queue.enqueue('late.md', scope=scope, payload='concurrent')
            return QueueRetry(payload='narrowed')
        return QueueOutcome.APPLIED

    def _merge(retry_payload, concurrent, dirty_payload):
        merges.append((retry_payload, concurrent, dirty_payload))
        return (retry_payload, tuple(key for key, _payload in concurrent))

    queue = CoalescingChangeQueue(
        name='merge-recovery',
        quiet_seconds=1.0,
        max_wait_seconds=10.0,
        limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED,
        recover=_recover,
        retry_base_seconds=1.0,
        merge_scope_retry=_merge,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='full-inventory')
    queue.enqueue('b.md', scope='ws-a', payload='overflow')

    clock.now = 1.0
    queue.drain_ready(now=clock.now)
    clock.now = 2.0
    queue.drain_ready(now=clock.now)

    assert merges == [('narrowed', [('late.md', 'concurrent')], None)]
    # Without the merger the newest concurrent payload would win and the
    # narrowing would be lost; the merged payload must reach the next retry.
    assert calls[1] == ('ws-a', ('narrowed', ('late.md',)))


def test_scope_retry_can_narrow_its_next_recovery_payload():
    clock = _Clock()
    calls = []

    def _recover(scope, payload):
        calls.append((scope, payload))
        if len(calls) == 1:
            return QueueRetry(payload='only-the-failed-paths')
        return QueueOutcome.APPLIED

    queue = CoalescingChangeQueue(
        name='narrow-recovery',
        quiet_seconds=1.0,
        max_wait_seconds=10.0,
        limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED,
        recover=_recover,
        retry_base_seconds=1.0,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='full-inventory')
    queue.enqueue('b.md', scope='ws-a', payload='overflow')

    clock.now = 1.0
    queue.drain_ready(now=clock.now)
    clock.now = 2.0
    queue.drain_ready(now=clock.now)

    assert calls == [
        ('ws-a', 'overflow'),
        ('ws-a', 'only-the-failed-paths'),
    ]


def test_defer_reschedules_without_consuming_bounded_attempts():
    # A maintenance fence can outlast every retry delay; refusals must
    # therefore never march a path/scope toward the terminal blocked state.
    clock = _Clock()
    outcomes = []
    exhausted = []

    def _apply(_key, _scope, _payload):
        outcomes.append('apply')
        return QueueOutcome.DEFER

    queue = CoalescingChangeQueue(
        name='fenced',
        quiet_seconds=1.0,
        max_wait_seconds=4.0,
        limit=4,
        apply=_apply,
        recover=lambda *_args: QueueOutcome.APPLIED,
        on_exhausted=lambda *args: exhausted.append(args),
        max_attempts=2,
        retry_base_seconds=1.0,
        retry_max_seconds=4.0,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='v1')
    # Far more deliveries than max_attempts: each defer re-files the path
    # (never dirty, never blocked) and pushes not_before by retry_max.
    for _ in range(5):
        clock.now += 5.0
        queue.drain_ready(now=clock.now)
    snapshot = queue.snapshot()
    assert len(outcomes) == 5
    assert snapshot.pending_paths == 1
    assert snapshot.dirty_scopes == ()
    assert snapshot.blocked_scopes == ()
    assert exhausted == []


def test_deferred_scope_recovery_keeps_the_dirty_scope_unblocked():
    clock = _Clock()
    recoveries = []
    exhausted = []

    def _recover(scope, payload):
        recoveries.append((scope, payload))
        return QueueOutcome.DEFER

    queue = CoalescingChangeQueue(
        name='fenced-scope',
        quiet_seconds=1.0,
        max_wait_seconds=4.0,
        limit=1,
        apply=lambda *_args: QueueOutcome.APPLIED,
        recover=_recover,
        on_exhausted=lambda *args: exhausted.append(args),
        max_attempts=2,
        retry_base_seconds=1.0,
        retry_max_seconds=4.0,
        clock=clock,
        autostart=False,
    )
    queue.enqueue('a.md', scope='ws-a', payload='v1')
    queue.enqueue('b.md', scope='ws-a', payload='v2')  # overflow -> dirty scope
    for _step in range(5):
        clock.now += 5.0
        queue.drain_ready(now=clock.now)
    snapshot = queue.snapshot()
    assert len(recoveries) == 5
    assert snapshot.dirty_scopes == ('ws-a',)
    assert snapshot.blocked_scopes == ()
    assert exhausted == []


def test_request_scope_recovery_marks_dirty_and_absorbs_path_hints():
    queue, clock, applied, recovered, _overflows = _queue()
    queue.enqueue("a.md", scope="ws-a", payload="A")
    queue.enqueue("b.md", scope="ws-b", payload="B")

    assert queue.request_scope_recovery("ws-a", payload="CFG-A") is True

    snapshot = queue.snapshot()
    assert "ws-a" in snapshot.dirty_scopes
    # ws-a path hints are absorbed by the authoritative pass; ws-b keeps its
    # ordinary pending path.
    assert snapshot.pending_paths == 1
    clock.now = 3.0
    queue.drain_ready(now=3.0)
    assert ("ws-a", "CFG-A") in recovered
    assert ("b.md", "ws-b", "B") in applied


def test_enqueue_on_dirty_scope_routes_through_the_scope_merger():
    """A new event landing on a dirty scope must not blindly clobber a
    narrowed retry payload — the owner-supplied merger reconciles them, the
    same as the out-of-lock absorption path."""
    clock = _Clock()
    merges = []

    def _merge(retry_payload, concurrent, dirty_payload):
        merges.append((retry_payload, concurrent, dirty_payload))
        return f"{retry_payload}+{concurrent[0][0]}"

    queue = CoalescingChangeQueue(
        name="test",
        quiet_seconds=2.0,
        max_wait_seconds=10.0,
        limit=4,
        apply=lambda key, scope, payload: QueueOutcome.APPLIED,
        recover=lambda scope, payload: QueueOutcome.APPLIED,
        merge_scope_retry=_merge,
        clock=clock,
        autostart=False,
    )
    queue.request_scope_recovery("ws-a", payload="NARROWED")

    queue.enqueue("late.md", scope="ws-a", payload="EVENT")

    assert merges == [("NARROWED", [("late.md", "EVENT")], None)]
    assert queue._dirty["ws-a"].payload == "NARROWED+late.md"


def test_enqueue_on_dirty_scope_without_merger_keeps_newest_payload():
    queue, _clock, _applied, _recovered, _overflows = _queue()
    queue.request_scope_recovery("ws-a", payload="OLD")

    queue.enqueue("late.md", scope="ws-a", payload="NEW")

    assert queue._dirty["ws-a"].payload == "NEW"


def test_request_scope_recovery_rearms_a_blocked_scope_with_fresh_attempts():
    queue, clock, _applied, recovered, _overflows = _queue()
    queue.enqueue("a.md", scope="ws-a", payload="A")
    # Exhaust the scope into the blocked state via repeated recovery failure.
    queue._dirty["ws-a"] = queue._pending.pop("a.md")
    pending = queue._dirty["ws-a"]
    pending.attempts = 99
    queue._blocked["ws-a"] = queue._dirty.pop("ws-a")

    assert queue.request_scope_recovery("ws-a", payload="CFG-NEW") is True

    snapshot = queue.snapshot()
    assert "ws-a" in snapshot.dirty_scopes
    assert queue._dirty["ws-a"].attempts == 0
    assert queue._dirty["ws-a"].payload == "CFG-NEW"


def test_a_delayed_change_waits_and_leaves_a_buffered_change_alone():
    clock, applied = _Clock(), []
    queue = CoalescingChangeQueue(
        name='delayed', quiet_seconds=1, max_wait_seconds=5, limit=4,
        apply=lambda key, _scope, payload: applied.append((key, payload)) or QueueOutcome.APPLIED,
        recover=lambda *_a: QueueOutcome.APPLIED, clock=clock, autostart=False,
    )
    queue.enqueue('folder', scope='source', payload='recheck', delay_seconds=180)
    queue.enqueue('folder', scope='source', payload='later recheck', delay_seconds=180)
    queue.enqueue('file.md', scope='source', payload='edit')
    queue.enqueue('file.md', scope='source', payload='recheck', delay_seconds=180)

    clock.now = 5
    assert queue.drain_ready() == 1
    assert applied == [('file.md', 'edit')]
    clock.now = 179
    assert queue.drain_ready() == 0
    clock.now = 180
    assert queue.drain_ready() == 1
    assert applied == [('file.md', 'edit'), ('folder', 'recheck')]


def test_a_change_replaces_a_delayed_request_and_a_stop_drops_one_not_due():
    clock, applied = _Clock(), []
    queue = CoalescingChangeQueue(
        name='delayed', quiet_seconds=1, max_wait_seconds=5, limit=4,
        apply=lambda key, _scope, payload: applied.append((key, payload)) or QueueOutcome.APPLIED,
        recover=lambda *_a: QueueOutcome.APPLIED, clock=clock, autostart=False,
    )
    queue.enqueue('folder', scope='source', payload='recheck', delay_seconds=180)
    queue.enqueue('file.md', scope='source', payload='recheck', delay_seconds=180)
    queue.enqueue('file.md', scope='source', payload='edit')

    clock.now = 1
    assert queue.drain_ready() == 1
    assert applied == [('file.md', 'edit')]
    # Stopping before the look is due does not run it early.
    queue.close(drain=True, timeout=5)
    assert applied == [('file.md', 'edit')]
    assert queue.snapshot().pending_paths == 0


def test_a_delayed_request_leaves_a_recovering_or_blocked_scope_alone():
    clock = _Clock()
    queue = CoalescingChangeQueue(
        name='delayed', quiet_seconds=1, max_wait_seconds=5, limit=4,
        apply=lambda *_a: QueueOutcome.APPLIED, recover=lambda *_a: QueueOutcome.APPLIED,
        clock=clock, autostart=False,
    )
    queue.request_scope_recovery('recovering', payload='inventory')
    queue.request_scope_recovery('blocked', payload='inventory')
    queue._blocked['blocked'] = queue._dirty.pop('blocked')
    queue._blocked['blocked'].not_before = 60.0

    clock.now = 1
    queue.enqueue('recovering', scope='recovering', payload='look', delay_seconds=180)
    queue.enqueue('blocked', scope='blocked', payload='look', delay_seconds=180)

    recovering = queue._dirty['recovering']
    assert (recovering.payload, recovering.last_seen) == ('inventory', 0.0)
    assert not queue._blocked['blocked'].held_change
    assert queue.snapshot().pending_paths == 0


@pytest.mark.parametrize('change', [False, True])
def test_delayed_requests_an_overflow_collapses_wait_unless_a_change_joins(change):
    clock, recovered = _Clock(), []
    queue = CoalescingChangeQueue(
        name='delayed', quiet_seconds=1, max_wait_seconds=5, limit=1,
        apply=lambda *_a: QueueOutcome.APPLIED,
        recover=lambda scope, _payload: recovered.append(scope) or QueueOutcome.APPLIED,
        clock=clock, autostart=False,
    )
    queue.enqueue('first', scope='first', payload='look', delay_seconds=180)
    queue.enqueue('second', scope='second', payload='look', delay_seconds=180)
    assert queue.snapshot().dirty_scopes == ('first',)
    if change:
        queue.enqueue('first/file.md', scope='first', payload='edit')

    clock.now = 5
    assert queue.drain_ready() == int(change)
    # Stopping before the looks are due recovers nothing more.
    queue.close(drain=True, timeout=5)
    assert recovered == (['first'] if change else [])


def test_a_scope_retry_does_not_wait_for_a_look_its_own_recovery_asked_for():
    clock, recovered = _Clock(), []

    def recover(scope, payload):
        recovered.append(payload)
        if len(recovered) > 1:
            return QueueOutcome.APPLIED
        # The recovery's own reread asks for a later look, then fails.
        queue.enqueue(scope, scope=scope, payload='look', delay_seconds=180)
        return QueueOutcome.RETRY

    queue = CoalescingChangeQueue(
        name='delayed', quiet_seconds=1, max_wait_seconds=5, limit=4,
        apply=lambda *_a: QueueOutcome.APPLIED, recover=recover, clock=clock, autostart=False,
    )
    queue.request_scope_recovery('source', payload='inventory')
    clock.now = 5
    assert queue.drain_ready() == 1
    # The retry, itself a look, keeps its own backoff and takes the look's place.
    clock.now = 10
    assert queue.drain_ready() == 1
    assert len(recovered) == 2
    snapshot = queue.snapshot()
    assert (snapshot.pending_paths, snapshot.dirty_scopes) == (0, ())


def test_looks_a_failing_recovery_asks_for_never_bring_its_blocked_scope_back():
    clock, recovered = _Clock(), []

    def recover(scope, payload):
        recovered.append(payload)
        queue.enqueue(scope, scope=scope, payload='look', delay_seconds=180)
        return QueueOutcome.RETRY

    queue = CoalescingChangeQueue(
        name='delayed', quiet_seconds=1, max_wait_seconds=5, limit=4,
        apply=lambda *_a: QueueOutcome.APPLIED, recover=recover, clock=clock, autostart=False,
    )
    queue.request_scope_recovery('source', payload='inventory')
    for now in (5, 20, 40):
        clock.now = now
        assert queue.drain_ready() == 1
    assert len(recovered) == 3
    assert queue.snapshot().blocked_scopes == ('source',)
    # Only a real change brings a blocked scope back after its cooldown.
    clock.now = 1000
    assert queue.drain_ready() == 0
    assert len(recovered) == 3


def test_a_failed_recovery_of_delayed_looks_alone_keeps_its_retry():
    clock, recovered = _Clock(), []

    def recover(scope, _payload):
        recovered.append(scope)
        return QueueOutcome.RETRY if len(recovered) == 1 else QueueOutcome.APPLIED

    queue = CoalescingChangeQueue(
        name='delayed', quiet_seconds=1, max_wait_seconds=5, limit=1,
        apply=lambda *_a: QueueOutcome.APPLIED, recover=recover, clock=clock, autostart=False,
    )
    queue.enqueue('first', scope='first', payload='look', delay_seconds=180)
    queue.enqueue('second', scope='second', payload='look', delay_seconds=180)
    assert queue.snapshot().dirty_scopes == ('first',)

    clock.now = 180
    assert queue.drain_ready() == 2
    assert queue.snapshot().dirty_scopes == ('first',)
    clock.now = 200
    assert queue.drain_ready() == 1
    assert recovered == ['first', 'first']
