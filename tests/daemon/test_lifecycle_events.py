"""Demand-lifetime telemetry: content-free lifecycle events in daemon_events.jsonl."""
from __future__ import annotations

import time
import types

import pytest

from daecore.daemon.attachments import AttachmentRegistry
from daecore.observability import event_log


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def emitted(monkeypatch):
    """Capture every daemon event the code under test appends."""
    rows: list[tuple[str, str, dict]] = []

    def capture(kind, level, *, action_hint=None, **fields):
        rows.append((kind, level, dict(fields)))
        return True

    monkeypatch.setattr(event_log, 'append_daemon_event', capture)
    return rows


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class TestFinalDetach:
    def test_arming_the_grace_emits_one_final_detach_outside_the_lock(self, emitted):
        clock = _Clock()
        registry = AttachmentRegistry(monotonic=clock, grace_sec=30.0)
        registry.install_shutdown(lambda _reason: True)
        try:
            registry.mark_service_started()

            assert _wait_for(lambda: any(kind == 'lifecycle.final_detach' for kind, _l, _f in emitted))
            events = [fields for kind, _l, fields in emitted if kind == 'lifecycle.final_detach']
            assert len(events) == 1
            assert events[0]['grace_sec'] == 30.0 and isinstance(events[0]['pid'], int)
            # The lock is free while the event is written.
            assert registry._cond.acquire(timeout=1.0)
            registry._cond.release()
        finally:
            registry._stop_for_tests()

    def test_detached_duration_measures_from_the_last_final_detach(self, emitted):
        clock = _Clock()
        registry = AttachmentRegistry(monotonic=clock, grace_sec=30.0)
        registry.install_shutdown(lambda _reason: True)
        try:
            registry.mark_service_started()
            assert _wait_for(lambda: registry.detached_duration_sec() is not None)
            clock.now += 12.5

            assert registry.detached_duration_sec() == pytest.approx(12.5)

            lease = registry.acquire('conversation')
            assert lease is not None
            assert registry.detached_duration_sec() is None
        finally:
            registry._stop_for_tests()

    def test_a_new_attachment_cancels_the_grace_without_a_second_event(self, emitted):
        clock = _Clock()
        registry = AttachmentRegistry(monotonic=clock, grace_sec=30.0)
        registry.install_shutdown(lambda _reason: True)
        try:
            registry.mark_service_started()
            assert _wait_for(lambda: len(emitted) >= 1)
            lease = registry.acquire('conversation')
            registry.release(lease['attachment_id'])
            # Demand reached zero again: that is a new final detach.
            assert _wait_for(lambda: len(emitted) >= 2)
            assert [kind for kind, _l, _f in emitted] == [
                'lifecycle.final_detach', 'lifecycle.final_detach',
            ]
        finally:
            registry._stop_for_tests()


class TestStopped:
    def test_stop_record_carries_reason_detached_duration_and_identity(self, emitted, monkeypatch):
        from daecore.daemon_process import stop as daemon_stop

        monkeypatch.setattr(
            'daecore.daemon.attachments.get_registry',
            lambda: types.SimpleNamespace(detached_duration_sec=lambda: 31.25),
        )
        daemon_stop._record_daemon_stopped('final-detach', started_mono=time.monotonic() - 2.0)

        (kind, level, fields), = emitted
        assert kind == 'lifecycle.stopped' and level == 'info'
        assert fields['reason'] == 'final-detach'
        assert fields['detached_duration_ms'] == 31250.0
        assert fields['uptime_ms'] >= 2000.0
        assert isinstance(fields['version'], str) and fields['version']
        assert isinstance(fields['runtime_fingerprint'], str) and fields['runtime_fingerprint']
        assert isinstance(fields['pid'], int)

    def test_stop_record_survives_a_missing_registry_and_start_time(self, emitted, monkeypatch):
        from daecore.daemon_process import stop as daemon_stop

        def no_registry():
            raise RuntimeError('no registry installed')

        monkeypatch.setattr('daecore.daemon.attachments.get_registry', no_registry)

        daemon_stop._record_daemon_stopped('user disable sentinel')

        (kind, _level, fields), = emitted
        assert kind == 'lifecycle.stopped'
        assert 'detached_duration_ms' not in fields and 'uptime_ms' not in fields


class TestBootStage:
    def test_profile_stages_also_land_as_boot_stage_events(self, emitted, monkeypatch):
        from daecore.server import boot_profile

        monkeypatch.setattr(boot_profile.profile_io, 'profile_write', lambda _line: None)
        monkeypatch.delenv('DAECORE_PROFILE_WARMUP', raising=False)

        boot_profile.stage('searcher_open', 12.345)

        (kind, level, fields), = emitted
        assert kind == 'lifecycle.boot_stage' and level == 'info'
        assert fields['stage'] == 'searcher_open'
        assert fields['duration_ms'] == 12.3
        assert isinstance(fields['pid'], int)

    def test_a_timed_step_lands_as_one_stage_even_when_it_fails(self, emitted, monkeypatch):
        """A start that dies in a step still leaves that step's duration behind."""
        from daecore.server import boot_profile

        monkeypatch.setattr(boot_profile.profile_io, 'profile_write', lambda _line: None)
        monkeypatch.delenv('DAECORE_PROFILE_WARMUP', raising=False)

        with pytest.raises(RuntimeError), boot_profile.timed('key_bootstrap'):
            time.sleep(0.01)
            raise RuntimeError('key provider unavailable')

        (kind, _level, fields), = emitted
        assert kind == 'lifecycle.boot_stage' and fields['stage'] == 'key_bootstrap'
        assert fields['duration_ms'] >= 10.0


def test_lifecycle_events_validate_against_the_daemon_schema():
    from daecore.observability.semconv import validate_event_record

    base = {'timestamp': '2026-09-02T00:00:00+00:00', 'level': 'info'}
    records = [
        {
            **base, 'kind': 'lifecycle.demand_started', 'pid': 1, 'version': '0.2.0',
            'runtime_fingerprint': 'fp', 'keep_running': False, 'published': True,
        },
        {**base, 'kind': 'lifecycle.final_detach', 'pid': 1, 'grace_sec': 30.0},
        {
            **base, 'kind': 'lifecycle.stopped', 'pid': 1, 'reason': 'final-detach',
            'version': '0.2.0', 'runtime_fingerprint': 'fp',
            'detached_duration_ms': 30012.5, 'uptime_ms': 120000.0,
        },
        {**base, 'kind': 'lifecycle.boot_stage', 'pid': 1, 'stage': 'config_load', 'duration_ms': 4.2},
    ]
    for record in records:
        issues = validate_event_record('daemon_events', record, file='daemon_events.jsonl')
        assert [issue.message for issue in issues] == [], record['kind']
