"""Maintenance scheduler wiring for release awareness and artifact hygiene."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import daecore.daemon_process.services as daemon_services
from daecore.config import UpdatesConfig
from tests._helpers.scheduler import recorded_task


def _stop_scheduler(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    stop = threading.Event()
    stop.set()  # This test exercises the synchronous cleanup/release pass.
    scheduler = daemon_services.start_scheduler(
        config=SimpleNamespace(updates=UpdatesConfig(check=False)),
        stop_event=stop,
        wake_sec=9999.0,
    )
    stop.set()
    return scheduler


def test_default_cleanup_registers_and_records_state(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)

    scheduler = _stop_scheduler(monkeypatch, tmp_path)

    assert scheduler is not None
    assert recorded_task(tmp_path / 'scheduler_state.json', 'artifact_prune') is not None
    assert (tmp_path / 'scheduler_state.json').is_file()


def test_emergency_stop_disables_automatic_artifact_cleanup(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')

    scheduler = _stop_scheduler(monkeypatch, tmp_path)

    assert set(scheduler._registered) == {'resource_observation', 'name_observation'}
    assert recorded_task(tmp_path / 'scheduler_state.json', 'artifact_prune') is None


def test_release_refresh_starts_without_artifact_cleanup(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
    calls = []
    stop = threading.Event()
    stop.set()  # This test exercises the synchronous cleanup/release pass.
    monkeypatch.setattr(
        'daecore.daemon.release_notices.start_release_notice_refresh',
        lambda: calls.append(True),
    )

    scheduler = daemon_services.start_scheduler(
        config=SimpleNamespace(updates=UpdatesConfig(check=True)),
        stop_event=stop,
        wake_sec=9999.0,
    )
    stop.set()

    assert scheduler is not None
    assert calls == [True]
    assert recorded_task(tmp_path / 'scheduler_state.json', 'release_notice_refresh') is not None
