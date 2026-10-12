"""Maintenance scheduler wiring for release awareness and artifact hygiene."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import daecore.daemon.services as daemon_services


def _config(*, artifact_prune_enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        maintenance=SimpleNamespace(
            artifact_prune_enabled=artifact_prune_enabled,
        ),
    )


def _stop_scheduler(monkeypatch, tmp_path, *, config=None):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
    stop = threading.Event()
    stop.set()  # This test exercises the synchronous cleanup/release pass.
    scheduler = daemon_services.start_scheduler(
        config=config or _config(),
        stop_event=stop,
        wake_sec=9999.0,
    )
    stop.set()
    return scheduler


def test_default_cleanup_registers_and_records_state(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)

    scheduler = _stop_scheduler(monkeypatch, tmp_path)

    assert scheduler is not None
    assert scheduler.last_run('artifact_prune') is not None
    assert (tmp_path / 'scheduler_state.json').is_file()


def test_missing_maintenance_section_keeps_default_cleanup(monkeypatch, tmp_path) -> None:
    scheduler = _stop_scheduler(monkeypatch, tmp_path, config=SimpleNamespace())

    assert scheduler is not None
    assert scheduler.last_run('artifact_prune') is not None


def test_config_disables_automatic_artifact_cleanup(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')

    scheduler = _stop_scheduler(
        monkeypatch,
        tmp_path,
        config=_config(artifact_prune_enabled=False),
    )

    assert set(scheduler._registered) == {'resource_observation'}
    assert scheduler.last_run('artifact_prune') is None


def test_release_refresh_starts_without_artifact_cleanup(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_UPDATE_CHECK', '1')
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
    calls = []
    stop = threading.Event()
    stop.set()  # This test exercises the synchronous cleanup/release pass.
    monkeypatch.setattr(
        'daecore.daemon.update.start_release_notice_refresh',
        lambda: calls.append(True),
    )

    scheduler = daemon_services.start_scheduler(
        config=_config(artifact_prune_enabled=False),
        stop_event=stop,
        wake_sec=9999.0,
    )
    stop.set()

    assert scheduler is not None
    assert calls == [True]
    assert scheduler.last_run('release_notice_refresh') is not None
