"""Daily artifact and model cleanup remain independent failure domains."""
from __future__ import annotations

import threading
from types import SimpleNamespace

from daecore.inference.model.cache import CacheCollectionReport


def _config():
    return SimpleNamespace(
        maintenance=SimpleNamespace(synthesis_enabled=False, interval_sec=86400)
    )


def test_artifact_janitor_failure_does_not_suppress_model_collection(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
    monkeypatch.setattr(
        'daecore.storage.janitor.plan_prune',
        lambda _home: (_ for _ in ()).throw(RuntimeError('janitor failed')),
    )
    called = []
    monkeypatch.setattr(
        'daecore.inference.model.cache.collect_model_cache',
        lambda: called.append(True) or CacheCollectionReport(),
    )
    stop = threading.Event()

    from daecore.cli import daemon_commands

    scheduler = daemon_commands._start_scheduler(
        config=_config(), stop_event=stop, wake_sec=9999,
    )
    stop.set()

    assert scheduler is not None
    assert called == [True]
    assert scheduler.last_run('artifact_prune') is not None


def test_model_collection_failure_does_not_suppress_artifact_janitor(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
    called = []
    monkeypatch.setattr('daecore.storage.janitor.plan_prune', lambda _home: [])
    monkeypatch.setattr(
        'daecore.storage.janitor.execute_prune',
        lambda _actions: called.append(True)
        or {'deleted': 0, 'skipped': 0, 'bytes_reclaimed': 0},
    )
    monkeypatch.setattr(
        'daecore.inference.model.cache.collect_model_cache',
        lambda: (_ for _ in ()).throw(RuntimeError('model cleanup failed')),
    )
    stop = threading.Event()

    from daecore.cli import daemon_commands

    scheduler = daemon_commands._start_scheduler(
        config=_config(), stop_event=stop, wake_sec=9999,
    )
    stop.set()

    assert scheduler is not None
    assert called == [True]
    assert scheduler.last_run('artifact_prune') is not None
