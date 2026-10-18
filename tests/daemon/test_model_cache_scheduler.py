"""Daily artifact and model cleanup remain independent failure domains."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from daecore.config import UpdatesConfig
from daecore.inference.model.cache import CacheCollectionReport
from tests._helpers.scheduler import recorded_task


def _config():
    return SimpleNamespace(updates=UpdatesConfig(check=False))


def test_artifact_janitor_failure_does_not_suppress_model_collection(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
    monkeypatch.setattr(
        'daecore.storage.janitor.collect_disposable',
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError('janitor failed')),
    )
    called = []
    monkeypatch.setattr(
        'daecore.inference.model.cache.collect_model_cache',
        lambda *, runtime_targets: called.append(runtime_targets) or CacheCollectionReport(),
    )
    stop = threading.Event()
    stop.set()  # This test exercises the synchronous cleanup/release pass.

    import daecore.daemon.services as daemon_services
    from daecore.daemon.runtime import lease_runtime_targets

    scheduler = daemon_services.start_scheduler(
        config=_config(), stop_event=stop, wake_sec=9999,
    )
    stop.set()

    assert scheduler is not None
    # Runtime custody tells collection which runtimes' leases to honour.
    assert called == [lease_runtime_targets]
    assert recorded_task(tmp_path / 'scheduler_state.json', 'artifact_prune') is not None


def test_model_collection_failure_does_not_suppress_artifact_janitor(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
    called = []
    monkeypatch.setattr(
        'daecore.storage.janitor.collect_disposable',
        lambda *_a, **_k: called.append(True)
        or {'deleted': 0, 'skipped': 0, 'bytes_reclaimed': 0},
    )
    monkeypatch.setattr(
        'daecore.inference.model.cache.collect_model_cache',
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError('model cleanup failed')),
    )
    stop = threading.Event()
    stop.set()  # This test exercises the synchronous cleanup/release pass.

    import daecore.daemon.services as daemon_services

    scheduler = daemon_services.start_scheduler(
        config=_config(), stop_event=stop, wake_sec=9999,
    )
    stop.set()

    assert scheduler is not None
    assert called == [True]
    assert recorded_task(tmp_path / 'scheduler_state.json', 'artifact_prune') is not None


@pytest.mark.parametrize('owner', ['artifact', 'model'])
def test_returned_cleanup_errors_receive_the_same_short_retry(monkeypatch, tmp_path, owner):
    import daecore.daemon.services as daemon_services

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
    monkeypatch.setattr(
        'daecore.storage.janitor.collect_disposable',
        lambda *_a, **_k: {'deleted': 0, 'skipped': 0, 'bytes_reclaimed': 0,
                          'errors': ('disk full',) if owner == 'artifact' else ()},
    )
    monkeypatch.setattr(
        'daecore.inference.model.cache.collect_model_cache',
        lambda **_kwargs: CacheCollectionReport(errors=('disk full',) if owner == 'model' else ()),
    )
    stop = threading.Event()
    stop.set()  # This test exercises the synchronous cleanup/release pass.
    daemon_services.start_scheduler(config=_config(), stop_event=stop, wake_sec=9999)
    stop.set()
    until_retry = recorded_task(tmp_path / 'scheduler_state.json', 'artifact_prune') + 86400 - time.time()
    assert 290 < until_retry <= 300
