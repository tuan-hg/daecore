"""One scheduled composition preserves independent cleanup failures and retry."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from daecore.config import UpdatesConfig
from daecore.operation_files.results import WorkResult
from tests._helpers.scheduler import recorded_task


def _run(monkeypatch, tmp_path):
    from daecore.daemon_process.services import start_scheduler

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
    stop = threading.Event()
    stop.set()  # Only the synchronous due-task pass runs.
    assert start_scheduler(config=SimpleNamespace(updates=UpdatesConfig(check=False)),
                           stop_event=stop, wake_sec=9999) is not None


@pytest.mark.parametrize('owner', ['runtime', 'model'])
@pytest.mark.parametrize('failure', ['raised', 'returned'])
def test_shared_pass_runs_each_owner_once_and_retries_failure(monkeypatch, tmp_path, owner, failure):
    from daecore.daemon.runtime import lease_runtime_targets

    called = []

    def collect(name):
        called.append(name)
        if name == owner:
            if failure == 'raised':
                raise OSError('injected owner failure')
            return (WorkResult(tmp_path / name, 'failed', 'injected owner failure'),)
        return ()

    def models(*, runtime_targets):
        assert runtime_targets is lease_runtime_targets
        return collect('model')

    monkeypatch.setattr('daecore.daemon.runtime_retirement.collect_runtime_artifacts', lambda _home: collect('runtime'))
    monkeypatch.setattr('daecore.inference.model.cache.collect_model_artifacts', models)
    _run(monkeypatch, tmp_path)
    # Both passes are due at first start: the five-minute pass retires
    # runtimes, and the daily pass runs every owner once, runtimes included.
    assert called == ['runtime', 'runtime', 'model']
    until_retry = recorded_task(tmp_path / 'scheduler_state.json', 'artifact_prune') + 86400 - time.time()
    assert 290 < until_retry <= 300


def test_unavailable_audit_prevents_unrecorded_model_deletion(monkeypatch, tmp_path):
    (tmp_path / 'prune_audit.jsonl').mkdir()
    called = []
    monkeypatch.setattr('daecore.inference.model.cache.collect_model_artifacts',
                        lambda **_kwargs: called.append(True) or ())
    _run(monkeypatch, tmp_path)
    assert not called
    until_retry = recorded_task(tmp_path / 'scheduler_state.json', 'artifact_prune') + 86400 - time.time()
    assert 290 < until_retry <= 300
