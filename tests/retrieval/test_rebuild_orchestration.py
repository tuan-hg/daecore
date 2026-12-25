"""Shared rebuild sequencing and cooperative manual-priority wait."""
from __future__ import annotations


def test_build_priority_wait_retries_until_lease_released(monkeypatch):
    from daecore.retrieval import rebuild
    from daecore.storage.index.generations.lease import GenerationLeaseHeldError

    sleeps = []
    monkeypatch.setattr('time.sleep', sleeps.append)
    attempts = {'n': 0}

    def _build():
        attempts['n'] += 1
        if attempts['n'] < 3:
            raise GenerationLeaseHeldError('generation lifecycle already active')
        return {'chunk_count': 1}

    announced = []
    assert rebuild.wait_for_manual_build(_build, on_wait=announced.append) == {'chunk_count': 1}
    assert len(announced) == 1
    assert attempts['n'] == 3
    assert len(sleeps) == 2



def test_build_priority_wait_zero_budget_fails_fast(monkeypatch):
    import pytest as _pytest

    from daecore.retrieval import rebuild
    from daecore.storage.index.generations.lease import GenerationLeaseHeldError

    monkeypatch.setenv('DAECORE_REFRESH_PRIORITY_WAIT_SEC', '0')

    def _always_held():
        raise GenerationLeaseHeldError('generation lifecycle already active')

    with _pytest.raises(GenerationLeaseHeldError):
        rebuild.wait_for_manual_build(_always_held)


def test_build_priority_wait_does_not_sleep_past_the_deadline(monkeypatch):
    import pytest

    from daecore.retrieval import rebuild
    from daecore.storage.index.generations.lease import GenerationLeaseHeldError

    monkeypatch.setenv('DAECORE_REFRESH_PRIORITY_WAIT_SEC', '1')
    clock = [0.0]
    sleeps = []
    monkeypatch.setattr('time.monotonic', lambda: clock[0])

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr('time.sleep', sleep)

    def held():
        raise GenerationLeaseHeldError('another build is still running')

    with pytest.raises(GenerationLeaseHeldError):
        rebuild.wait_for_manual_build(held)
    assert sleeps == [1.0]


def test_one_workspace_request_refuses_whole_index_options_and_a_second_approval():
    import pytest

    from daecore.retrieval import rebuild

    for option in ({'cold': True}, {'restore': 'checkpoint-1'}, {'persist_workspace_availability': False}):
        with pytest.raises(ValueError, match='a cold build or restore requires a whole-index request'):
            rebuild.rebuild_index(None, None, workspace_id='ws-a', **option)
    with pytest.raises(ValueError, match='two approvals were supplied for one workspace'):
        rebuild.build_workspace_index(None, None, 'ws-a', workspace_config_override=object(),
                                      workspace_config_overrides={'ws-a': object()})


def test_one_workspace_shares_its_wait_across_separate_index_turns(monkeypatch):
    import pytest

    from daecore.retrieval import rebuild
    from daecore.storage.index.generations.lease import GenerationLeaseHeldError

    monkeypatch.setenv('DAECORE_REFRESH_PRIORITY_WAIT_SEC', '3')
    clock = [0.0]
    sleeps = []
    monkeypatch.setattr('time.monotonic', lambda: clock[0])

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    def held():
        raise GenerationLeaseHeldError('another writer')

    monkeypatch.setattr('time.sleep', sleep)
    releases = []
    wait = rebuild.ManualBuildWait(on_wait=releases.append)
    assert wait.run(lambda: 'ready' if sleeps else held()) == 'ready'
    clock[0] += 20  # Time processing a file is not time waiting for the lease.
    with pytest.raises(GenerationLeaseHeldError):
        wait.run(held)
    assert sleeps == [2.0, 1.0]
    assert releases == [3.0, 3.0]
    assert wait.run(lambda: 'free') == 'free'
