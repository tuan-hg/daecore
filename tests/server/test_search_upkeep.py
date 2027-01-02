"""After a write, the service loads the new parts of the search cache itself, once and not too often."""
from __future__ import annotations

import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from daecore.retrieval import search_cache
from daecore.retrieval.channel_fusion import RerankChannel
from daecore.retrieval.selection import ChunkSelection
from daecore.server import search_upkeep
from daecore.server.lifecycle import get_context
from daecore.server.memory_projection import MemoryProjection
from daecore.server.reads.recall import search_channels
from daecore.server.watch.corpus_mutation import CorpusMutation
from daecore.server.work import ServingClosed
from tests.server.test_tool_scenarios import world as world

MEMORY = [RerankChannel('memory', ChunkSelection.memory())]


def _workspace(name):
    return [RerankChannel('corpus', ChunkSelection.workspaces([name])), *MEMORY]


class _Service:
    """A serving context on a clock of its own: background work runs when ``run`` is called, and sleeping is instant."""

    def __init__(self):
        self.now, self.waiting, self.loads, self.filters = 1000., [], [], []
        self.accepting, self.closed, self.during_load = True, False, lambda should_stop: None

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def run_background(self, name, operation):
        self.waiting.append(operation)

    def run(self):
        while self.waiting:
            self.waiting.pop(0)()

    def check_wait(self):
        if self.closed:
            raise ServingClosed('stopping')

    def request(self):
        return nullcontext()

    def is_accepting_requests(self):
        return self.accepting

    def searcher(self, *, allow_build):
        assert not allow_build
        return self

    def memory_store(self):
        return SimpleNamespace(database='memories')

    def preload_search_state(self, *, should_stop, pace_seconds):
        self.loads.append(round(self.now - 1000, 1))
        self.during_load(should_stop)

    def fused_channel_search(self, question, embedding, *, channels, memory_database):
        assert (question, embedding) == ('', None)
        self.filters.append((channels, memory_database))


@pytest.fixture
def service(monkeypatch):
    from daecore.daemon import drain

    service = _Service()
    monkeypatch.setattr(search_upkeep, 'time', service)
    monkeypatch.setattr(drain, 'get_controller', lambda: service)
    return service


@pytest.fixture
def upkeep(service):
    upkeep = search_upkeep.SearchUpkeep()
    upkeep.searched(service, MEMORY, with_memory=True)
    return upkeep


def test_a_burst_of_writes_gets_one_load_once_it_ends(service, upkeep):
    for _ in range(20):
        upkeep.index_written()
        service.sleep(.2)
    assert len(service.waiting) == 1
    service.run()
    assert service.loads == [4.3] and service.filters == [(tuple(MEMORY), 'memories')]
    upkeep.index_written()
    service.run()
    assert len(service.loads) == 2


def test_a_write_during_a_load_ends_it_and_owes_the_next(service, upkeep):
    stopped = []

    def during_load(should_stop):
        if not stopped:
            upkeep.index_written()
        stopped.append(should_stop())

    service.during_load = during_load
    upkeep.index_written()
    service.run()
    assert stopped == [True, False]
    assert len(service.filters) == 1, 'the ended load read no list'


def test_a_long_load_rests_before_the_next_one(service, upkeep):
    service.during_load = lambda _should_stop: service.sleep(2)
    upkeep.index_written()
    service.run()
    upkeep.index_written()
    service.run()
    first, second = service.loads
    assert second - (first + 2) == pytest.approx(18, abs=.2)


def test_only_what_recent_searches_looked_through_is_loaded(service):
    upkeep = search_upkeep.SearchUpkeep()
    upkeep.index_written()
    assert not service.waiting, 'nobody has searched yet'
    upkeep.searched(service, _workspace('long-ago'), with_memory=False)
    service.sleep(search_upkeep.UNUSED_AFTER_SECONDS + 1)
    upkeep.index_written()
    assert not service.waiting
    for name in ('one', 'two', 'three', 'four', 'five', 'three'):
        upkeep.searched(service, _workspace(name), with_memory=False)
    upkeep.index_written()
    service.run()
    assert service.filters == [(tuple(_workspace(name)), None) for name in ('three', 'five', 'four', 'two')]


@pytest.mark.parametrize('ends', ['stopping', 'updating'])
def test_a_stop_or_an_update_does_not_wait_for_a_load(service, upkeep, ends):
    upkeep.index_written()
    service.closed, service.accepting = ends == 'stopping', ends != 'updating'
    started = service.now
    service.run()
    assert not service.loads and service.now == started
    service.closed, service.accepting = False, True
    upkeep.index_written()
    service.run()
    assert len(service.loads) == 1


def test_a_failed_load_or_start_leaves_the_next_write_its_own(service, upkeep, monkeypatch, capsys):
    def fails(_should_stop):
        raise RuntimeError('no reader')

    service.during_load = fails
    upkeep.index_written()
    service.run()
    assert 'could not be refreshed (no reader)' in capsys.readouterr().err
    with monkeypatch.context() as patch:
        patch.setattr(service, 'run_background', fails, raising=False)
        upkeep.index_written()
    service.during_load = lambda _should_stop: None
    service.sleep(60)
    upkeep.index_written()
    service.run()
    assert len(service.loads) == 2 and len(service.filters) == 1


def test_the_operators_preload_setting_turns_it_off(service, upkeep, monkeypatch):
    monkeypatch.setenv('DAECORE_SEARCH_PRELOAD', '0')
    upkeep.index_written()
    assert not service.waiting


def test_a_file_the_watcher_indexed_owes_a_load(monkeypatch, tmp_path):
    owed = []
    monkeypatch.setattr(search_upkeep, 'index_written', lambda: owed.append(True))
    config = SimpleNamespace(repo_root=tmp_path, workspace_id='ws-test')
    serving = SimpleNamespace(file_turns=SimpleNamespace(observe=lambda *_args, **_kwargs: 'indexed'))
    mutation = CorpusMutation(SimpleNamespace(), serving, stopping=threading.Event())
    assert mutation.apply_delta_event(tmp_path / 'note.md', config) is True
    assert owed == [True]


def test_a_search_after_a_save_or_a_removal_finds_everything_loaded(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(search_upkeep, 'QUIET_SECONDS', .01)
    embedder = SimpleNamespace(embed=lambda texts, **_kwargs: [[1., 0., 0.] for _ in texts])
    projection = MemoryProjection(
        config=get_context().config, model=lambda: embedder, store=lambda: world.store,
        handoff=SimpleNamespace(take=lambda *_args, **_kwargs: None, discard_record=lambda *_args: None))

    def loaded():
        for thread in threading.enumerate():
            if thread.name.startswith('daecore-search-upkeep'):
                thread.join(20)
        return search_cache.DENSE_CACHE.misses

    def recall(question):
        _corpus, memories, _facts = search_channels(question, [(question, [1., 0., 0.])], workspace_selector=['test'])
        return {memory.record.content for memory in memories}

    projection.project(world.store.remember('The cache moved to the second disk.').record)
    recall('Where is the cache?')
    freeze = world.store.remember('The deploy freeze starts on Friday.').record
    projection.project(freeze)
    before = loaded()
    assert freeze.content in recall('When does the deploy freeze start?')
    assert search_cache.DENSE_CACHE.misses == before, 'the search had to load something itself'

    projection.remove(freeze.id)
    before = loaded()
    assert freeze.content not in recall('When does the freeze start again?')
    assert search_cache.DENSE_CACHE.misses == before
