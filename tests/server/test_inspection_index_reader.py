"""Inspection borrows an open searcher's index reader instead of opening the index again."""
from __future__ import annotations

import pytest

from daecore.memory.records.citations import CitationInput
from daecore.retrieval.searcher import RetrievalStateChanged
from daecore.server.lifecycle import get_context
from daecore.storage.index import connections
from tests._helpers.replies import rendered
from tests.server.test_recall_support import GUIDE, GUIDE_ID, _remember, _write
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _count_opens(monkeypatch) -> list:
    """Every read-only open of an index file from now on, the searcher's own pooled readers included."""
    opened = []
    real = connections.open_db_readonly

    def counting(*args, **kwargs):
        opened.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(connections, 'open_db_readonly', counting)
    return opened


def _gone_citation(tools, store, base):
    """A memory whose citation reads `gone` only through the index, inspected once with no searcher open."""
    identity = _remember(store, base, 'The installer runs twice.',
                         CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    _write(base, GUIDE.replace('Run the installer twice.', 'Run the installer once.'))
    assert get_context()._searcher is None
    alone = rendered(tools['inspect'](id=identity))
    assert alone['citations'][0]['status'] == 'gone', alone
    return identity, alone


def _same(first, second):
    return {**first, 'duration_ms': 0} == {**second, 'duration_ms': 0}


def test_an_open_searcher_lends_its_reader_and_the_reply_is_unchanged(served, monkeypatch):
    tools, base, store = served
    identity, alone = _gone_citation(tools, store, base)
    assert get_context().searcher(allow_build=False) is not None
    first = rendered(tools['inspect'](id=identity))  # The pool may open its first reader here.

    opened = _count_opens(monkeypatch)
    again = rendered(tools['inspect'](id=identity))

    assert opened == []
    assert _same(first, alone) and _same(again, alone)


def test_a_searcher_left_on_an_older_generation_is_neither_used_nor_closed(served, monkeypatch):
    tools, base, store = served
    identity, alone = _gone_citation(tools, store, base)
    context = get_context()
    searcher = context.searcher(allow_build=False)
    rendered(tools['inspect'](id=identity))  # The pool holds an idle reader it could lend.
    monkeypatch.setattr(context, '_searcher_generation_token', (-2, 0.0, -2))

    opened = _count_opens(monkeypatch)
    reply = rendered(tools['inspect'](id=identity))

    assert len(opened) == 1 and _same(reply, alone)
    # Only a request that serves searches swaps the searcher; inspection leaves it as it found it.
    assert context._searcher is searcher and not searcher._closed


def test_a_searcher_that_closes_before_lending_a_reader_falls_back_to_its_own_read(served, monkeypatch):
    tools, base, store = served
    identity, alone = _gone_citation(tools, store, base)
    searcher = get_context().searcher(allow_build=False)

    def closing():
        raise RetrievalStateChanged('the searcher closed or is reloading')

    monkeypatch.setattr(searcher, 'exact_snapshot', closing)
    opened = _count_opens(monkeypatch)
    reply = rendered(tools['inspect'](id=identity))

    assert len(opened) == 1 and _same(reply, alone)


def test_a_read_never_waits_for_a_reader_searches_hold(served, monkeypatch):
    import threading

    from daecore.storage.database import READ_POOL_CAPACITY

    tools, base, store = served
    identity, alone = _gone_citation(tools, store, base)
    searcher = get_context().searcher(allow_build=False)
    holding, release = threading.Barrier(READ_POOL_CAPACITY + 1), threading.Event()

    def search():
        with searcher.read_snapshot(include_memory=False, include_vectors=False):
            holding.wait(timeout=30)
            release.wait(timeout=30)

    searches = [threading.Thread(target=search) for _ in range(READ_POOL_CAPACITY)]
    for thread in searches:
        thread.start()
    try:
        holding.wait(timeout=30)  # Every reader is now lent to a search.
        opened = _count_opens(monkeypatch)
        reply = rendered(tools['inspect'](id=identity))
    finally:
        release.set()
        for thread in searches:
            thread.join(timeout=30)

    assert len(opened) == 1 and _same(reply, alone)


def test_a_read_inside_a_query_snapshot_shares_it_and_leaves_it_bound(served):
    _tools, _base, _store = served
    context = get_context()
    searcher = context.searcher(allow_build=False)

    with searcher.read_snapshot(include_memory=False, include_vectors=False):
        bound = searcher.conn
        with context.inspection_index() as connection:
            assert connection is bound
        assert searcher.conn is bound
