"""Real tool workers keep partial link pages when native SQL reaches the stop."""
from __future__ import annotations

import os
import time

import pytest

from daecore.server.lifecycle import get_context
from daecore.server.reads.link_graph import IndexGraph
from daecore.server.tool_runtime import request_deadline
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.server._link_fixture import _remember
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_a_native_sql_stop_keeps_the_accepted_root_and_resumable_page(served, monkeypatch):
    target = _remember(served, 'The target evidence.')
    source = _remember(served, 'The source cites its evidence.', target)
    tool = served.tools['explore_link']
    arguments = {'root': source, 'direction': 'outgoing', 'depth': 1, 'workspaces': 'all'}
    warm = rendered(tool(**arguments))
    assert {item['id'] for item in warm['items']} == {shown(source), shown(target)}
    searcher = get_context().searcher(allow_build=False)
    expand, interrupted, exits = IndexGraph.expand, [], []

    def slow_sql(graph, *args, **kwargs):
        if not interrupted:
            interrupted.append(True)
            searcher.conn.execute('WITH RECURSIVE n(v) AS (SELECT 1 UNION ALL SELECT v+1 FROM n) '
                                  'SELECT SUM(v) FROM n').fetchone()
        return expand(graph, *args, **kwargs)

    monkeypatch.setattr(IndexGraph, 'expand', slow_sql)
    monkeypatch.setattr(os, '_exit', exits.append)
    started = time.perf_counter()
    with request_deadline(started, 5.0):
        stopped = tool(**arguments)
    assert time.perf_counter() - started < 4.0
    first = rendered(stopped)
    assert not stopped.is_error, first
    assert first['status'] == 'partial' and first.get('cursor')
    assert [item['id'] for item in first['items']] == [shown(source)]
    # The same serving worker/pool can finish the retained frontier; no late
    # timeout watchdog is needed to terminate unfinished native work.
    second = rendered(tool(**arguments, cursor=first['cursor']))
    assert second['status'] == 'complete'
    assert [item['id'] for item in second['items']] == [shown(target)]
    assert interrupted == [True] and exits == []
