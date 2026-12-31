"""A read, or a step after a save, that would never end stops in time for its call to answer.

Each test puts an endless statement on the connection the call reads. Without a stop the call would never
return, and the service would end itself to get rid of it.
"""
from __future__ import annotations

import time

import pytest

from daecore.request_deadline import REPLY_RESERVE
from daecore.server.lifecycle import get_context
from daecore.server.tool_calls.runtime import request_deadline
from tests._helpers.replies import rendered
from tests.server._link_fixture import GUIDE, _guide_passage, _remember
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _endless(conn):
    conn.execute('WITH RECURSIVE n(v) AS (SELECT 1 UNION ALL SELECT v+1 FROM n) SELECT SUM(v) FROM n').fetchone()


def _briefly():
    """A call whose reads may run for a second."""
    return request_deadline(time.perf_counter(), REPLY_RESERVE + 1)


def test_a_passage_is_shown_when_what_surrounds_it_takes_too_long(served, monkeypatch):
    monkeypatch.setattr('daecore.storage.index.payloads.hydrate_text_rows', _slow_after_the_passage())
    with _briefly():
        reply = rendered(served.tools['inspect'](id=_guide_passage(served), include=['context']))
    assert reply['outcome'] == 'served' and 'Run the installer twice.' in reply['content']
    assert 'source_context_unavailable' in [notice['code'] for notice in reply['notices']]


def _slow_after_the_passage():
    from daecore.storage.index.payloads import hydrate_text_rows

    reads = []

    def read(conn, rows):
        reads.append(len(rows))
        if len(reads) > 1:
            _endless(conn)
        return hydrate_text_rows(conn, rows)

    return read


@pytest.mark.parametrize('named', ['passage', 'file'])
def test_an_inspection_that_runs_out_of_time_says_so(served, monkeypatch, named):
    reference = _guide_passage(served) if named == 'passage' else GUIDE
    module, name = (('daecore.memory.evidence_inspection', 'chunk_row') if named == 'passage'
                    else ('daecore.storage.index.document_reads', 'read_document_whole'))
    monkeypatch.setattr(f'{module}.{name}', lambda conn, _reference: _endless(conn))
    with _briefly():
        reply = rendered(served.tools['inspect'](id=reference))
    assert reply['error']['code'] == 'inspection_unavailable', reply


def test_recent_context_that_runs_out_of_time_says_so(served, monkeypatch):
    from daecore.storage.index import file_ledger

    monkeypatch.setattr(file_ledger, 'initial_indexing', lambda conn, _workspaces: _endless(conn))
    with _briefly():
        reply = rendered(served.tools['recent_context'](workspaces='all'))
    assert reply['error']['code'] == 'read_incomplete', reply


def test_health_goes_on_without_counts_that_take_too_long(served, monkeypatch):
    from daecore.server.health_report import service
    from daecore.storage.index import file_ledger

    _remember(served, 'One saved memory.')
    monkeypatch.setattr(service, '_CONTENT_SECONDS', .3)
    monkeypatch.setattr(file_ledger, 'file_state_counts', lambda conn, _labels: _endless(conn))
    reply = rendered(served.tools['health'](include=['citations']))
    assert reply['readiness']['memory'] == 'ready' and reply['content']['current_memories'] == 1
    assert 'workspace_files' not in reply['content'] and 'citations' in reply


def test_a_save_is_confirmed_when_a_step_after_it_takes_too_long(served, monkeypatch):
    from daecore.storage.index.link_view import IndexLinkView

    monkeypatch.setattr(IndexLinkView, 'resolve', lambda view, *_args, **_kwargs: _endless(
        get_context().searcher(allow_build=False).conn))
    with _briefly():
        reply = rendered(served.tools['remember'](content='The steps are in [the guide](docs/guide.md).', model=None))
    assert reply['outcome'] == 'created', reply
    assert [record.content for record in served.store.list_records()] == ['The steps are in [the guide](docs/guide.md).']
