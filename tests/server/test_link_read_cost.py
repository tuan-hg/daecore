"""Link hints bound examined data, not just returned rows or query count."""
from __future__ import annotations

from contextlib import closing, contextmanager

import pytest

from daecore.documents.identity import document_id
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.citations import CitationInput
from daecore.server.lifecycle import get_context
from daecore.server.reads.links import link_snapshot, reader_access, recall_support
from daecore.storage.index import connections
from daecore.storage.index.document_reads import read_document_link_prefixes
from daecore.storage.index.memory_links import read_memory_link_prefixes
from tests._helpers.memory_revisions import reviewed_revisions
from tests.server._link_fixture import WS, _remember, _resolve, _write
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('lane', ['memory', 'document'])
def test_prefix_work_does_not_scan_a_long_link_tail(served, lane):
    costs = []
    access, _ = reader_access('all', cwd=None)
    for count in (32, 512):
        text = '# Links\n\n' + '\n'.join(f'[{number}](docs/guide.md)' for number in range(count))
        if lane == 'memory':
            reference = _remember(served, text)
        else:
            path = f'links-{count}.md'
            with closing(connections.open_db(served.base)) as conn:
                _write(conn, WS, path, text)
                conn.commit()
            reference = document_id(WS, path)
        with link_snapshot(get_context().searcher(allow_build=False), served.store, access) as (conn, _snapshot):
            steps = 0

            def tick():
                nonlocal steps
                steps += 1

            conn.set_progress_handler(tick, 1)
            try:
                read = read_memory_link_prefixes if lane == 'memory' else read_document_link_prefixes
                prefix = read(conn, [reference], limit=16)[reference]
            finally:
                conn.set_progress_handler(None, 0)
        assert len(prefix) == 16
        links = [item[2] for item in prefix] if lane == 'memory' else prefix
        assert [link.ordinal for link in links] == list(range(16))
        costs.append(steps)
    # Index depth may grow; work must not grow with the 480 unused links.
    assert costs[1] <= costs[0] + 200, costs


def test_a_body_hint_does_not_read_the_winners_correction_history(served, monkeypatch):
    from daecore.server.reads import links

    winner = _remember(served, 'The current account.', (WS, 'docs/guide.md'))
    access, _ = reader_access('all', cwd=None)
    costs = []

    @contextmanager
    def measured(*args, **kwargs):
        with link_snapshot(*args, **kwargs) as pair:
            conn = pair[1].database._connection()
            steps = 0

            def tick():
                nonlocal steps
                steps += 1

            conn.set_progress_handler(tick, 1)
            try:
                yield pair
            finally:
                conn.set_progress_handler(None, 0)
                costs.append(steps)

    monkeypatch.setattr(links, 'link_snapshot', measured)
    for count in (0, 32):
        for number in range(count):
            prior = served.store.remember(f'The prior account number {number}.').record.id
            supersede_record(served.store, prior, CorrectionRequest(
                reason='The current account supersedes this one.',
                reason_citations=(CitationInput(document_id(WS, 'docs/guide.md')),),
                corpus_resolver_for=lambda _entries: _resolve,
                expected_revisions=reviewed_revisions(served.store, [prior, winner]),
            ), replacement=Replacement(served.store.get(winner)))
        flags, hints = recall_support([winner], searcher=get_context().searcher(allow_build=False),
                                      get_store=lambda: served.store, access=access)
        assert flags == {} and hints == {winner: {'cites': 'out'}}
    assert costs[1] <= costs[0] + 200, costs
