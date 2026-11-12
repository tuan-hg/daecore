"""Link hints bound examined data, not just returned rows or query count."""
from __future__ import annotations

from contextlib import closing, contextmanager

import pytest

from daecore.documents.identity import document_id
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.server.lifecycle import get_context
from daecore.server.reads.links import link_snapshot, reader_access, recall_support
from daecore.storage.index import connections
from daecore.storage.index.document_reads import read_document_link_prefixes
from daecore.storage.index.memory_links import read_memory_link_prefixes
from tests._helpers.memory_revisions import reviewed_revisions
from tests.server._link_fixture import WS, _call, _remember, _write
from tests.server._link_fixture import graph as graph
from tests.server._link_fixture import linked as linked
from tests.server._link_fixture import noted as noted
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _scan_files(conn, paths):
    """Publish one completed scan of ``paths`` for the fixture workspace."""
    from daecore.storage.index.name_inventory import InventoryFile, InventoryWriter, encode_tokens

    writer = InventoryWriter(conn, WS, started_at=0, boot_id='cost-fixture', policy_hash='policy', root_identity='root')
    for path in paths:
        writer.put(InventoryFile(path, 'observed', 'not_code', None, encode_tokens(())))
    assert writer.finish(finished_at=1, coverage_hash='coverage', error=None, files_read=0).complete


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
                expected_revisions=reviewed_revisions(served.store, [prior, winner]),
            ), replacement=Replacement(served.store.get(winner)))
        flags, hints = recall_support([winner], searcher=get_context().searcher(allow_build=False),
                                      get_store=lambda: served.store, access=access)
        assert flags == {} and hints == {winner: {'cites': 'out'}}
    assert costs[1] <= costs[0] + 200, costs


@pytest.mark.parametrize('classify_unheld', [False, True])
def test_link_resolution_does_not_scan_unrelated_inventory_paths(served, classify_unheld):
    from daecore.documents.links import written_links
    from daecore.documents.resolution import LinkSource
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index.link_view import IndexLinkView

    access, _ = reader_access('all', cwd=None)
    named = 'src/target.py' if classify_unheld else 'src/missing.py'
    link, = written_links(f'[implementation]({named})', markdown_text=True)
    costs = []
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL), closing(connections.open_db(served.base)) as conn:
        for count in (32, 2048):
            _scan_files(conn, ['src/target.py', *(f'src/file-{number}.py' for number in range(count))])
            conn.execute('BEGIN')
            view = IndexLinkView(conn, (WS,), roots=access.roots)
            steps = 0

            def tick():
                nonlocal steps
                steps += 1

            conn.set_progress_handler(tick, 1)
            try:
                resolution = view.resolve(link, LinkSource(), classify_unheld=classify_unheld)
            finally:
                conn.set_progress_handler(None, 0)
                conn.rollback()
            assert not resolution.resolved
            assert resolution.outside is classify_unheld
            costs.append(steps)
    # Target-only readers never need the inventory; a full read of an exact
    # outside path uses its index. Neither cost follows unrelated file count.
    assert costs[1] <= costs[0] + 200, costs


def test_paths_missing_from_a_scan_share_one_pass_over_its_files(served):
    """A path the scan does not hold is compared without case against every
    scanned file. One read naming many such paths makes that pass once."""
    from daecore.documents.links import written_links
    from daecore.documents.resolution import LinkSource
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index.link_view import IndexLinkView

    access, _ = reader_access('all', cwd=None)

    def resolved(conn, text):
        """Resolve every link of ``text`` in one fresh view; its SQLite work and results."""
        steps = 0

        def tick():
            nonlocal steps
            steps += 1

        conn.execute('BEGIN')
        view = IndexLinkView(conn, (WS,), roots=access.roots)
        conn.set_progress_handler(tick, 1)
        try:
            resolutions = [view.resolve(link, LinkSource()) for link in written_links(text, markdown_text=True)]
        finally:
            conn.set_progress_handler(None, 0)
            conn.rollback()
        return steps, resolutions

    further = {}
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL), closing(connections.open_db(served.base)) as conn:
        for count in (32, 2048):
            _scan_files(conn, ['src/Target.py', *(f'src/file-{number}.py' for number in range(count))])
            costs = []
            for missing in (1, 9):
                text = ' '.join(f'[absent](src/absent-{number}.py)' for number in range(missing))
                steps, resolutions = resolved(conn, text)
                assert len(resolutions) == missing
                assert not any(resolution.resolved or resolution.outside for resolution in resolutions)
                costs.append(steps)
            further[count] = costs[1] - costs[0]
            _, (other_case,) = resolved(conn, '[implementation](src/target.py)')
            assert other_case.outside
    # Eight more missing paths cost eight seeks, whatever the scan holds, never eight more passes over it.
    assert 0 < further[2048] <= further[32] + 200, further


def test_batching_written_links_alone_asks_the_memory_store_nothing(served):
    """A reader with no condition and no split reads only the links a memory's text writes, so batching
    its memories reads none of their citations or corrections."""
    from daecore.server.reads.browse_links import LinkFilterRead

    reference = _remember(served, 'Read [the guide](docs/guide.md) first.', (WS, 'docs/guide.md'))
    access, _ = reader_access('all', cwd=None)
    with link_snapshot(get_context().searcher(allow_build=False), served.store, access) as (conn, snapshot):
        record, statements = snapshot.get(reference), []
        written = LinkFilterRead(conn, snapshot.database, consent=access.consent, workspaces=access.workspaces,
                                 scopes=access.scopes, roots=access.roots)
        store = snapshot.database._connection()
        store.set_trace_callback(statements.append)
        try:
            written.prefetch([reference])
        finally:
            store.set_trace_callback(None)
        assert written.held_written_kind(record) == 'points_to'
    assert statements == []


@pytest.mark.parametrize('query', [
    {'group': ['link_kind']}, {'group': ['link_kind', 'link_items']}, {'group': ['link_status']},
    {'group': ['link_target']}, {'group': ['link_owner']}, {'group': ['link_resolution']},
    {'where': {'links': [{'kind': 'cites', 'direction': 'in'}]}, 'group': ['id_prefix']},
    {'where': {'links': [{'kind': 'cites', 'direction': 'out', 'status': ['current', 'gone']}]},
     'group': ['id_prefix']},
    {'where': {'links': [{'kind': 'replaces'}]}, 'group': ['state']},
    {'from': 'links', 'where': {'links': [{}]}, 'group': ['link_kind']},
    {'from': 'links', 'where': {'links': [{}]}, 'group': ['link_owner', 'link_status']},
])
def test_links_read_in_batches_answer_as_links_read_one_record_at_a_time(served, noted, monkeypatch, query):
    from daecore.server.reads.browse_links import LinkFilterRead

    where = {'id_prefix': ['mem_', 'imp_'], 'state': 'all', **query.get('where', {})}
    arguments = {'query': {**query, 'where': where}, 'workspaces': 'all'}

    def counted():
        packet = _call(served.stats, **arguments)
        assert packet['ok'] and packet['complete'] and packet['groups']['buckets'], packet
        return packet['totals'], packet['groups']

    batched = counted()
    # Without a batch, every memory's citations, citers, corrections and written links are read alone.
    monkeypatch.setattr(LinkFilterRead, 'prefetch', lambda self, references: None)
    assert counted() == batched
