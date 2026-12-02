"""A listing ordered by a number, and a count that measures one, read the same numbers the conditions do."""
from __future__ import annotations

import hashlib
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.request_deadline import read_budget
from daecore.server.reads.browse import browse_projection
from daecore.server.reads.exact import (
    PageLimits,
    StatsLimits,
    compile_request,
    continuation_for,
    fetch_stats,
    read_exact_page,
)
from daecore.server.reads.pagination import PageError
from daecore.storage.index import connections
from daecore.storage.index.document_writers import IndexedDocument, write_document
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.records import commit_test_records, make_record, source_id_fixture
from tests._helpers.replies import rendered
from tests.server._link_fixture import TEXTS, WS, _remember
from tests.server._link_fixture import served as served
from tests.server.test_exact_search import add_passage
from tests.server.test_exact_search import exact_population as exact_population

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 9, 12, tzinfo=UTC)
BOTH = {'id_prefix': ['mem_', 'corp_']}


def _request(tool, query):
    return compile_request(tool, query, resolve_workspace=lambda value: value)


def _walk(query, deps, *, per_page=20):
    """Every item of a listing in the order its pages give them, each with the number it shows."""
    request = _request('browse', query)
    seen, cursor = [], None
    while True:
        page = read_exact_page(request, **deps, cursor=cursor, limits=PageLimits(per_page))
        seen.extend(browse_projection(page.prefix())['items'])
        cursor = continuation_for(page.prefix())
        if cursor is None:
            return seen


@pytest.fixture
def sized(exact_population):
    """Memories and passages of known sizes: two memories alike, two passages alike, one passage framed."""
    searcher, database, deps = exact_population
    sizes = {}
    records = [make_record(letter * size, created_at=NOW + timedelta(minutes=index))
               for index, (letter, size) in enumerate((('a', 10), ('b', 200), ('c', 3000), ('d', 200)))]
    commit_test_records(database, records)
    sizes.update({record.id: len(record.content) for record in records})
    for name, size in (('small.md', 50), ('twin.md', 50), ('large.md', 2500)):
        sizes[add_passage(searcher, name, name[0] * size, '2026-11-09')] = size
    # A passage is sized from where the frame its parser prepended ends.
    frame = 'Title\n\n'
    sizes[add_passage(searcher, 'framed.md', frame + 'f' * 70, '2026-11-09', header_length=len(frame))] = 70
    return deps, sizes


@pytest.mark.parametrize('kinds', [('mem_', 'corp_'), ('mem_',)])
@pytest.mark.parametrize('descending', [True, False])
@pytest.mark.parametrize('per_page', [20, 2, 1])
def test_a_listing_ordered_by_size_keeps_its_order_across_pages_and_kinds(sized, kinds, descending, per_page):
    deps, sizes = sized
    # One kind alone holds the last rows of its own list, so no other kind's rows carry the listing on.
    expected = {record: size for record, size in sizes.items() if record.startswith(kinds)}
    order = {'by': 'size'} if descending else {'by': 'size', 'desc': False}
    items = _walk({'where': {'id_prefix': list(kinds)}, 'order': order}, deps, per_page=per_page)
    assert [(item['size'], item['id']) for item in items] == sorted(
        ((size, record) for record, size in expected.items()), reverse=descending)
    # Every item shows the number it is ordered by, and it is the record's own size.
    assert {item['id']: item['size'] for item in items} == expected


def test_part_of_a_page_ordered_by_a_number_continues_from_where_it_stopped(sized):
    """A reply that fits fewer items than the page read names only the positions it delivered."""
    deps, sizes = sized
    request = _request('browse', {'where': BOTH, 'order': {'by': 'size', 'desc': False}})
    seen, cursor = [], None
    while True:
        page = read_exact_page(request, **deps, cursor=cursor)
        delivered = page.prefix(1) if page.matches else page.prefix()
        assert list(delivered.positions) == [match.position for match in delivered.matches]
        seen.extend(item['size'] for item in browse_projection(delivered)['items'])
        cursor = continuation_for(delivered)
        if cursor is None:
            break
    assert seen == sorted(sizes.values())


def test_a_condition_and_an_order_read_the_same_number(sized):
    deps, sizes = sized
    items = _walk({'where': {**BOTH, 'size': {'min': 100, 'max': 2500}}, 'order': {'by': 'size', 'desc': False}}, deps)
    assert [item['size'] for item in items] == [200, 200, 2500]


def test_a_measure_reports_one_number_over_the_population_and_each_bucket(sized):
    deps, sizes = sized
    memory = sorted(size for record, size in sizes.items() if record.startswith('mem_'))
    passages = sorted(size for record, size in sizes.items() if record.startswith('corp_'))
    everything = sorted(sizes.values())
    expected = {'sum': sum, 'min': min, 'max': max, 'avg': lambda values: round(sum(values) / len(values), 2)}
    for operation, compute in expected.items():
        result = fetch_stats(_request('fetch_stats', {
            'where': BOTH, 'group': ['id_prefix'], 'measure': {'op': operation, 'of': 'size'}}), **deps)
        assert result['complete'], result
        assert result['measure'] == {'op': operation, 'number': 'size', 'value': compute(everything),
                                     'records': len(everything)}
        buckets = {row['key']['id_prefix']: (row['records'], row['value']) for row in result['groups']['buckets']}
        assert buckets == {'mem_': (len(memory), compute(memory)), 'corp_': (len(passages), compute(passages))}
        # Buckets run from the largest measure down.
        values = [row['value'] for row in result['groups']['buckets']]
        assert values == sorted(values, reverse=True)
    alone = fetch_stats(_request('fetch_stats', {'where': BOTH, 'measure': {'op': 'sum', 'of': 'size'}}), **deps)
    assert alone['measure']['value'] == sum(everything) and 'groups' not in alone


def test_a_measure_counts_each_record_once_when_buckets_overlap(sized, monkeypatch):
    deps, sizes = sized
    monkeypatch.setattr('daecore.memory.records.schema.utc_now', lambda: NOW + timedelta(hours=1))
    result = fetch_stats(_request('fetch_stats', {
        'where': {'id_prefix': ['mem_']}, 'group': ['recorded_within'], 'measure': {'op': 'sum', 'of': 'size'}}), **deps)
    total = sum(size for record, size in sizes.items() if record.startswith('mem_'))
    assert result['groups']['overlapping'] is True
    assert {row['value'] for row in result['groups']['buckets']} == {total}
    assert len(result['groups']['buckets']) == 4
    assert result['measure'] == {'op': 'sum', 'number': 'size', 'value': total, 'records': 4}


def test_a_group_cursor_belongs_to_its_measure(sized):
    deps, _ = sized
    query = {'where': BOTH, 'group': ['id_prefix'], 'measure': {'op': 'sum', 'of': 'size'}}
    first = fetch_stats(_request('fetch_stats', query), **deps, limits=StatsLimits(groups=1))
    assert len(first['groups']['buckets']) == 1 and first.get('cursor')
    second = fetch_stats(_request('fetch_stats', query), **deps, limits=StatsLimits(groups=1), cursor=first['cursor'])
    assert [row['key']['id_prefix'] for page in (first, second) for row in page['groups']['buckets']] == ['mem_', 'corp_']
    other = {**query, 'measure': {'op': 'avg', 'of': 'size'}}
    with pytest.raises(PageError, match='different query'):
        fetch_stats(_request('fetch_stats', other), **deps, limits=StatsLimits(groups=1), cursor=first['cursor'])


def test_a_listing_that_cannot_finish_ordering_is_refused_rather_than_repeated(sized, monkeypatch):
    deps, _ = sized
    database, now = deps['memory_database'], [0.0]
    original = database.query_snapshot

    @contextmanager
    def observed(**kwargs):
        with original(**kwargs) as reader:
            def expire(sql):
                # The read that values every memory of the selection runs out of time.
                if sql.startswith('WITH page AS MATERIALIZED'):
                    now[0] = 28.0

            conn = reader._connection()
            conn.set_trace_callback(expire)
            try:
                yield reader
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(database, 'query_snapshot', observed)
    request = _request('browse', {'where': BOTH, 'order': {'by': 'size'}})
    with read_budget(clock=lambda: now[0]), pytest.raises(PageError, match='before the records could be ordered by size'):
        read_exact_page(request, **deps)


def test_a_size_that_cannot_be_read_is_named_in_a_listing_and_leaves_a_measure_incomplete(exact_population):
    from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY

    _, database, deps = exact_population
    readable = [make_record(letter * size, created_at=NOW) for letter, size in (('a', 30), ('b', 90))]
    damaged = make_record('# Notes' + 'm' * 50, origin='imported', created_at=NOW, metadata={HEADER_LENGTH_KEY: 7})
    commit_test_records(database, [*readable, damaged])
    deps['policy_snapshot']()['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    database._connection().execute(
        f"UPDATE records SET payload=json_set(payload, '$.metadata.{HEADER_LENGTH_KEY}', 99) WHERE id=?", (damaged.id,))
    database._connection().commit()
    memory = {'id_prefix': ['mem_', 'imp_']}
    page = read_exact_page(_request('browse', {'where': memory, 'order': {'by': 'size'}}), **deps)
    assert [item['size'] for item in browse_projection(page.prefix())['items']] == [90, 30]
    assert [omission.code for omission in page.omissions] == ['memory_record_unreadable']
    measured = fetch_stats(_request('fetch_stats', {'where': memory, 'measure': {'op': 'sum', 'of': 'size'}}), **deps)
    assert measured['complete'] is False and measured['reason'] == 'a memory record could not be read'


def test_citations_order_and_measure_owned_memory_alone(served):
    one = _remember(served, 'The installer runs twice.', (WS, 'docs/guide.md'))
    two = _remember(served, 'Two files say how to start.', (WS, 'docs/guide.md'), (WS, 'docs/notes.md'))
    none = _remember(served, 'A memory that cites nothing.')
    listed = rendered(served.browse(query={'order': {'by': 'citations'}, 'include': ['totals']},
                                    workspaces=['test']))
    # Only owned memory makes citations, so the passages the query would read by default are left out.
    assert set(listed['totals']) == {'records', 'mem_'}
    assert [(item['id'], item['citations']) for item in listed['items']] == [
        (shown(two), 2), (shown(one), 1), (shown(none), 0)]
    counted = rendered(served.stats(query={'measure': {'op': 'sum', 'of': 'citations'}}, workspaces=['test']))
    assert counted['measure'] == {'op': 'sum', 'number': 'citations', 'value': 3, 'records': 3}
    assert counted['totals'] == {'records': 3, 'mem_': 3}


def test_recall_groups_distinguish_indexed_sources_from_a_saved_zero(served):
    from daecore.server.reads.bucket_listing import group_listing

    _remember(served, 'A saved memory with no replies.')
    client, count = 'recall_returns_to_client', 'distinct_returns'
    query = {'where': {'id_prefix': ['doc_', 'mem_', 'corp_']}, 'group': [client, count]}
    stats = rendered(served.stats(query=query, workspaces=['test']))
    assert stats['totals'] == {'records': 5, 'mem_': 1, 'corp_': 1, 'doc_': 3}
    assert stats['groups']['buckets'] == [
        {'key': {client: 'inapplicable', count: 'inapplicable'}, 'records': 4},
        {'key': {client: 'none', count: '0'}, 'records': 1}]
    listing, _ = group_listing(query, stats['groups']['buckets'][0]['key'])
    items = rendered(served.browse(query=listing, workspaces=['test']))['items']
    assert sorted(item['id'].split('_')[0] for item in items) == ['corp', 'doc', 'doc', 'doc']


def test_lineage_orders_and_measures_memory_by_its_correction_history(served):
    old = served.store.remember('The former setting.', now=NOW).record
    new = served.store.remember('The replacement setting.', now=NOW).record
    alone = served.store.remember('A memory nothing ever corrected.', now=NOW).record
    supersede_record(served.store, old.id, CorrectionRequest(
        reason='Replace the old setting.', now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(served.store, old.id, winner=new),
    ), replacement=Replacement(new))
    everything = {'id_prefix': ['mem_'], 'state': 'all'}
    listed = rendered(served.browse(query={'where': everything, 'order': {'by': 'lineage_members'}}, workspaces=['test']))
    assert [item['lineage_members'] for item in listed['items']] == [2, 2, 1]
    assert listed['items'][-1]['id'] == shown(alone.id)
    measured = rendered(served.stats(query={'where': everything, 'group': ['state'],
                                            'measure': {'op': 'max', 'of': 'lineage_members'}}, workspaces=['test']))
    assert {row['key']['state']: row['value'] for row in measured['groups']['buckets']} == {'current': 2, 'retired': 2}
    assert measured['measure'] == {'op': 'max', 'number': 'lineage_members', 'value': 2, 'records': 3}


def test_whole_documents_order_and_measure_by_size_and_passages(served):
    long_text = '# Long\n\n' + 'w' * 2500 + '\n'
    with closing(connections.open_db(served.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/long.md', corpus_state='live',
            input_sha256=hashlib.sha256(long_text.encode()).hexdigest(), outline=outline_document(long_text, markdown=True)))
        conn.commit()
    documents = {'id_prefix': ['doc_']}
    lengths = {'docs/long.md': len(long_text), **{path: len(text) for (workspace, path), text in TEXTS.items()
                                                  if workspace == WS}}
    by_size = rendered(served.browse(query={'where': documents, 'order': {'by': 'size'}}, workspaces=['test']))
    assert [(item['source_path'], item['size']) for item in by_size['items']] == sorted(
        lengths.items(), key=lambda entry: (entry[1], shown(document_id(WS, entry[0]))), reverse=True)
    total = rendered(served.stats(query={'where': documents, 'measure': {'op': 'sum', 'of': 'size'}}, workspaces=['test']))
    assert total['measure'] == {'op': 'sum', 'number': 'size', 'value': sum(lengths.values()), 'records': 4}
    by_passages = rendered(served.browse(query={'where': documents, 'order': {'by': 'passages'}}, workspaces=['test']))
    assert by_passages['items'][0]['source_path'] == 'docs/guide.md' and by_passages['items'][0]['passages'] == 1
    assert [item['passages'] for item in by_passages['items']] == [1, 0, 0, 0]
    most = rendered(served.stats(query={'where': documents, 'measure': {'op': 'max', 'of': 'passages'}}, workspaces=['test']))
    assert most['measure'] == {'op': 'max', 'number': 'passages', 'value': 1, 'records': 4}


@pytest.mark.parametrize('tool, query, message', [
    ('browse', {'order': {'by': 'passages'}}, 'order reads passages, which only doc_ records carry; name doc_ in id_prefix'),
    ('browse', {'where': {'id_prefix': ['corp_']}, 'order': {'by': 'citations'}}, 'which only mem_ records carry'),
    ('browse', {'order': {'by': 'weight'}},
     'order must be one of newest_first, oldest_first, last_returned_by_recall_first, or an object with by'),
    ('browse', {'order': {'by': 'size', 'desc': 'yes'}}, 'order must be one of'),
    ('browse', {'order': {'by': 'size', 'then': 'id'}}, 'order must be one of'),
    ('fetch_stats', {'measure': {'op': 'median', 'of': 'size'}}, 'measure must be an object with op'),
    ('fetch_stats', {'measure': {'of': 'size'}}, 'measure must be an object with op'),
    ('fetch_stats', {'measure': {'op': 'sum', 'of': 'passages'}}, 'measure reads passages, which only doc_ records carry'),
    ('browse', {'measure': {'op': 'sum', 'of': 'size'}}, 'browse query takes from, where, order, include; not measure'),
])
def test_an_order_or_a_measure_that_cannot_be_read_is_refused(tool, query, message):
    with pytest.raises(PageError, match=message):
        _request(tool, query)
