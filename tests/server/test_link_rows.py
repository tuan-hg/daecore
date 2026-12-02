"""Rows of links: with from links, browse lists and fetch_stats counts the links one condition matches
among the records where selects.

Each row is one link as a selected record has it, naming its direction: the record writing it, the held
item it lands on, the text it is written in, the citation's status or the written link's resolution,
and its text as written. A link between two selected records read both ways is a row of each, so a
count of links is the sum of the records' occurrences.
"""
from __future__ import annotations

import pytest

from daecore.server.reads.bucket_listing import group_listing
from tests._helpers.evidence_ids import shown
from tests._helpers.recall_returns import deliver
from tests._helpers.replies import rendered
from tests.server._link_fixture import (
    GUIDE,
    _call,
)
from tests.server._link_fixture import (
    graph as graph,
)
from tests.server._link_fixture import (
    linked as linked,
)
from tests.server._link_fixture import (
    noted as noted,
)
from tests.server._link_fixture import (
    served as served,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

EVERY_LINKED = {'id_prefix': ['mem_', 'imp_', 'doc_'], 'state': 'all'}


def _listed(served, where, *, workspaces='all', **query) -> dict:
    """Every page of links one query lists."""
    items, cursor = [], None
    for _page in range(64):
        packet = rendered(served.browse(query={'from': 'links', 'where': where, **query}, workspaces=workspaces,
                                        cursor=cursor))
        assert 'items' in packet and packet.get('code') is None, packet
        items.extend(packet['items'])
        cursor = packet.get('cursor')
        if cursor is None:
            return {**packet, 'items': items}
    pytest.fail('the listing never finished')


def _counted(served, where, *, workspaces='all', group=None) -> dict:
    packet = _call(served.stats, query={'from': 'links', 'where': where, **({'group': group} if group else {})},
                   workspaces=workspaces)
    assert packet['ok'] and packet['complete'] and packet['unit'] == 'links', packet
    assert 'cursor' not in packet, packet
    return packet


def test_a_document_s_unresolved_link_is_one_row_with_its_text_as_written(served, linked):
    listed = _listed(served, {'id_prefix': ['doc_'], 'links': [{'direction': 'out', 'resolution': ['unresolved']}]},
                     workspaces=['test'])
    # The guide links to the notes, which were deleted: nothing holds them, so the row has no target.
    assert listed['items'] == [{'from': shown(GUIDE), 'kind': 'points_to', 'direction': 'out', 'owner': 'document',
                                'resolution': 'unresolved', 'written': '[the notes](notes.md)'}]


def test_an_id_of_a_file_in_an_unselected_workspace_names_nothing(served, linked):
    from contextlib import closing

    from daecore.documents.identity import document_id
    from daecore.storage.index import chunk_projection, connections
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests.server._link_fixture import OTHER, TEXTS, _remember

    other = document_id(OTHER, 'docs/other.md')
    with closing(connections.open_db(served.base)) as conn:
        chunk_projection.insert_chunk(conn, embedding=[0.25] * 3, now_epoch=0, chunk=project_chunks([make_chunk(
            TEXTS[(OTHER, 'docs/other.md')], source_path='docs/other.md', section_path='# Other', workspace_id=OTHER,
        )])[0])
        conn.commit()
        heading = str(conn.execute('SELECT id FROM document_outline WHERE document_id = ? AND id <> ? ORDER BY ordinal',
                                   (other, other)).fetchone()[0])
        passage = str(conn.execute("SELECT id FROM chunks WHERE workspace_id = ? AND source_path = 'docs/other.md' "
                                   'AND memory_id IS NULL', (OTHER,)).fetchone()[0])
    source = _remember(served, f'See the file {other}, its heading {heading} and its passage {passage}.')

    def named(workspaces):
        rows = _listed(served, {'id_prefix': ['mem_'], 'links': [{'direction': 'out', 'resolution': [
            'held', 'unresolved']}]}, workspaces=workspaces)['items']
        return sorted((row.get('to') or '', row['resolution']) for row in rows if row['from'] == shown(source))

    # A reader of every workspace holds all three. To a reader of one workspace alone, an id of a file
    # in another names nothing, so the memory writes no link there.
    assert named('all') == sorted((shown(item), 'held') for item in (other, heading, passage))
    assert named(['test']) == []


def test_a_link_between_two_selected_records_is_a_row_of_each(served, linked):
    rows = _listed(served, {'links': [{'kind': 'cites'}]})['items']
    # The chain cites the installer note: one citation, out of one selected memory and into the other.
    chain = [row for row in rows if row['from'] == shown(linked.chain) and row.get('to') == shown(linked.current)]
    assert sorted(row['direction'] for row in chain) == ['in', 'out']
    # Only a citation the record makes has a status; it describes links a record writes.
    assert {row['direction'] for row in rows if 'status' in row} == {'out'}
    assert all(row['owner'] == 'body' for row in rows)


def test_a_return_condition_selects_the_holder_and_counts_its_links(served, linked):
    deliver(served.store, [linked.chain], name='chain', at='2026-09-01T12:00:00Z')
    where = {'links': [{'kind': 'cites', 'direction': 'out'}], 'times_returned_by_recall': {'min': 1}}
    listed = _listed(served, where, order='last_returned_by_recall_first')
    assert (shown(linked.chain), shown(linked.current)) in [(row['from'], row.get('to')) for row in listed['items']]
    assert {row['from'] for row in listed['items']} == {shown(linked.chain)}
    assert _counted(served, where)['totals']['links'] == len(listed['items'])


def test_two_recipients_and_two_citations_count_each_selected_unit_once(served, linked):
    for i, client in enumerate(('App A', 'App B', 'App A'), 1):
        deliver(served.store, [linked.plain], name=f'plain{i}', at=f'2026-09-0{i}T12:00:00Z', client=client)
    app = 'recall_returns_to_client'
    group = [app, 'link_kind']
    # Two different memories cite this one. Each recipient gets one record or two incoming links.
    where = {'returned_by_recall': {'client': 'App A'}, 'links': [{'kind': 'cites', 'direction': 'in'}]}
    query = {'where': where, 'group': group, 'measure': {'op': 'sum', 'of': 'distinct_returns'}}
    counted = _call(served.stats, query=query, workspaces='all')
    assert counted['totals'] == {'records': 1, 'mem_': 1}
    assert counted['measure']['value'] == 3
    assert [(b['key'], b['records'], b['value']) for b in counted['groups']['buckets']] == [
        ({app: client, 'link_kind': 'cites'}, 1, 3) for client in ('App A', 'App B')]
    links = _counted(served, where, group=group)
    assert links['totals'] == {'links': 2, 'mem_': 2}
    assert [(b['key'], b['links']) for b in links['groups']['buckets']] == [
        ({app: client, 'link_kind': 'cites'}, 2) for client in ('App A', 'App B')]
    listing, _ = group_listing({'from': 'links', 'where': where}, links['groups']['buckets'][0]['key'])
    assert {r['from'] for r in _listed(served, listing['where'])['items']} == {
        shown(linked.cites_memory), shown(linked.second_citer)}


def test_a_link_written_as_a_path_is_a_row_of_its_memory_and_of_the_document(served, linked):
    written = '[the guide](docs/guide.md)'
    rows = _listed(served, {'id_prefix': ['mem_', 'doc_'], 'links': [{'kind': 'points_to'}]})['items']
    # The memory names the guide by its path, never by its id: the link still lands on the guide.
    pair = [row for row in rows if row['from'] == shown(linked.linking) and row.get('to') == shown(GUIDE)]
    assert sorted(row['direction'] for row in pair) == ['in', 'out']
    assert {row['written'] for row in pair} == {written}
    into = _listed(served, {'id_prefix': ['doc_'], 'links': [{'kind': 'points_to', 'direction': 'in'}]})
    assert [(row['from'], row['to'], row['owner']) for row in into['items']] == [
        (shown(linked.linking), shown(GUIDE), 'body')]
    # A count of the documents such a link lands on selects the guide, as the listing does.
    counted = _call(served.stats, query={'where': {'id_prefix': ['doc_'],
                                                   'links': [{'kind': 'points_to', 'direction': 'in'}]}},
                    workspaces='all')
    assert counted['ok'] and counted['totals']['doc_'] == 1, counted


def test_a_note_s_link_names_its_note(served, noted):
    rows = _listed(served, {'links': [{'owner': ['note'], 'direction': 'out'}]})['items']
    assert rows == [{'from': shown(noted.annotated), 'kind': 'mentions', 'direction': 'out',
                     'to': shown(noted.plain), 'owner': 'note', 'note_id': noted.note_id, 'resolution': 'held',
                     'written': noted.plain}]


def test_a_count_of_links_is_the_sum_of_the_records_occurrences_and_lists_back(served, noted):
    for condition in ({'kind': 'cites'}, {}, {'direction': 'out'}):
        records = rendered(served.browse(query={'where': {**EVERY_LINKED, 'links': [condition]},
                                                'include': ['link_counts']}, workspaces='all'))
        assert 'cursor' not in records or records['cursor'] is None, records
        occurrences = sum(entry['occurrences'][0] for entry in records['link_counts'])
        where = {**EVERY_LINKED, 'links': [condition]}
        counted = _counted(served, where)
        assert counted['totals']['links'] == occurrences, condition
        listed = _listed(served, where, include=['totals'])
        assert len(listed['items']) == listed['totals']['links'] == occurrences, condition


@pytest.mark.parametrize('group', [
    ['link_kind'], ['link_owner'], ['link_status'], ['link_resolution'], ['link_target'],
    ['id_prefix', 'link_kind'], ['link_owner', 'link_kind'], ['state', 'link_owner'],
])
@pytest.mark.parametrize('direction', [None, 'both'])
def test_every_bucket_of_links_lists_back_exactly_the_links_it_counts(served, noted, group, direction):
    where = {**EVERY_LINKED, 'links': [{'direction': direction} if direction else {}]}
    counted = _counted(served, where, group=group)
    assert counted['groups']['buckets'], counted
    for bucket in counted['groups']['buckets']:
        listing, _notes = group_listing({'from': 'links', 'where': where, 'group': group}, bucket['key'])
        assert listing['from'] == 'links', listing
        listed = _listed(served, listing['where'], include=['totals'])
        assert listed['totals']['links'] == len(listed['items']) == bucket['links'], (bucket, listing)
    # The reply's own call, as an agent receives it, lists its first group: no link key names a where field.
    call, = counted['next']
    listed = _listed(served, call['arguments']['query']['where'], include=['totals'],
                     workspaces=call['arguments']['workspaces'])
    assert listed['totals']['links'] == counted['groups']['buckets'][0]['links'], (call, listed)


def _small_pages(monkeypatch, **limits):
    from daecore.server.reads import exact

    read = exact.read_exact_page
    monkeypatch.setattr(exact, 'read_exact_page',
                        lambda request, **arguments: read(request, **arguments, limits=exact.PageLimits(**limits)))


def _selected_record(row: dict) -> str:
    """The selected record a row of links is listed under."""
    return row['from'] if row['direction'] == 'out' else row['to']


@pytest.mark.parametrize('order', ['newest_first', 'oldest_first'])
def test_a_page_of_links_continues_inside_a_record(served, noted, monkeypatch, order):
    where = {'id_prefix': ['mem_'], 'links': [{}]}
    whole = _listed(served, where, order=order)['items']
    # Under the plain note alone are three links: two citations into it and the note's mention.
    assert len([row for row in whole if row.get('to') == shown(noted.plain) and row['direction'] == 'in']) == 3
    _small_pages(monkeypatch, max_links=1)
    paged, cursor = [], None
    for _page in range(64):
        packet = rendered(served.browse(query={'from': 'links', 'where': where, 'order': order}, workspaces='all',
                                        cursor=cursor))
        assert len(packet['items']) <= 1, packet
        paged.extend(packet['items'])
        cursor = packet.get('cursor')
        if cursor is None:
            break
    else:
        pytest.fail('the listing never ended')
    # One link a page, continuing inside a record: nothing listed twice or left out.
    assert paged == whole


def test_links_follow_the_order_of_their_records(served, noted):
    from itertools import groupby

    def by_record(order):
        rows = _listed(served, {'id_prefix': ['mem_'], 'links': [{}]}, order=order)['items']
        return [(record, list(group)) for record, group in groupby(rows, key=_selected_record)]

    newest = by_record('newest_first')
    # Each record's links keep their reading order; the records reverse.
    assert by_record('oldest_first') == newest[::-1]
    assert len({record for record, _rows in newest}) == len(newest)


def test_a_cursor_continues_only_the_kind_of_listing_it_came_from(served, noted, monkeypatch):
    _small_pages(monkeypatch, max_positions=1, max_links=1)
    where = {'id_prefix': ['mem_'], 'links': [{}]}
    records = _call(served.browse, query={'where': where}, workspaces='all')['cursor']
    links = _call(served.browse, query={'from': 'links', 'where': where}, workspaces='all')['cursor']
    assert records and links
    for query, cursor in (({'from': 'links', 'where': where}, records), ({'where': where}, links)):
        refused = _call(served.browse, query=query, workspaces='all', cursor=cursor)
        assert (refused['ok'], refused['code']) == (False, 'invalid_cursor'), refused


def test_a_long_written_link_is_shown_shortened(served, linked):
    from tests.server._link_fixture import _remember

    label = 'the guide ' * 400
    long = _remember(served, f'Read [{label.strip()}](docs/guide.md) first.')
    rows = _listed(served, {'id_prefix': ['mem_'], 'links': [{'kind': 'points_to', 'direction': 'out',
                                                               'target': GUIDE}]})['items']
    (row,) = [row for row in rows if row['from'] == shown(long)]
    assert row['shortened'] is True and len(row['written']) <= 512 and row['written'].startswith('[the guide')
    assert row['to'] == shown(GUIDE)


def test_bounded_links_group_by_their_records_and_list_back(served, noted):
    condition = {'items': {'min': 2}}
    counted = _counted(served, {**EVERY_LINKED, 'links': [condition]}, group=['id_prefix'])
    assert counted['groups']['buckets'], counted
    for bucket in counted['groups']['buckets']:
        where = {**EVERY_LINKED, 'id_prefix': [bucket['key']['id_prefix']], 'links': [condition]}
        listed = _listed(served, where, include=['totals'])
        assert listed['totals']['links'] == len(listed['items']) == bucket['links'], bucket


def _answered(tool, **arguments) -> tuple[dict, dict]:
    """One tool's reply and what it reports for the audit, read in this thread so the test's read budget is the call's."""
    import time

    from tests._helpers.replies import shown_packet

    pending = tool.__wrapped__(**arguments, ctx=None)
    return shown_packet(pending.serialize(time.perf_counter())), pending.audit


def test_links_past_the_read_deadline_are_refused_not_listed_in_part(served, linked, monkeypatch):
    from daecore.request_deadline import read_budget
    from daecore.server.reads.browse_links import LinkFilterRead
    from daecore.server.tools.browse import browse

    matches, now = LinkFilterRead.matches, [0.0]

    def spend_the_budget(read, holder):
        matched = matches(read, holder)
        now[0] = 60.0
        return matched

    arguments = {'query': {'from': 'links', 'where': {'links': [{'kind': 'cites'}]}}, 'workspaces': 'all'}
    with read_budget(clock=lambda: now[0]):
        assert _answered(browse, **arguments)[0]['items']
    monkeypatch.setattr(LinkFilterRead, 'matches', spend_the_budget)
    with read_budget(clock=lambda: now[0]):
        packet, _audit = _answered(browse, **arguments)
    # The records found before the stop cannot be listed whole, and a part would read as all of their links.
    assert (packet['ok'], packet['code']) == (False, 'read_incomplete'), packet
    assert 'before the links could be listed' in packet['error'], packet


def test_a_count_of_links_reports_the_links_it_counted_for_the_audit(served, linked):
    from daecore.server.tools.browse import fetch_stats

    packet, audit = _answered(fetch_stats, query={'from': 'links', 'where': {'links': [{'kind': 'cites'}]}},
                              workspaces='all')
    assert packet['totals']['links'] > 0 and audit == {'records_read': packet['totals']['links']}


def test_a_count_of_links_offers_no_report_it_refuses(served, linked):
    packet = rendered(served.stats(query={'from': 'links', 'where': {'links': [{'kind': 'cites'}]}},
                                   workspaces='all'))
    assert packet['totals']['links'] > 0 and not packet.get('more'), packet


@pytest.mark.parametrize(('query', 'code'), [
    ({'from': 'links', 'where': {'links': [{'kind': 'cites'}, {'direction': 'out'}]}}, 'invalid_request'),
    ({'from': 'links', 'where': {}}, 'invalid_request'),
    ({'from': 'links', 'where': {'links': [{'kind': 'cites', 'absent': True}]}}, 'invalid_request'),
    # A range that zero meets selects records without such a link, which have none to list.
    ({'from': 'links', 'where': {'links': [{'occurrences': {'max': 0}}]}}, 'invalid_request'),
    ({'from': 'links', 'where': {'links': [{'items': {'min': 0, 'max': 3}}]}}, 'invalid_request'),
    ({'from': 'links', 'where': {'links': [{}]}, 'include': ['link_counts']}, 'invalid_request'),
    ({'from': 'links', 'where': {'links': [{}]}, 'include': ['full_text']}, 'invalid_request'),
    ({'from': 'nothing', 'where': {'links': [{}]}}, 'invalid_request'),
])
def test_a_listing_of_links_refuses_what_describes_records(served, query, code):
    packet = _call(served.browse, query=query, workspaces='all')
    assert (packet['ok'], packet['code']) == (False, code), packet


@pytest.mark.parametrize(('query', 'code'), [
    ({'from': 'links', 'where': {'links': [{}]}, 'group': ['link_items']}, 'invalid_group'),
    ({'from': 'links', 'where': {'links': [{}]}, 'measure': {'op': 'sum', 'of': 'size'}}, 'invalid_request'),
    ({'from': 'links', 'where': {'links': [{}]}, 'reports': ['links']}, 'invalid_request'),
    # A link split's bucket added to the condition would change the records its items select.
    ({'from': 'links', 'where': {'links': [{'items': {'min': 2}}]}, 'group': ['link_target']}, 'invalid_group'),
    ({'from': 'links', 'where': {'links': [{'occurrences': {'min': 2}}]}, 'group': ['link_kind']}, 'invalid_group'),
])
def test_a_count_of_links_refuses_what_describes_records(served, query, code):
    packet = _call(served.stats, query=query, workspaces='all')
    assert (packet['ok'], packet['code']) == (False, code), packet
