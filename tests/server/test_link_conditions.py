"""Link conditions in browse and fetch_stats: a list of independent conditions on a record's links.

Each condition selects records by links of a kind and direction, held target or not. A status, a
resolution, a target or the document a target is in describes links the record itself writes; the
owner, the text a link is written in, is read both ways. Ranges count the distinct held items linked
that way and the links themselves. Memory and whole documents carry links; a passage never writes one,
so link conditions leave passages out.
"""
from __future__ import annotations

from itertools import combinations

import pytest

from daecore.server.reads.bucket_listing import count_next, group_listing
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.replies import rendered
from tests.server._link_fixture import (
    GUIDE,
    _call,
    _remember,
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



def _ids(served, where, *, workspaces='all', include=()):
    packet = _call(served.browse, query={'where': where, 'include': list(include)}, workspaces=workspaces)
    assert packet['ok'], packet
    return packet


def _memories(served, links, *, workspaces='all'):
    packet = _ids(served, {'links': links}, workspaces=workspaces)
    return {stored(served.store, item['id']) for item in packet['items']}


def test_a_status_list_matches_any_of_its_conditions_in_citations_the_record_makes(served, linked):
    assert _memories(served, [{'kind': 'cites', 'status': ['gone', 'moved']}]) == {
        linked.stale, linked.cites_old, linked.moved}
    # With a status, any kind means a citation.
    assert _memories(served, [{'status': ['moved']}]) == {linked.moved}


def test_conditions_hold_independently_on_one_record(served, linked):
    # The installer note is cited by the chain and cites the guide: two conditions, one record.
    assert _memories(served, [{'kind': 'cites', 'direction': 'in'}, {'kind': 'cites', 'direction': 'out'}]) == {
        linked.current}


def test_ranges_count_distinct_held_items_and_the_links_themselves(served, linked):
    # Both directions unless one is named: the installer note cites the guide and is cited by the chain;
    # the plain note is cited by two memories, each an item of its own.
    assert _memories(served, [{'items': {'min': 2}}]) == {linked.current, linked.plain}
    assert _memories(served, [{'kind': 'cites', 'direction': 'in', 'items': {'min': 2}}]) == {linked.plain}
    assert linked.current not in _memories(served, [{'kind': 'cites', 'items': {'min': 1, 'max': 1}}])
    assert linked.chain in _memories(served, [{'kind': 'cites', 'items': {'min': 1, 'max': 1}}])
    # Both ranges must hold: the plain note's two citers make two citations, not one.
    cited_twice = {'kind': 'cites', 'direction': 'in', 'items': {'min': 2}}
    assert _memories(served, [{**cited_twice, 'occurrences': {'max': 2}}]) == {linked.plain}
    assert _memories(served, [{**cited_twice, 'occurrences': {'max': 1}}]) == set()
    # A citation of a file that was deleted still selects its memory, though it holds no item.
    assert linked.stale in _memories(served, [{'kind': 'cites', 'direction': 'out', 'occurrences': {'min': 1}}])
    unheld = _memories(served, [{'kind': 'cites', 'direction': 'out', 'items': {'max': 0}}])
    # A range that zero meets also selects records with no such link at all.
    assert {linked.stale, linked.prose} <= unheld and linked.current not in unheld


def test_text_saved_since_the_index_last_caught_up_meets_a_condition(served):
    from daecore.memory.annotation_writes import annotate_record
    from tests._helpers.memory_revisions import reviewed_revisions

    memory = _remember(served, 'A memory whose link comes in a later note.')
    annotate_record(served.store, memory, content='Read [the guide](docs/guide.md).',
                    expected_revisions=reviewed_revisions(served.store, memory))
    assert _memories(served, [{'kind': 'points_to', 'direction': 'out'}]) == {memory}
    assert _memories(served, [{'target': GUIDE}]) == {memory}


def test_absence_selects_records_with_no_such_link(served, linked):
    without = _memories(served, [{'kind': 'cites', 'direction': 'out', 'absent': True}])
    assert {linked.linking, linked.web, linked.plain, linked.new} <= without
    assert not {linked.current, linked.stale, linked.chain, linked.passage_citer} & without


def test_a_resolution_describes_written_links_the_record_makes(served, linked):
    assert _memories(served, [{'resolution': ['outside']}]) == {linked.web}
    assert _memories(served, [{'resolution': ['held']}]) == {linked.linking}
    assert _memories(served, [{'kind': 'points_to', 'resolution': ['held', 'outside']}]) == {
        linked.linking, linked.web}


def test_a_target_is_the_item_linked_to_and_target_in_the_file_holding_it(served, linked):
    assert _memories(served, [{'target': GUIDE}]) == {linked.current, linked.linking}
    assert _memories(served, [{'kind': 'cites', 'target': GUIDE}]) == {linked.current}
    # A cited passage stays a target of its own, and is in the file that holds it.
    assert _memories(served, [{'target': linked.passage}]) == {linked.passage_citer}
    assert _memories(served, [{'target_in': GUIDE}]) == {linked.current, linked.linking, linked.passage_citer}
    # A shortened id names its item as a listing shows it.
    assert _memories(served, [{'target': shown(GUIDE)}]) == {linked.current, linked.linking}
    # A passage is a target, never the file that holds one.
    refused = _call(served.browse, query={'where': {'links': [{'target_in': linked.passage}]}}, workspaces='all')
    assert (refused['ok'], refused['code']) == (False, 'invalid_filter'), refused


def test_the_memories_citing_one_item_are_listed_without_reading_the_rest(served, linked, monkeypatch):
    """Each memory a page confirms counts toward its limit, so confirming every citing memory to find the few
    that cite one item would leave pages empty."""
    from functools import partial

    from daecore.server.reads import exact
    from daecore.server.reads._exact_types import PageLimits

    for number in range(6):
        _remember(served, f'Newer memory {number} cites something else.', linked.current)
    monkeypatch.setattr(exact, 'read_exact_page', partial(exact.read_exact_page, limits=PageLimits(ordinary_confirmations=2)))
    where = {'links': [{'kind': 'cites', 'target': shown(linked.passage)}]}
    page = rendered(served.browse(query={'where': where}, workspaces='all'))
    assert [stored(served.store, item['id']) for item in page['items']] == [linked.passage_citer] and 'cursor' not in page
    nothing = rendered(served.browse(query={'where': {'links': [{'kind': 'cites', 'target': 'mem_' + '0' * 16}]}}, workspaces='all'))
    assert nothing['outcome'] == 'empty' and 'cursor' not in nothing


def test_an_owner_names_the_text_a_link_is_written_in(served, noted):
    # The note names the plain note: one link, out of the noted memory and into the plain note.
    assert _memories(served, [{'owner': ['note']}]) == {noted.annotated, noted.plain}
    assert _memories(served, [{'owner': ['note'], 'direction': 'out'}]) == {noted.annotated}
    # Two bodies cite the plain note; the noted memory's body writes nothing.
    assert noted.plain in _memories(served, [{'owner': ['body'], 'direction': 'in'}])
    assert noted.annotated not in _memories(served, [{'owner': ['body']}])
    # A replacement is written nowhere: the memory whose one link replaced the old port has no owner.
    assert noted.new not in _memories(served, [{'owner': ['body', 'note', 'document']}])
    documents = _ids(served, {'id_prefix': ['doc_'], 'links': [{'owner': ['document'], 'direction': 'out'}]},
                     workspaces=['test'])
    assert shown(GUIDE) in {item['id'] for item in documents['items']}


def test_inspected_links_name_the_text_each_is_written_in(served, noted):
    def rows(item, workspaces='all'):
        packet = _call(served.tools['inspect'], id=item, links=True, workspaces=workspaces)
        assert packet['ok'], packet
        return packet['inspection']['links']['items']

    # The same words as a condition's owner, with the note's id beside a note.
    assert [(row['kind'], row['owner'], row.get('note_id')) for row in rows(noted.annotated)] == [
        ('mentions', 'note', noted.note_id)]
    assert {(row['owner'], row.get('note_id')) for row in rows(noted.plain)} == {
        ('body', None), ('note', noted.note_id)}
    written = [row for row in rows(GUIDE, workspaces=['test']) if row['direction'] == 'out']
    assert written and {row['owner'] for row in written} == {'document'}


def test_link_counts_show_each_conditions_numbers_beside_each_item(served, linked):
    query = {'where': {'links': [{'items': {'min': 2}}, {'kind': 'cites', 'direction': 'out'}]},
             'include': ['link_counts']}
    shown_reply = rendered(served.browse(query=query, workspaces='all'))
    assert [stored(served.store, item['id']) for item in shown_reply['items']] == [linked.current]
    # The installer note: two items both ways (the guide, and the chain citing it), one citation it makes.
    assert shown_reply['link_counts'] == [{'id': shown_reply['items'][0]['id'], 'items': [2, 1], 'occurrences': [2, 1]}]
    plain = rendered(served.browse(query={'where': query['where']}, workspaces='all'))
    assert 'link_counts' not in plain and 'link_counts' not in plain.get('more', [])


def test_whole_documents_carry_links_and_passages_never_write_one(served, linked):
    documents = _ids(served, {'id_prefix': ['doc_'], 'links': [{'resolution': ['unresolved']}]}, workspaces=['test'])
    # The guide links to the notes, which were deleted.
    assert [item['id'] for item in documents['items']] == [shown(GUIDE)]
    targeted = _ids(served, {'id_prefix': ['doc_'], 'links': [{'direction': 'in'}]}, workspaces=['test'])
    assert shown(GUIDE) in {item['id'] for item in targeted['items']}
    mixed = _ids(served, {'id_prefix': ['corp_', 'doc_'], 'links': [{'direction': 'in'}]}, workspaces=['test'],
                 include=['totals'])
    assert set(mixed['totals']) == {'records', 'doc_'}, 'a passage writes no link'
    counted = _call(served.stats, query={'where': {'id_prefix': ['doc_'], 'links': [{'resolution': ['unresolved']}]}},
                    workspaces=['test'])
    assert counted['ok'] and counted['totals']['doc_'] == 1


def test_a_count_and_its_listing_select_the_same_records(served, linked):
    links = [{'kind': 'cites', 'items': {'min': 1}}, {'direction': 'out'}]
    listed = _memories(served, links)
    counted = _call(served.stats, query={'where': {'links': links}}, workspaces='all')
    assert counted['ok'] and counted['totals']['records'] == len(listed)


@pytest.mark.parametrize('links', [
    [{'kind': 'cites', 'direction': 'in', 'status': ['current']}],
    [{'kind': 'cites', 'direction': 'both', 'status': ['current']}],
    [{'kind': 'points_to', 'status': ['current']}],
    [{'kind': 'cites', 'resolution': ['held']}],
    [{'status': ['current'], 'resolution': ['held']}],
    [{'direction': 'in', 'target': GUIDE}],
    [{'kind': 'cites', 'absent': True, 'status': ['gone']}],
    [{'kind': 'cites', 'absent': True, 'items': {'min': 1}}],
    [{'kind': 'cites', 'status': []}],
    [{'kind': 'replaces', 'owner': ['body']}],
    [{'kind': 'cites', 'absent': True, 'owner': ['body']}],
    [{'owner': ['correction']}],
    [],
])
def test_conditions_without_a_meaning_are_refused(served, links):
    packet = _call(served.browse, query={'where': {'links': links}}, workspaces='all')
    assert (packet['ok'], packet['code']) == (False, 'invalid_filter'), packet


def test_a_link_condition_on_passages_alone_is_refused(served):
    packet = _call(served.browse, query={'where': {'id_prefix': ['corp_'], 'links': [{'direction': 'in'}]}},
                   workspaces='all')
    assert (packet['ok'], packet['code']) == (False, 'invalid_filter'), packet


EVERY_LINKED = {'id_prefix': ['mem_', 'imp_', 'doc_'], 'state': 'all'}


def _buckets(served, group, where=EVERY_LINKED, workspaces='all'):
    packet = rendered(served.stats(query={'where': where, 'group': group}, workspaces=workspaces))
    assert 'groups' in packet and 'cursor' not in packet, packet
    return packet['groups']


LINK_SPLITS = ['link_kind', 'link_items', 'link_status', 'link_resolution', 'link_target', 'link_owner']
# A citation's status and a written link's resolution describe different links, so the count refuses the pair.
LINK_GROUPS = [[split] for split in LINK_SPLITS] + [
    list(pair) for pair in combinations(LINK_SPLITS, 2) if set(pair) != {'link_status', 'link_resolution'}] + [
    [split, record] for split in LINK_SPLITS for record in ('id_prefix', 'state', 'creator_client', 'origin_workspace')]


@pytest.mark.parametrize('group', LINK_GROUPS, ids=['+'.join(group) for group in LINK_GROUPS])
def test_every_link_bucket_lists_back_exactly_the_records_it_counts(served, noted, group):
    query = {'where': EVERY_LINKED, 'group': group}
    groups = _buckets(served, group)
    assert groups['buckets']
    for bucket in groups['buckets']:
        found = group_listing(query, bucket['key'])
        if found is None:
            # A record saved outside any workspace is in no group a condition selects.
            assert bucket['key'].get('origin_workspace', '') is None, bucket
            continue
        listed = rendered(served.browse(query={**found[0], 'include': ['totals']}, workspaces='all'))
        assert listed['totals']['records'] == bucket['records'], (bucket, found[0], listed['totals'])
    # The reply's own call, ids as the reply shows them, lists the group the same rules pick from what it shows.
    reply = rendered(served.stats(query=query, workspaces='all'))
    expected = count_next(query, 'all', groups['buckets'])
    if expected is None:
        assert 'next' not in reply, reply
        return
    call, shown = reply['next'][0], expected['arguments']['query']
    named = next(bucket for bucket in groups['buckets'] if (group_listing(query, bucket['key']) or [None])[0] == shown)
    listed = rendered(served.browse(query={**call['arguments']['query'], 'include': ['totals']},
                                    workspaces=call['arguments']['workspaces']))
    assert listed['totals']['records'] == named['records'], (call, listed)


def test_link_splits_count_records_by_the_links_they_have(served, linked):
    def counted(group):
        return {tuple(bucket['key'].values()): bucket['records']
                for bucket in _buckets(served, group, where={'id_prefix': ['mem_']})['buckets']}

    kinds = counted(['link_kind'])
    # The memory that names the guide; the one that replaced the old port; none for a web address alone.
    assert (kinds[('points_to',)], kinds[('replaces',)]) == (1, 1) and kinds[('none',)] >= 1
    statuses = counted(['link_status'])
    assert (statuses[('gone',)], statuses[('moved',)]) == (2, 1)
    # Two memories link to the guide, one citing it and one naming it; the passage is a target of its own.
    targets = counted(['link_target'])
    assert targets[(shown(GUIDE),)] == 2 and targets[(shown(linked.passage),)] == 1
    # Each record is in exactly one bucket of the items it links, and both directions count.
    items = _buckets(served, ['link_items'], where={'id_prefix': ['mem_']})
    total = rendered(served.stats(query={'where': {'id_prefix': ['mem_']}}, workspaces='all'))['totals']['records']
    assert not items['overlapping'] and sum(bucket['records'] for bucket in items['buckets']) == total
    assert {tuple(bucket['key'].values()): bucket['records'] for bucket in items['buckets']}[('2-4',)] == 2
    # Paired, items are counted within each kind: the installer note cites one item and is cited by one.
    paired = counted(['link_kind', 'link_items'])
    assert paired[('cites', '2-4')] == 2 and paired[('none', '0')] == kinds[('none',)]


def test_a_link_owner_split_counts_records_by_the_text_their_links_are_written_in(served, noted):
    def owners(where):
        return {bucket['key']['link_owner']: bucket['records']
                for bucket in _buckets(served, ['link_owner'], where=where)['buckets']}

    # The note's one link puts both its ends in the note bucket.
    assert owners({'id_prefix': ['mem_']})['note'] == 2
    # A replacement is written nowhere, so the memory whose one link replaced the old port is in no bucket.
    assert owners({'id_prefix': ['mem_'], 'links': [{'kind': 'replaces', 'direction': 'out'}]}) == {}
    assert owners({'id_prefix': ['doc_'], 'links': [{'direction': 'out'}]})['document'] >= 1


def test_a_kind_that_cannot_carry_a_link_split_reads_inapplicable(served, linked):
    every = {'id_prefix': ['mem_', 'imp_', 'corp_', 'doc_']}
    totals = rendered(served.stats(query={'where': every}, workspaces=['test']))['totals']
    statuses = {bucket['key']['link_status']: bucket['records']
                for bucket in _buckets(served, ['link_status'], where=every, workspaces=['test'])['buckets']}
    # Only owned memory cites; imports, passages and whole documents cannot carry a citation's status.
    assert statuses['inapplicable'] == totals['imp_'] + totals['corp_'] + totals['doc_']
    resolutions = _buckets(served, ['link_resolution'], where={'id_prefix': ['doc_']}, workspaces=['test'])
    # The guide links to the notes, which were deleted.
    assert {tuple(bucket['key'].values()): bucket['records'] for bucket in resolutions['buckets']} == {
        ('unresolved',): 1}


def test_a_status_and_a_resolution_split_cannot_describe_one_link(served):
    packet = _call(served.stats, query={'group': ['link_status', 'link_resolution']}, workspaces='all')
    assert (packet['ok'], packet['code']) == (False, 'invalid_group'), packet
    assert 'link_status splits citations and link_resolution written links' in packet['error'], packet
