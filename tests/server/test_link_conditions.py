"""Link conditions in browse and fetch_stats: a list of independent conditions on a record's links.

Each condition selects records by links of a kind and direction, held target or not. A status, a
resolution, a target or the document a target is in describes links the record itself writes. Ranges
count the distinct held items linked that way and the links themselves. Memory and whole documents
carry links; a passage never writes one, so link conditions leave passages out.
"""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.documents.identity import document_id
from daecore.memory.records.citations import CitationInput
from daecore.storage.index import connections
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.replies import rendered
from tests.server._link_fixture import (
    QUOTES,
    TEXTS,
    WS,
    _call,
    _project,
    _remember,
)
from tests.server._link_fixture import (
    graph as graph,
)
from tests.server._link_fixture import (
    served as served,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

GUIDE = document_id(WS, 'docs/guide.md')


def _ids(served, where, *, workspaces='all', include=()):
    packet = _call(served.browse, query={'where': where, 'include': list(include)}, workspaces=workspaces)
    assert packet['ok'], packet
    return packet


def _memories(served, links, *, workspaces='all'):
    packet = _ids(served, {'links': links}, workspaces=workspaces)
    return {stored(served.store, item['id']) for item in packet['items']}


def _guide_passage(served) -> str:
    with closing(connections.open_db(served.base)) as conn:
        return str(conn.execute("SELECT id FROM chunks WHERE source_path = 'docs/guide.md' "
                                'AND memory_id IS NULL').fetchone()[0])


@pytest.fixture
def linked(served, graph):
    """The graph, plus a memory citing the guide's passage and one citing a memory that cites the guide."""
    passage = _guide_passage(served)
    text = TEXTS[(WS, 'docs/guide.md')]
    record = served.store.remember(
        'The guide passage says to run it twice.',
        citations=(CitationInput(passage, target_quote=QUOTES['docs/guide.md']),),
        corpus_resolver=lambda reference: document_target(reference, text, scope=WS, path='docs/guide.md',
                                                          near=QUOTES['docs/guide.md']),
    ).record.id
    _project(served, record)
    graph.passage_citer = record
    graph.chain = _remember(served, 'The installer note stands.', graph.current)
    graph.second_citer = _remember(served, 'The plain note stands again.', graph.plain)
    graph.passage = passage
    return graph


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
    mixed = _ids(served, {'id_prefix': ['corp_', 'doc_'], 'links': [{'direction': 'in'}]}, workspaces=['test'])
    assert mixed['population']['id_prefix'] == ['doc_']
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
    [],
])
def test_conditions_without_a_meaning_are_refused(served, links):
    packet = _call(served.browse, query={'where': {'links': links}}, workspaces='all')
    assert (packet['ok'], packet['code']) == (False, 'invalid_filter'), packet


def test_a_link_condition_on_passages_alone_is_refused(served):
    packet = _call(served.browse, query={'where': {'id_prefix': ['corp_'], 'links': [{'direction': 'in'}]}},
                   workspaces='all')
    assert (packet['ok'], packet['code']) == (False, 'invalid_filter'), packet
