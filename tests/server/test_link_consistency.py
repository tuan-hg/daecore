"""Independent expectations for links shared by walks, filters and counts."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import replace

import pytest

from daecore.documents.identity import document_id
from daecore.memory import index_projection
from daecore.memory.annotation_writes import annotate_record
from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, runtime_identity
from daecore.memory.correction import merge_records, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.succession import UNAVAILABLE_SUCCESSION
from daecore.server.lifecycle import get_context
from daecore.server.reads.links import reader_access, recall_support
from daecore.storage.index import connections
from daecore.storage.index.document_writers import delete_document
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.replies import rendered
from tests.server._link_fixture import OTHER, TEXTS, WS, _project, _remember, _resolve, _write
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def read(served, tool, **arguments):
    result = served.tools[tool](**arguments)
    packet = rendered(result)
    assert not result.is_error, packet
    return packet


def correct(served, prior, winner=None, *, reason_citations=()):
    return supersede_record(served.store, prior, CorrectionRequest(
        reason='The retained evidence corrects this account.',
        reason_citations=reason_citations,
        corpus_resolver_for=lambda _entries: _resolve,
        expected_revisions=reviewed_revisions(served.store, [prior, *([winner] if winner else [])]),
    ), replacement=Replacement(served.store.get(winner)) if winner else None)


def hold(served, record_id):
    record = served.store.get(record_id)
    conn = served.store.database._connection()
    payload = conn.execute('SELECT payload FROM records WHERE id=?', (record_id,)).fetchone()[0]
    assert create_hold(conn, record_id=record_id, raw_payload=payload,
                       failure=PayloadFailure('payload_schema_invalid', record.schema_version),
                       current_runtime_identity=runtime_identity())
    conn.commit()


@pytest.fixture
def event_chain(served):
    """A valid retained history whose optional surviving routes were cleared."""
    ids = [_remember(served, text) for text in ('Port one is active.', 'Port two is active.', 'Port three is active.')]
    corrections = [correct(served, prior, winner) for prior, winner in zip(ids[:-1], ids[1:], strict=True)]
    set_exact_record_state(served.store, [
        replace(served.store.get(record_id), superseded_by=None, succession=UNAVAILABLE_SUCCESSION)
        for record_id in ids[:-1]
    ])
    # The independently expected two decisions survive; this is not a corrupt
    # fixture or an attempt to invent a successor route from its events.
    inspected = read(served, 'inspect', id=ids[-1], include=['lineage'])
    assert {event['correction_id'] for event in inspected['lineage']['events']} == {
        shown(correction['correction_id']) for correction in corrections
    }
    assert all(served.store.get(record_id).superseded_by is None for record_id in ids)
    assert set(served.store.database.replacement_component(ids[0])) == set(ids)
    return ids


@pytest.mark.parametrize('root_index,direction', [(0, 'in'), (2, 'out')])
def test_a_walk_reaches_the_event_only_chain_from_either_end(served, event_chain, root_index, direction):
    packet = read(served, 'explore_link', root=event_chain[root_index], direction=direction,
                  max_depth=3, workspaces='all')
    assert {item['id'] for item in packet['items']} == {shown(record_id) for record_id in event_chain}
    inspected = read(served, 'inspect', id=event_chain[0])
    assert inspected['correction']['replaced_by'] == shown(event_chain[1])
    assert 'current_id' not in inspected['correction']
    assert served.store.get(event_chain[0]).superseded_by is None


def test_the_replacement_filter_finds_event_only_relationships(served, event_chain):
    packet = read(served, 'browse', query={'where': {'state': 'retired', 'links': [{'kind': 'replaces', 'direction': 'in'}]}},
                  workspaces='all')
    assert {item['id'] for item in packet.get('items', [])} == {shown(record_id) for record_id in event_chain[:-1]}


def test_a_held_merge_winner_does_not_connect_its_other_members(served):
    first, second, winner = [_remember(served, text) for text in (
        'The first fragment.', 'The second fragment.', 'The merged account.',
    )]
    merge_records(served.store, [first, second], CorrectionRequest(
        reason='These fragments describe one result.',
        expected_revisions=reviewed_revisions(served.store, [first, second, winner]),
    ), replacement=Replacement(served.store.get(winner)))
    hold(served, winner)
    assert served.store.database.replacement_component(first) == (first,)
    assert served.store.database.replacement_component(second) == (second,)
    packet = read(served, 'explore_link', root=first, max_depth=3, workspaces='all')
    assert {item['id'] for item in packet['items']} == {shown(first)}
    assert packet['items'][0].get('lineage_members', 1) == 1
    assert shown(winner) not in str(packet)


def test_a_moved_citation_counts_in_exactly_one_condition(served):
    _remember(served, 'The moving file is supporting evidence.', (WS, 'docs/moving.md'))
    with closing(connections.open_db(served.base)) as conn:
        delete_document(conn, WS, 'docs/moving.md')
        _write(conn, WS, 'docs/archive/moving.md', TEXTS[(WS, 'docs/moving.md')])
        conn.commit()
    packet = read(served, 'fetch_stats', query={'where': {'id_prefix': ['mem_']}, 'reports': ['links']}, workspaces='all')
    statuses = packet['links']['citations']
    assert statuses['moved'] == 1
    assert sum(statuses.values()) == 1, statuses


def test_a_held_citation_target_is_unresolved_in_health_as_in_statistics(served):
    target = _remember(served, 'The original evidence.')
    _remember(served, 'This assertion depends on that evidence.', target)
    hold(served, target)
    statistics = read(served, 'fetch_stats', query={'where': {'id_prefix': ['mem_']}, 'reports': ['links']}, workspaces='all')
    assert statistics['links']['citations']['unresolved'] == 1
    health = read(served, 'health')
    assert health['citations'].get('unresolved') == 1, health['citations']


@pytest.mark.parametrize('surface', ['browse', 'fetch_stats'])
def test_a_correction_reason_is_counted_as_a_citation(served, surface):
    prior = _remember(served, 'The earlier installation account.')
    winner = _remember(served, 'The revised installation account.')
    correct(served, prior, winner, reason_citations=(CitationInput(document_id(WS, 'docs/guide.md')),))
    if surface == 'browse':
        packet = read(served, surface, query={'where': {'links': [{'kind': 'cites', 'direction': 'out'}]}},
                      workspaces='all')
        assert {item['id'] for item in packet.get('items', [])} == {shown(winner)}
    else:
        packet = read(served, surface, query={'where': {'id_prefix': ['mem_']}, 'reports': ['citations']},
                      workspaces='all')
        assert packet['citations']['cited'] == 1, packet['citations']


def test_body_citation_coverage_counts_the_records_its_filter_lists(served):
    source = _remember(served, 'The guide supports this body.', (WS, 'docs/guide.md'))
    _remember(served, 'This body carries no citation.')
    counted = read(served, 'fetch_stats', query={'where': {'id_prefix': ['mem_']}, 'reports': ['citations']}, workspaces='all')
    listed = read(served, 'browse', query={'where': {'links': [{'kind': 'cites', 'direction': 'out'}]}},
                  workspaces='all')
    assert {item['id'] for item in listed['items']} == {shown(source)}
    assert counted['citations'] == {'cited': 1, 'population': 2}


def test_health_counts_reason_evidence_without_offering_a_body_citation_repair(served):
    evidence = _remember(served, 'The evidence used by the correction.')
    prior = _remember(served, 'The old account supported by an earlier decision.')
    winner = _remember(served, 'The corrected account supported by retained evidence.')
    correct(served, prior, winner, reason_citations=(CitationInput(evidence),))
    before = read(served, 'health')['citations']
    assert before['current'] == 1 and before['checked'] == 1
    correct(served, evidence)
    after = read(served, 'health')['citations']
    assert after['gone'] == 1 and after['needs_rechecking'] == 1
    assert not after.get('recheck')
    listed = read(served, 'browse', query={'where': {'links': [{'kind': 'cites', 'status': ['gone']}]}}, workspaces='all')
    assert {item['id'] for item in listed['items']} == {shown(winner)}
@pytest.mark.parametrize('absent', [False, True])
def test_positive_and_absent_filters_agree_that_an_unindexed_path_is_not_a_held_link(served, absent):
    record_id = _remember(served, 'The implementation lives in `src/missing.py`.')
    packet = read(served, 'browse', query={'where': {'links': [{'kind': 'points_to', 'absent': absent}]}}, workspaces='all')
    assert {item['id'] for item in packet.get('items', [])} == ({shown(record_id)} if absent else set())


def test_a_retired_mention_remains_reachable_without_the_history_flag(served):
    target = _remember(served, 'The historical account.')
    source = _remember(served, f'This wording discusses {target}.')
    correct(served, target)
    packet = read(served, 'explore_link', root=source, direction='out', workspaces='all')
    assert {item['id'] for item in packet['items']} == {shown(source), shown(target)}


def test_a_retired_root_reads_its_own_written_links_without_index_projection(served):
    source = _remember(served, 'Read [the guide](docs/guide.md).')
    correct(served, source)
    with closing(connections.open_db(served.base)) as conn:
        index_projection.remove_record(conn, source)
        conn.commit()
    packet = read(served, 'explore_link', root=source, max_depth=1,
                  direction='out', workspaces='all')
    assert {item['id'] for item in packet['items']} == {shown(source), shown(document_id(WS, 'docs/guide.md'))}


def test_retired_memories_keep_their_citation_population(served):
    source = _remember(served, 'The historical guide is still cited here.', (WS, 'docs/guide.md'))
    correct(served, source)
    packet = read(served, 'fetch_stats', query={'where': {'state': 'retired'}, 'reports': ['citations']}, workspaces='all')
    assert packet['totals']['records'] == 1
    assert packet['citations']['population'] == 1, packet['citations']
    assert packet['citations']['cited'] == 1, packet['citations']


@pytest.mark.parametrize('dimension', ['lifecycle', 'tier'])
def test_retired_memories_have_no_live_lifecycle_or_tier_bucket(served, dimension):
    source = _remember(served, 'This retained wording is no longer current.')
    correct(served, source)
    packet = read(served, 'fetch_stats', query={'where': {'state': 'retired'}, 'group': [dimension]}, workspaces='all')
    assert packet['groups']['buckets'] == [{'key': {dimension: 'inapplicable'}, 'records': 1}]


@pytest.mark.parametrize('dimension', ['lifecycle', 'tier'])
def test_a_lifecycle_or_tier_filter_lists_what_its_bucket_counted_in_any_state(served, dimension):
    _remember(served, 'This wording stays current.')
    correct(served, _remember(served, 'This wording is retired while its deadlines stay stored.'))
    everything = {'state': 'all', 'id_prefix': ['mem_']}
    buckets = read(served, 'fetch_stats', query={'where': everything, 'group': [dimension]}, workspaces='all')['groups']['buckets']
    counted = {bucket['key'][dimension]: bucket['records'] for bucket in buckets}
    assert counted.pop('inapplicable') == 1 and sum(counted.values()) == 1, buckets
    for value, records in counted.items():
        listed = read(served, 'browse', query={'where': {**everything, dimension: value}, 'include': ['totals']}, workspaces='all')
        assert listed['totals']['records'] == records == len(listed['items']), (value, listed['totals'])


def test_a_memory_only_link_report_names_the_index_revision_it_read(served):
    _remember(served, 'Read [the guide](docs/guide.md).')
    packet = read(served, 'fetch_stats', query={'where': {'id_prefix': ['mem_']}, 'reports': ['links', 'snapshot']}, workspaces='all')
    assert packet['snapshot'].get('index_revision') is not None, packet['snapshot']


def test_a_completed_walk_keeps_links_between_items_it_already_reached(served):
    paths = ('docs/a.md', 'docs/b.md', 'docs/c.md')
    with closing(connections.open_db(served.base)) as conn:
        for path, body in zip(paths, (
            'Root. [B](b.md) and [C](c.md).', 'Branch. [C](c.md).', 'Return. [A](a.md).',
        ), strict=True):
            _write(conn, WS, path, body)
        conn.commit()
    a, b, c = [shown(document_id(WS, path)) for path in paths]
    packet = read(served, 'explore_link', root=paths[0], direction='out', max_depth=2, workspaces='all')
    assert {item['id'] for item in packet['items']} == {a, b, c}
    links = Counter(tuple(edge[:3]) for edge in packet['links'])
    assert links == Counter({(a, 'points_to', b): 1, (a, 'points_to', c): 1,
                             (b, 'points_to', c): 1, (c, 'points_to', a): 1})


def test_two_owners_linking_to_one_target_keep_both_relationships(served):
    source = _remember(served, 'Body: [guide](docs/guide.md).')
    annotate_record(served.store, source, content='Note: [guide](docs/guide.md).',
                    expected_revisions=reviewed_revisions(served.store, source))
    _project(served, source)
    packet = read(served, 'explore_link', root=source, max_depth=1, direction='out', workspaces='all')
    links = Counter(tuple(edge[:3]) for edge in packet['links'])
    assert links == Counter({(shown(source), 'points_to', shown(document_id(WS, 'docs/guide.md'))): 2})
    assert packet['counts'] == {'points_to': {'out': 2}}


def test_a_citation_outside_the_selected_workspace_is_unresolved_in_browse_support(served):
    source = _remember(served, 'Other workspace evidence supports this claim.', (OTHER, 'docs/other.md'))
    packet = read(served, 'browse', query={'where': {'id_prefix': ['mem_']}}, workspaces=['test'])
    item, = packet['items']
    assert item['id'] == shown(source)
    assert item.get('support', {}).get('status') == 'unresolved', item


def test_a_retired_root_needs_no_history_opt_in(served):
    source = _remember(served, 'The retained former account.')
    correct(served, source)
    packet = read(served, 'explore_link', root=source, workspaces='all')
    assert {item['id'] for item in packet['items']} == {shown(source)}


def test_fresh_walk_judgments_do_not_relabel_an_unjudged_cached_citation(served):
    source = served.store.remember('This unprojected claim cites the guide.',
        citations=(CitationInput(document_id(WS, 'docs/guide.md')),), corpus_resolver=_resolve,
    ).record.id
    before = read(served, 'fetch_stats', query={'where': {'id_prefix': ['mem_']}, 'reports': ['links']}, workspaces='all')
    assert before['links']['citations']['pending'] == 1
    walked = read(served, 'explore_link', root=source, max_depth=1, direction='out', workspaces='all')
    citations = [edge for edge in walked['links'] if edge[1] == 'cites']
    assert len(citations) == 1 and (len(citations[0]) == 3 or 'status' not in citations[0][3])
    after = read(served, 'fetch_stats', query={'where': {'id_prefix': ['mem_']}, 'reports': ['links']}, workspaces='all')
    assert after['links']['citations'] == before['links']['citations']


@pytest.mark.parametrize('case', ['unindexed_path', 'retired_mention', 'reason_citation', 'moved_reason', 'stale_citation'])
def test_recall_hints_describe_the_same_relationships_as_filters(served, case):
    expected = {'mentions': 'out'}
    if case == 'unindexed_path':
        source = _remember(served, 'The code lives in `src/unindexed.py`.')
        expected = {}
    elif case in ('reason_citation', 'moved_reason'):
        prior = _remember(served, 'The earlier reason-only account.')
        source = _remember(served, 'The current reason-only account.')
        correct(served, prior, source, reason_citations=(CitationInput(document_id(WS, 'docs/guide.md')),))
        if case == 'moved_reason':
            with closing(connections.open_db(served.base)) as conn:
                _write(conn, WS, 'docs/new-guide.md', TEXTS[(WS, 'docs/guide.md')])
                delete_document(conn, WS, 'docs/guide.md')
                conn.commit()
        expected = {'cites': 'out'}
    else:
        target = _remember(served, 'The target is retained as history.')
        source = (_remember(served, f'This text discusses {target}.') if case == 'retired_mention'
                  else _remember(served, 'This claim depended on the old target.', target))
        correct(served, target)
        if case == 'stale_citation':
            expected = {'cites': 'out'}
    access, _notices = reader_access('all', cwd=None)
    _flags, hints = recall_support([source], searcher=get_context().searcher(allow_build=False),
                                   get_store=lambda: served.store, access=access)
    assert hints.get(source, {}) == expected
