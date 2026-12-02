"""Recall return filters, order and cursor dependencies on the exact read routes."""
from functools import partial

import pytest
from pydantic import ValidationError

from daecore.server.reads import exact
from tests._helpers.evidence_ids import stored
from tests._helpers.replies import rendered, shown_packet
from tests.server.test_browse_tools import population as population


def deliver(pop, ids, *, name, at, client=None, rank=1, confident=True):
    links = []
    for position, identity in enumerate(ids, rank):
        record = pop.store.get(stored(pop.store, identity))
        links.append({'memory_id': record.id, 'kind': 'owned_memory', 'final_rank': position,
                      'revision_identity': record.correction_revision_identity, 'incarnation_id': record.incarnation_id,
                      'selection_confident': confident})
    result = pop.store.record_return(response_id=f'resp_{name}', links=links,
                                     occurrence={'schema_version': 1, 'occurrence_id': f'occ_{name}',
                                                 'created_at': at, 'requester': client})
    assert result['outcome'] == 'committed'


def test_both_tools_match_one_reply_and_keep_the_all_time_facts(population):
    pop = population
    deliver(pop, [pop.a, pop.a, pop.b], name='june', at='2026-06-30T23:59:59Z', client='Codex')
    deliver(pop, [pop.a], name='july', at='2026-07-01T00:00:00Z', client='Other', confident=False)
    deliver(pop, [pop.b], name='unknown', at='2026-07-02T00:00:00Z', rank=20)
    deliver(pop, [pop.d], name='cursor', at='2026-07-02T00:00:00Z', rank=21)
    for where, expected in [
        ({'returned_by_recall': {'to': '2026-06-30', 'client': 'Other'}}, set()),
        ({'returned_by_recall': {'to': '2026-06-30', 'client': 'Codex'},
          'times_returned_by_recall': {'min': 2, 'max': 2}}, {pop.a, pop.b}),
        ({'returned_by_recall': {'client': None}}, {pop.b}),
        ({'returned_by_recall': {'from': '2026-07-01', 'to': '2026-07-01'}}, {pop.a}),
        ({'last_returned_by_recall': {'to': '2026-06-30'}}, set()),
        ({'last_returned_by_recall': {'from': '2026-07-02'}}, {pop.b}),
        ({'times_returned_by_recall': {'max': 0}}, {pop.d}),
        ({'distinct_returns': {'min': 1}}, {pop.a, pop.b}),
    ]:
        page = rendered(pop.tools['browse'](query={'where': where}, workspaces='all'))
        assert {item['id'] for item in page['items']} == expected, where
        counted = shown_packet(pop.tools['fetch_stats'](query={'where': where}, workspaces='all'))
        assert counted['complete'] and counted['totals']['records'] == len(expected), where

    page = rendered(pop.tools['browse'](query={'where': {'id_prefix': ['mem_', 'imp_']},
                                              'include': ['record_facts']}, workspaces='all'))
    rows = {row['id']: row for row in page['record_facts']}
    for identity, latest, total, distinct in ((pop.a, '2026-07-01', 2, 1), (pop.b, '2026-07-02', 2, 1),
                                               (pop.d, None, 0, 0)):
        facts = rows[identity]
        assert (facts['times_returned_by_recall'], facts['distinct_returns']) == (total, distinct)
        if latest is None:
            assert facts['last_returned_by_recall'] is None
        else:
            assert facts['last_returned_by_recall'].startswith(latest)
    assert not {'times_returned_by_recall', 'last_returned_by_recall', 'distinct_returns'} & rows.get(pop.e, {}).keys()


def test_return_orders_walk_the_whole_population_one_row_at_a_time(population, monkeypatch):
    pop = population
    monkeypatch.setattr(exact, 'read_exact_page', partial(exact.read_exact_page, limits=exact.PageLimits(1)))
    deliver(pop, [pop.a, pop.b], name='shared', at='2026-07-01T00:00:00Z')
    deliver(pop, [pop.b], name='later', at='2026-07-01T00:00:00.000001Z')
    tied = sorted([pop.a, pop.b])
    for order, expected in [
        ('last_returned_by_recall_first', [pop.b, pop.a, pop.d]),
        ({'by': 'times_returned_by_recall'}, [pop.b, pop.a, pop.d]),
        ({'by': 'times_returned_by_recall', 'desc': False}, [pop.d, pop.a, pop.b]),
        ({'by': 'distinct_returns'}, [*reversed(tied), pop.d]),
        ({'by': 'distinct_returns', 'desc': False}, [pop.d, *tied]),
    ]:
        cursor = None
        for identity in expected:
            reply = rendered(pop.tools['browse'](query={'order': order}, workspaces='all', cursor=cursor))
            assert [row['id'] for row in reply['items']] == [identity], order
            if isinstance(order, dict):
                assert isinstance(reply['items'][0][order['by']], int)
            cursor = reply.get('cursor')
        assert cursor is None, order


@pytest.mark.usefixtures('canonical_store_authority')
def test_only_lists_reading_returns_restart_after_each_delivery_change(population, monkeypatch):
    pop = population
    monkeypatch.setattr(exact, 'read_exact_page', partial(exact.read_exact_page, limits=exact.PageLimits(1)))
    monkeypatch.setattr(exact, 'fetch_stats', partial(exact.fetch_stats, limits=exact.StatsLimits(groups=1)))
    db = pop.store.database
    conn = db._connection()
    def memory_state():
        return (db.record_revision(),
                [tuple(row) for row in conn.execute('SELECT id, payload, state_revision, updated_at FROM records ORDER BY id')],
                [tuple(row) for row in conn.execute('SELECT * FROM events ORDER BY rowid')],
                [tuple(row) for row in conn.execute('SELECT * FROM durable_reference_index ORDER BY rowid')])

    deliver(pop, [pop.a], name='old', at='2026-07-01T00:00:00Z')
    initial = memory_state()
    where = {'id_prefix': ['mem_']}
    reads = [
        ('browse', {'where': where}, False),
        ('browse', {'where': where, 'include': ['record_facts']}, True),
        ('browse', {'where': {'times_returned_by_recall': {'min': 0}}}, True),
        ('browse', {'order': 'last_returned_by_recall_first'}, True),
        ('fetch_stats', {'where': where, 'group': ['creator_model']}, False),
        ('fetch_stats', {'where': {'distinct_returns': {'min': 0}}, 'group': ['creator_model']}, True),
    ]
    for change in ('new', 'backdated', 'remove'):
        first = [shown_packet(pop.tools[tool](query=query, workspaces='all')) for tool, query, _ in reads]
        if change == 'remove':
            # Remove the oldest link. The highest link ID and newest occurrence time both stand still.
            prior = conn.execute('SELECT MAX(link_id) FROM query_result_links').fetchone()[0]
            db.commit_query_result_link_removal([stored(pop.store, pop.a)])
            assert pop.store.delivered_query('occ_old') is None
            assert conn.execute('SELECT MAX(link_id) FROM query_result_links').fetchone()[0] == prior
        else:
            day = '2026-08-01' if change == 'new' else '2026-06-01'
            deliver(pop, [pop.d], name=change, at=f'{day}T00:00:00Z')
        assert memory_state() == initial
        for (tool, query, depends), page in zip(reads, first, strict=True):
            assert page['ok'] and page['cursor']
            second = shown_packet(pop.tools[tool](query=query, workspaces='all', cursor=page['cursor']))
            if depends:
                assert not second['ok'] and second['code'] == 'cursor_stale', (tool, query, change)
            else:
                assert second['ok'], (tool, query, change)
                if tool == 'browse':
                    assert second['items'][0]['id'] != page['items'][0]['id']
                else:
                    assert second['groups']['buckets'] != page['groups']['buckets']
        # Include can change. The prior page determines which state the cursor promised.
        newly_shown = rendered(pop.tools['browse'](query=reads[1][1], workspaces='all', cursor=first[0]['cursor']))
        assert 'distinct_returns' in newly_shown['record_facts'][0]
        dropped = shown_packet(pop.tools['browse'](query=reads[0][1], workspaces='all', cursor=first[1]['cursor']))
        assert dropped['code'] == 'cursor_stale'


def test_recall_refuses_each_exact_return_control():
    from daecore.agent_use.features import AgentFeatures
    from daecore.server.application import create_application

    validate = create_application(AgentFeatures(classifier_installed=False)).tool_arguments.validation
    conditions = {'returned_by_recall': {'client': 'Codex'}, 'last_returned_by_recall': {'from': '2026-10-01'},
                  'times_returned_by_recall': {'min': 1}, 'distinct_returns': {'max': 0}}
    for field, value in conditions.items():
        validate['browse']({'query': {'where': {field: value}}})
        with pytest.raises(ValidationError, match=field):
            validate['recall']({'query': 'a question', field: value})
    for order in ('last_returned_by_recall_first', {'by': 'times_returned_by_recall'}, {'by': 'distinct_returns'}):
        validate['browse']({'query': {'order': order}})
        with pytest.raises(ValidationError, match='order'):
            validate['recall']({'query': 'a question', 'order': order})
