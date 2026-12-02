"""Recall return filters, order and cursor dependencies on the exact read routes."""
from functools import partial

import pytest
from pydantic import ValidationError

from daecore.server.reads import exact
from daecore.server.reads.bucket_listing import group_listing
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
        ('fetch_stats', {'where': where, 'group': ['recall_returns_to_client']}, True),
        ('fetch_stats', {'where': where, 'group': ['creator_model'],
                         'measure': {'op': 'sum', 'of': 'distinct_returns'}}, True),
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


def test_recall_groups_count_and_list_the_same_memories(population, monkeypatch):
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    local = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr('daecore.time_utils.calendar', lambda: local)
    pop = population
    # Ten replies listing A (the last is still in June locally), five listing B. A repeated ID adds no reply.
    for day in range(1, 11):
        at = '2026-07-01T02:00:00Z' if day == 10 else f'2026-06-{day:02}T12:00:00Z'
        deliver(pop, [pop.a, pop.a], name=f'a{day}', at=at, client='App A' if day == 1 else 'App B',
                confident=day in (1, 4))
    for day, client in enumerate(('unknown', None, 'App B', 'App B', 'App B'), 1):
        deliver(pop, [pop.b], name=f'b{day}', at=f'2026-07-{day:02}T12:00:00Z', client=client)
    where = {'id_prefix': ['mem_', 'imp_']}
    times, distinct = 'times_returned_by_recall', 'distinct_returns'
    app, month = 'recall_returns_to_client', 'last_returned_by_recall_month'
    # Only the stored MCP sentinel, not the SQL NULL on the second day, can match this day.
    unknown = {'returned_by_recall': {'client': None, 'from': '2026-07-01', 'to': '2026-07-01'}}
    listed = rendered(pop.tools['browse'](query={'where': unknown}, workspaces='all'))
    assert [item['id'] for item in listed['items']] == [pop.b]
    for groups, membership in [
        ([times, distinct], {('10+', '2-4'): {pop.a}, ('5-9', '5-9'): {pop.b}, ('0', '0'): {pop.d},
                             ('inapplicable', 'inapplicable'): {pop.e}}),
        ([app, month], {('App A', '2026-06'): {pop.a}, ('App B', '2026-06'): {pop.a},
                        ('App B', '2026-07'): {pop.b}, (None, '2026-07'): {pop.b},
                        ('none', None): {pop.d}, ('inapplicable', 'inapplicable'): {pop.e}}),
    ]:
        query = {'where': where, 'group': groups}
        stats = rendered(pop.tools['fetch_stats'](query=query, workspaces='all'))
        assert stats.get('complete', True) and stats['totals'] == {'records': 4, 'mem_': 3, 'imp_': 1}
        assert stats['groups']['overlapping'] == (app in groups)
        buckets = stats['groups']['buckets']
        assert {tuple(row['key'][g] for g in groups): row['records'] for row in buckets} == {
            key: len(ids) for key, ids in membership.items()}
        for row in buckets:
            listing, _ = group_listing(query, row['key'])
            result = rendered(pop.tools['browse'](query=listing, workspaces='all'))
            assert {item['id'] for item in result['items']} == membership[tuple(row['key'][g] for g in groups)]
        call, = stats['next']
        assert call['tool'] == 'browse'
        listed = rendered(pop.tools['browse'](**call['arguments']))
        assert {item['id'] for item in listed['items']} == membership[tuple(buckets[0]['key'][g] for g in groups)]

    # The app totals overlap. Overall the three saved values are (10,5,0) or (2,5,0).
    for field, op, overall, both in [
        (times, 'sum', 15, 15), (times, 'avg', 5, 7.5), (times, 'min', 0, 5), (times, 'max', 10, 10),
        (distinct, 'sum', 7, 7), (distinct, 'avg', 2.33, 3.5), (distinct, 'min', 0, 2), (distinct, 'max', 5, 5),
    ]:
        query = {'where': where, 'group': [app, 'id_prefix'], 'measure': {'op': op, 'of': field}}
        stats = shown_packet(pop.tools['fetch_stats'](query=query, workspaces='all'))
        assert stats['measure'] == {'op': op, 'number': field, 'value': overall, 'records': 3}
        assert stats['totals'] == {'records': 3, 'mem_': 3}
        assert {(b['key'][app], b['key']['id_prefix']): (b['records'], b['value']) for b in stats['groups']['buckets']} == {
            ('App A', 'mem_'): (1, 10 if field == times else 2), ('App B', 'mem_'): (2, both),
            (None, 'mem_'): (1, 5), ('none', 'mem_'): (1, 0)}


def test_return_buckets_preserve_the_original_conditions_and_literal_app_names(population):
    pop = population
    for i, client in enumerate(('none', 'inapplicable', 'client:none', 'App')):
        deliver(pop, [pop.a, pop.b] if i == 0 else [pop.a], name=f'reserved{i}',
                at=f'2026-06-0{i + 1}T12:00:00Z', client=client)
    app, times = 'recall_returns_to_client', 'times_returned_by_recall'
    query = {'where': {times: {'max': 4}, 'returned_by_recall': {'client': 'none'}}, 'group': [app, times]}
    stats = shown_packet(pop.tools['fetch_stats'](query=query, workspaces='all'))
    keys = {(row['key'][app], row['key'][times]) for row in stats['groups']['buckets']}
    assert keys == {('client:none', '1'), ('client:none', '2-4'), ('client:inapplicable', '2-4'),
                    ('client:client:none', '2-4'), ('App', '2-4')}
    for row in stats['groups']['buckets']:
        key = row['key']
        if key[app] != 'client:none':
            assert group_listing(query, key) is None
        else:
            listing, _ = group_listing(query, key)
            assert listing['where']['returned_by_recall'] == {'client': 'none'}
        listing, _ = group_listing({'where': {times: {'max': 3}}}, {app: key[app], times: '2-4'})
        assert listing['where'] == {'returned_by_recall': {'client': key[app].removeprefix('client:')},
                                    times: {'min': 2, 'max': 3}}
    month = 'last_returned_by_recall_month'
    filtered = {'last_returned_by_recall': {'from': '2026-06-04'}}
    listing, _ = group_listing({'where': filtered}, {month: '2026-06'})
    assert listing['where'] == {'last_returned_by_recall': {'from': '2026-06-04', 'to': '2026-06-30'}}
    original = {'returned_by_recall': {'from': '2026-06-01', 'to': '2026-06-30'}}
    assert group_listing({'where': original}, {app: 'App'}) is None
    listing, _ = group_listing({'where': original}, {app: 'App', times: '1'})
    assert listing['where'] == {times: {'min': 1, 'max': 1}, 'returned_by_recall': {
        'from': '2026-06-01', 'to': '2026-06-30', 'client': 'App'}}
    listing, _ = group_listing({'where': original}, {app: 'App', month: '2026-06'})
    assert listing['where'] == {'last_returned_by_recall': original['returned_by_recall'],
                                'returned_by_recall': {'client': 'App'}}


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
