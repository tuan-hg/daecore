"""A count's listing keeps every condition the count applied, or there is none.

A listing writes a group's value into browse conditions. Where the count already
sets that condition, only a value that can narrow it may be written; anything
else would list records the count left out, so the group gets no listing.
"""
from __future__ import annotations

import pytest

from daecore.server.reads.bucket_listing import NARROWED, count_next, group_listing


def _where(query, key):
    found = group_listing(query, key)
    return None if found is None else found[0]['where']


@pytest.mark.parametrize('where, key', [
    # A size condition and a size group: one condition cannot hold both ranges.
    ({'size': {'min': 400}}, {'size': '<500'}),
    ({'lineage_members': '3-4'}, {'lineage_members': '2'}),
    # Rolling windows overlap, so a record is in several; one condition holds one window.
    ({'recorded_within': 'past_week'}, {'recorded_within': 'past_month'}),
    ({'recorded_within': 'past_week'}, {'recorded_within': 'past_month', 'week': '2026-11-16'}),
    # A record saved in two workspaces, or naming two files, is in each one's group.
    ({'origin_workspace': 'alpha'}, {'origin_workspace': 'beta'}),
    ({'named_file': 'src/a.py'}, {'named_file': 'src/b.py'}),
    # A label condition and another label's group, or the other cut's.
    ({'label': 'decision'}, {'label': 'observation'}),
    ({'label': 'decision', 'strict': False}, {'strict_label': 'decision'}),
    # A loose label beside a strict one, and an unlabeled record, have no single label condition.
    ({}, {'label': 'decision', 'strict_label': 'observation'}),
    ({}, {'label': None}),
    # A null no condition selects.
    ({}, {'origin_workspace': None}),
    ({}, {'contributor_action': None}),
    # A value outside the states, retirements or days the count allowed is not a group of it.
    ({'retired_how': ['merged']}, {'retired_how': 'replaced'}),
    ({'recorded_from': '2026-11-20'}, {'week': '2026-11-09'}),
    ({'times_returned_by_recall': {'min': 9}}, {'times_returned_by_recall': '1'}),
    ({'last_returned_by_recall': {'to': '2026-10-31'}}, {'last_returned_by_recall_month': '2026-11'}),
    # The whole return month includes days that browse cannot select.
    ({}, {'last_returned_by_recall_month': '1601-01'}),
    # A passage whose path is literally the word for a missing field leaves no kind to list.
    ({'id_prefix': ['corp_']}, {'document': 'inapplicable'}),
])
def test_a_group_the_count_s_own_condition_cannot_hold_has_no_listing(where, key):
    assert group_listing({'where': where, 'group': list(key)}, key) is None


@pytest.mark.parametrize('where, key, expected', [
    ({'state': 'all'}, {'state': 'retired'}, {'state': 'retired'}),
    ({'retired_how': ['merged', 'replaced'], 'state': 'retired'}, {'retired_how': 'replaced'},
     {'retired_how': ['replaced'], 'state': 'retired'}),
    ({'id_prefix': ['mem_', 'corp_', 'doc_']}, {'format': 'markdown'}, {'id_prefix': ['mem_', 'corp_', 'doc_'],
                                                                       'format': ['markdown']}),
    ({'recorded_from': '2026-11-20', 'recorded_within': 'past_week'}, {'week': '2026-11-16'},
     {'recorded_from': '2026-11-20', 'recorded_to': '2026-11-22', 'recorded_within': 'past_week'}),
    ({'created_by': {'client': 'codex'}}, {'creator_client': 'codex-mcp-client'},
     {'created_by': {'client': 'codex-mcp-client', 'exact': True}}),
    ({'contributed_by': {'action': 'created', 'from': '2026-11-01'}}, {'contributor_client': 'codex'},
     {'contributed_by': {'action': 'created', 'from': '2026-11-01', 'client': 'codex', 'exact': True}}),
    ({'created_by': {'client': 'codex', 'exact': True}}, {'creator_client': None}, {'created_by': {'client': None}}),
    ({'scored': False}, {'label': 'decision'}, {'scored': False, 'label': 'decision', 'strict': False}),
    ({}, {'label': 'decision', 'strict_label': None}, {'label': 'decision', 'strict': False, 'scored': False}),
    ({}, {'strict_label': 'decision'}, {'label': 'decision', 'strict': True}),
    ({}, {'strict_label': None}, {'scored': False}),
    ({'id_prefix': ['mem_', 'imp_', 'corp_']}, {'source_provider': 'inapplicable'}, {'id_prefix': ['mem_', 'corp_']}),
    ({'links': [{'kind': 'cites'}]}, {'link_kind': 'none'}, {'links': [{'kind': 'cites'}, {'absent': True}]}),
    ({'last_returned_by_recall': {'from': '1601-01-04'}}, {'last_returned_by_recall_month': '1601-01'},
     {'last_returned_by_recall': {'from': '1601-01-04', 'to': '1601-01-31'}}),
])
def test_a_group_narrows_what_the_count_selected_and_keeps_the_rest(where, key, expected):
    assert _where({'where': where, 'group': list(key)}, key) == expected


def test_a_refined_link_condition_reads_the_direction_its_split_counts():
    query = {'from': 'links', 'where': {'links': [{'direction': 'both'}]}, 'group': ['link_target']}
    assert _where(query, {'link_target': 'doc_1234'}) == {'links': [{'direction': 'out', 'target': 'doc_1234'}]}
    query = {'from': 'links', 'where': {'links': [{'direction': 'both'}]}, 'group': ['link_kind']}
    assert _where(query, {'link_kind': 'cites'}) == {'links': [{'direction': 'both', 'kind': 'cites'}]}


@pytest.mark.parametrize('dimension, key, days', [
    ('week', '9999-12-27', ('9999-12-27', '9999-12-28')), ('month', '9999-12', ('9999-12-01', '9999-12-28')),
    ('year', '9999', ('9999-01-01', '9999-12-28')), ('week', '1601-01-01', ('1601-01-03', '1601-01-07')),
    ('month', '1601-01', ('1601-01-03', '1601-01-31')), ('year', '1601', ('1601-01-03', '1601-12-31')),
])
def test_a_calendar_group_at_either_end_lists_within_the_dates_a_filter_accepts(dimension, key, days):
    from daecore.time_utils import civil_date

    where = _where({'group': [dimension]}, {dimension: key})
    assert (where['recorded_from'], where['recorded_to']) == days
    assert all(civil_date(day) for day in days)


BASES = [{}, {'size': '<500'}, {'origin_workspace': 'alpha'}, {'label': 'decision'}, {'recorded_within': 'past_week'},
         {'named_file': 'src/a.py'}, {'source_provider': 'codex'}, {'times_returned_by_recall': {'max': 7}}, {'contains': 'pool'},
         {'returned_by_recall': {'client': None}}, {'dated': True}, {'scored': True}, {'strict': False, 'label': 'decision'}]
KEYS = [{'size': '<500'}, {'size': '8000+'}, {'origin_workspace': 'beta'}, {'label': 'observation'},
        {'recorded_within': 'past_month'}, {'named_file': 'src/b.py'}, {'source_provider': 'claude'},
        {'times_returned_by_recall': '5-9'}, {'recall_returns_to_client': 'codex'}, {'strict_label': 'decision'}, {'week': '2026-11-16'},
        {'creator_client': 'codex', 'state': 'current'}, {'link_kind': 'cites', 'link_items': '0'}]


@pytest.mark.parametrize('where', BASES)
@pytest.mark.parametrize('key', KEYS)
def test_a_listing_never_drops_or_changes_a_condition_it_may_not_narrow(where, key):
    listed = _where({'where': where, 'group': list(key)}, key)
    if listed is not None:
        assert {name: listed.get(name) for name in where if name not in NARROWED} == {
            name: value for name, value in where.items() if name not in NARROWED}, listed


def test_the_reason_states_every_rule_of_the_grouped_dimensions_whatever_the_example():
    # An unknown author is the only group here, and it still teaches exact for named clients.
    call = count_next({'group': ['creator_client']}, 'all', [{'key': {'creator_client': None}, 'records': 2}])
    assert call['arguments']['query'] == {'where': {'created_by': {'client': None}}}
    assert '`exact` true' in call['reason'], call
    call = count_next({'where': {'id_prefix': ['mem_']}, 'group': ['link_kind', 'link_items']}, 'all',
                      [{'key': {'link_kind': 'none', 'link_items': '0'}, 'records': 1}])
    assert '`absent` true' in call['reason'] and '`occurrences` min 1' in call['reason'], call


def test_the_example_prefers_a_group_with_a_known_author():
    buckets = [{'key': {'creator_client': None}, 'records': 5}, {'key': {'creator_client': 'codex'}, 'records': 2}]
    call = count_next({'group': ['creator_client']}, 'all', buckets)
    assert call['arguments']['query']['where']['created_by'] == {'client': 'codex', 'exact': True}


@pytest.mark.parametrize('where, measure, ordered', [
    ({}, 'size', False),  # Every kind carries a size.
    ({'id_prefix': ['mem_', 'imp_']}, 'lineage_members', False),
    ({'id_prefix': ['mem_', 'imp_']}, 'citations', True),  # Only owned memory cites.
])
def test_a_measured_count_is_ordered_only_where_some_kind_lacks_the_number(where, measure, ordered):
    query = {'where': where, 'measure': {'op': 'sum', 'of': measure}}
    call = count_next(query, 'all', [])
    assert (call is not None) is ordered
    if ordered:
        assert call['arguments']['query']['order'] == {'by': measure}


def test_a_listing_too_large_to_fit_is_left_out_and_the_count_still_serves():
    from functools import partial

    from daecore.server.packets import stats_packet

    query = {'where': {'id_prefix': ['mem_', 'imp_'], 'links': [{'kind': 'cites', 'target_in': 'x' * 100}] * 230},
             'measure': {'op': 'max', 'of': 'citations'}}
    packet = stats_packet({'complete': True, 'unit': 'records', 'totals': {'records': 0},
                           'measure': {'op': 'max', 'of': 'citations', 'value': None, 'records': 0}},
                          duration_ms=0, listing=partial(count_next, query, 'all'))
    assert packet['ok'] and 'next' not in packet, packet
    assert count_next(query, 'all', []) is not None
