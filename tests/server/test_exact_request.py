"""One compiler reads the request of a list and of a count, and refuses what neither takes."""
import pytest

from daecore import read_vocabulary as vocabulary
from daecore.link_contract import DEFAULT_LINK_KINDS
from daecore.memory.filtering import FilterError
from daecore.server.reads.exact import GROUP_DIMENSIONS, Request, compile_request
from daecore.server.reads.pagination import PageError


def _compile(tool, raw):
    return compile_request(tool, raw, resolve_workspace=lambda name: name)


@pytest.mark.parametrize('tool', sorted(vocabulary.REQUEST))
@pytest.mark.parametrize('raw', [None, {}, {'where': None}])
def test_a_request_that_says_nothing_selects_everything_current(tool, raw):
    request = _compile(tool, raw)
    assert request == Request(request.where)
    assert request.where.state == 'current' and request.where.id_prefix == vocabulary.RECORDS
    assert (request.order, request.group, request.include, request.reports) == ('newest_first', (), frozenset(), frozenset())


def test_each_key_reaches_the_compiled_request():
    listed = _compile('browse', {'where': {'contains': 'retry limit', 'id_prefix': ['mem_']},
                                 'order': 'oldest_first', 'include': ['totals', 'record_facts']})
    assert listed.where.query.text == 'retry limit' and listed.where.id_prefix == ('mem_',)
    assert listed.order == 'oldest_first' and listed.include == {'totals', 'record_facts'}
    counted = _compile('fetch_stats', {'where': {'state': 'all'}, 'group': ['state', 'id_prefix'],
                                       'reports': ['citations']})
    assert counted.where.state == 'all' and counted.group == ('state', 'id_prefix')
    assert counted.reports == {'citations'}


def test_a_status_or_resolution_reads_only_the_links_that_carry_it():
    """A citation has a status and a written link a resolution, so such a condition reads those links of
    the record alone, never every link of every candidate only to drop the rest."""
    links = _compile('fetch_stats', {'where': {'links': [{'status': ['moved']}, {'resolution': ['held']}, {}]}}).where.links
    assert [(condition['kinds'], condition['direction']) for condition in links] == [
        (('cites',), 'out'), (('points_to', 'mentions'), 'out'), (DEFAULT_LINK_KINDS, 'both')]


@pytest.mark.parametrize(('tool', 'raw', 'code'), [
    # A list is ordered and a count is grouped; neither takes the other's keys.
    ('browse', {'group': ['state']}, 'invalid_request'),
    ('browse', {'reports': ['links']}, 'invalid_request'),
    ('fetch_stats', {'order': 'oldest_first'}, 'invalid_request'),
    ('fetch_stats', {'include': ['totals']}, 'invalid_request'),
    ('browse', {'filters': {}}, 'invalid_request'),
    ('browse', ['where'], 'invalid_request'),
    ('browse', {'order': 'largest_first'}, 'invalid_request'),
    ('browse', {'include': ['links']}, 'invalid_request'),
    ('browse', {'include': ['totals', 'totals']}, 'invalid_request'),
    ('browse', {'include': 'totals'}, 'invalid_request'),
    ('fetch_stats', {'reports': ['totals']}, 'invalid_request'),
    ('fetch_stats', {'group': []}, 'invalid_group'),
    ('fetch_stats', {'group': 'state'}, 'invalid_group'),
    ('fetch_stats', {'group': ['colour']}, 'invalid_group'),
    ('fetch_stats', {'group': ['state', 'state']}, 'invalid_group'),
    ('fetch_stats', {'group': list(GROUP_DIMENSIONS[:vocabulary.GROUP_MAX + 1])}, 'group_cardinality'),
])
def test_a_request_outside_the_form_is_refused_with_its_code(tool, raw, code):
    with pytest.raises(PageError) as refusal:
        _compile(tool, raw)
    assert refusal.value.code == code


@pytest.mark.parametrize(('where', 'named'), [
    ({'recorded_from': 'not a day', 'id_prefix': []}, 'id_prefix'),
    ({'match': 'sideways', 'state': 'missing'}, 'state'),
    ({'named_file_match': 'clear', 'contains': 'word', 'match': 'sideways'}, 'match'),
])
def test_two_wrong_fields_are_refused_in_the_vocabulary_order(where, named):
    """The refusal names the field the vocabulary lists first, however the request was written."""
    with pytest.raises(FilterError) as refusal:
        _compile('browse', {'where': where})
    assert str(refusal.value).startswith(named)


def test_a_wrong_selection_keeps_the_filter_refusal():
    with pytest.raises(FilterError) as refusal:
        _compile('fetch_stats', {'where': {'state': 'deleted'}})
    assert refusal.value.code == 'invalid_filter' and 'current, retired, all' in str(refusal.value)


@pytest.mark.parametrize('where,reason', [
    ({'returned_by_recall': {}}, 'at least one predicate'),
    ({'last_returned_by_recall': {'client': 'Codex'}}, 'carries unknown field'),
    ({'returned_by_recall': {'from': '2026-09-02', 'to': '2026-09-01'}}, 'must not be after'),
    ({'last_returned_by_recall': {'from': '2026-02-30'}}, 'last_returned_by_recall.from:'),
    ({'distinct_returns': {'min': True}}, 'whole number'),
    ({'id_prefix': ['imp_'], 'times_returned_by_recall': {'max': 0}}, 'can hold only for mem_'),
])
def test_return_predicates_refuse_invalid_shapes_and_inapplicable_kinds(where, reason):
    with pytest.raises(FilterError, match=reason) as refusal:
        _compile('browse', {'where': where})
    assert refusal.value.code == 'invalid_filter'
