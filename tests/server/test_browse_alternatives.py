"""Empty listings offer applicable changes without widening workspace scope."""
from datetime import UTC, datetime, timedelta
from functools import partial

import pytest

from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize(('filters', 'expected', 'absent'), [
    ({'contains': 'unseen blue heron', 'id_prefix': ['mem_']}, ('match', 'any', 'fewer', 'state'), ('archived', 'workspaces')),
    ({'contains': 'unseen', 'id_prefix': ['corp_']}, ('spelling',), ('state', 'archived', 'workspaces')),
    ({'contains': 'unseen heron', 'match': 'any', 'state': 'all'}, ('fewer',), ('"any"', '"all"', 'archived', 'workspaces')),
    pytest.param({'contains': 'as_of', 'id_prefix': ['mem_']}, ('spelling', 'state'),
                 ('"any"', 'fewer', 'archived', 'workspaces'), id='single_identifier'),
])
def test_empty_browse_suggests_only_applicable_filter_changes(served, filters, expected, absent):
    tools, _base, _store = served
    reply = rendered(tools['browse'](query={'where': filters}, workspaces='all' if 'corp_' in filters.get('id_prefix', ['corp_']) else 'current'))
    assert reply['outcome'] == 'empty', reply
    # The advice is a notice: `next` holds only calls that can be made as written.
    assert 'next' not in reply
    (hint,) = [notice['message'] for notice in reply['notices'] if notice['code'] == 'no_match']
    assert all(word in hint for word in expected), hint
    assert not any(word in hint for word in absent), hint


def test_an_empty_page_with_a_cursor_continues_before_suggesting_changed_filters(served, monkeypatch):
    from daecore.server.reads import exact
    from daecore.server.reads.exact import PageLimits

    tools, _base, store = served
    now = datetime(2026, 10, 20, tzinfo=UTC)
    target = store.remember('The as_of identifier.', now=now).record
    for index in range(4):
        store.remember(f'As of release {index}, nothing changed.', now=now + timedelta(seconds=index + 1))
    monkeypatch.setattr(exact, 'read_exact_page', partial(exact.read_exact_page,
                                                       limits=PageLimits(ordinary_confirmations=2, identifier_confirmations=2)))
    filters = {'id_prefix': ['mem_'], 'contains': 'as_of'}
    page = rendered(tools['browse'](query={'where': filters}))
    assert not page.get('items') and page['cursor']
    # A cursor continues the listing, so the empty page suggests no changed filters yet.
    assert 'next' not in page and all(notice['code'] != 'no_match' for notice in page.get('notices', ()))
    while page.get('cursor') and not page.get('items'):
        page = rendered(tools['browse'](query={'where': filters}, cursor=page['cursor']))
    assert [item['id'] for item in page['items']] == [shown(target.id)]


def test_an_edited_or_withdrawn_note_leaves_exact_search_at_once(served):
    from daecore.memory.annotation_writes import (
        annotate_record,
        edit_annotation,
        withdraw_annotation,
    )
    from tests._helpers.memory_revisions import reviewed_revisions

    tools, _base, store = served
    memory = store.remember('The ferry schedule.').record

    def write(action, **arguments):
        return action(store, memory.id, expected_revisions=reviewed_revisions(store, memory.id), **arguments)

    def found(word):
        reply = rendered(tools['browse'](query={'where': {'contains': word}}))
        return [(item['id'], item.get('matched_note')) for item in reply['items']]

    note = write(annotate_record, content='The winter timetable.')['note_id']
    assert found('winter') == [(shown(memory.id), note)]
    write(edit_annotation, note_id=note, content='The summer timetable.')
    assert found('winter') == [] and found('summer') == [(shown(memory.id), note)]
    write(withdraw_annotation, note_id=note)
    assert found('summer') == [] and found('ferry') == [(shown(memory.id), None)]
