"""Registered tools agree on persistent memory facts and exact repair handles."""
from __future__ import annotations

import pytest

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.citations import CitationInput
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.replies import rendered
from tests.server.test_recall_support import GUIDE, GUIDE_ID, _remember, _write
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _views(tools, identity):
    from daecore.workspace.registry import load_registry
    from tests._helpers.mcp_context import request_context

    ctx, _ = request_context(meta={'cwd': load_registry().workspaces[0].root_path})
    short = shown(identity)
    yield 'inspect', rendered(tools['inspect'](id=identity, ctx=ctx))
    for name, args in (
        ('recall', {'query': 'installer', 'workspaces': 'all', 'id_prefix': ['mem_']}),
        ('browse', {'query': {'where': {'id_prefix': ['mem_']}}, 'workspaces': 'all'}),
        ('recent_context', {}),
        ('explore_link', {'root': identity, 'workspaces': 'all'}),
    ):
        reply = rendered(tools[name](**args, ctx=ctx))
        assert reply['outcome'] in {'served', 'degraded', 'empty'}, (name, reply)
        yield name, next(item for item in reply['items'] if item['id'] == short)


def test_reused_winner_keeps_the_same_correction_after_later_activity(served):
    tools, base, store = served
    original = store.remember('The installer runs once.').record
    winner_id = _remember(store, base, 'The installer runs twice.')
    correction = supersede_record(store, original.id, CorrectionRequest(
        reason='The retry requirement changed.',
        expected_revisions=reviewed_revisions(store, original.id, winner=store.get(winner_id)),
    ), replacement=Replacement(store.get(winner_id)))
    annotate_record(store, winner_id, content='Checked the installer entry point.',
                    expected_revisions=reviewed_revisions(store, winner_id))
    summaries = []
    for name, item in _views(tools, winner_id):
        if name == 'explore_link':
            assert item.get('state', 'current') == 'current' and item['lineage_members'] == 2
            assert 'correction' not in item and item['annotations'] == {'total': 1}
            continue
        # Recall serves only current memory, so it leaves the state out.
        assert item.get('state', 'current') == 'current' and (name != 'recall' or 'state' not in item), name
        summary = item['correction']
        assert not {'resolution', 'scope'} & summary.keys(), name
        assert summary['events'][0]['correction_id'] == shown(correction['correction_id']), name
        assert summary['events'][0]['reason'] == 'The retry requirement changed.', name
        assert summary['events'][0]['replaces'] == [shown(original.id)], name
        summaries.append(summary)
    for value in summaries[1:]:
        assert value == summaries[0]


def test_the_same_saved_memories_have_the_same_returns_on_every_read(served, monkeypatch):
    from datetime import timedelta

    from daecore.status.memory_health import build_memory_health
    from daecore.time_utils import calendar, format_time, parse_time, utc_now
    from tests._helpers.name_rounds import publish_round
    from tests._helpers.recall_returns import deliver
    from tests.server.test_recall_support import WS

    tools, _, store = served
    now = utc_now().replace(microsecond=0)
    monkeypatch.setattr('daecore.time_utils.utc_now', lambda: now)
    source = store.remember('The installation guide requires two runs.', now=now - timedelta(days=7)).record
    citation = CitationInput(source.id)
    first, second = (store.remember(f'Run `{name}.py` when installing.', citations=(citation,),
                                    now=now - timedelta(days=6)).record
                     for name in ('OldInstaller', 'FallbackInstaller'))
    supersede_record(store, source.id, CorrectionRequest(reason='The guide was withdrawn.',
                     expected_revisions=reviewed_revisions(store, source.id)))
    for days, present in ((4, True), (3, False), (1, False)):
        assert publish_round(store, (now - timedelta(days=days)).timestamp(), present, workspaces=(WS,)).published
    latest = now - timedelta(hours=1)
    deliver(store, [first.id], name='counted', at=format_time(now - timedelta(days=2)))
    deliver(store, [first.id], name='low', at=format_time(latest), confident=False)

    def facts(row):
        when = row['last_returned_by_recall']
        return (parse_time(when) if when else None, row['times_returned_by_recall'], row['distinct_returns'])

    expected = {shown(first.id): (latest, 2, 1), shown(second.id): (None, 0, 0)}
    assert {shown(r.id): facts(rendered(tools['inspect'](id=r.id))) for r in (first, second)} == expected
    page = rendered(tools['browse'](query={'where': {'id_prefix': ['mem_']}, 'include': ['record_facts']},
                                    workspaces='all'))
    assert {r['id']: facts(r) for r in page['record_facts']} == expected
    health = rendered(tools['health'](include=['citations', 'code_references']))
    cli = build_memory_health(store=store)
    for block, rows, key in (('citations', 'recheck', 'memory_id'), ('code_references', 'review', 'id')):
        assert {r[key]: facts(r) for r in health[block][rows]} == expected
        assert {shown(r['id']): facts(r) for r in cli[block]['memories']} == expected

    # Statistics selects the same two memories by last-return day, the precision its date control serves.
    day = calendar().wall(latest).date().isoformat()
    for scope, times, distinct in (({'contains': 'OldInstaller', 'last_returned_by_recall': {'from': day, 'to': day}}, 2, 1),
                                   ({'contains': 'FallbackInstaller', 'times_returned_by_recall': {'max': 0}}, 0, 0)):
        for field, value in (('times_returned_by_recall', times), ('distinct_returns', distinct)):
            result = rendered(tools['fetch_stats'](query={'where': scope, 'measure': {'op': 'sum', 'of': field}},
                                                   workspaces='all'))
            assert result['totals'] == {'records': 1, 'mem_': 1}
            assert result['measure'] == {'op': 'sum', 'number': field, 'value': value, 'records': 1}


def test_correction_reads_the_winners_own_returns_for_new_and_existing_wording(served):
    from datetime import timedelta

    from daecore.time_utils import format_time, parse_time, utc_now
    from tests._helpers.recall_returns import deliver
    from tests.server.test_inspect_correction import _correct

    tools, _, store = served
    at = utc_now().replace(microsecond=0) - timedelta(hours=2)
    old, other, kept = (store.remember(text, now=at).record for text in
                        ('Use the old endpoint.', 'Use the retired endpoint.', 'Use the current endpoint.'))
    deliver(store, [old.id, other.id], name='old-wording', at=format_time(at))
    later = at + timedelta(hours=1)
    deliver(store, [kept.id], name='kept-wording', at=format_time(later), rank=20)
    for record, replacement, expected in ((old, 'Use the new endpoint.', (None, 0, 0)),
                                          (other, kept.content, (later, 1, 0))):
        updated = _correct(tools, 'replace', record.id, 'The endpoint changed.', new_content=replacement)
        view = rendered(tools['inspect'](id=updated['id']))
        when = view['last_returned_by_recall']
        assert (parse_time(when) if when else None, view['times_returned_by_recall'], view['distinct_returns']) == expected


def test_every_read_says_when_a_chain_goes_further_back(served):
    tools, base, store = served
    first = store.remember('The installer runs once.').record
    second = store.remember('The installer runs twice.').record
    last = _remember(store, base, 'The installer runs three times.')
    for target, winner in ((first.id, second.id), (second.id, last)):
        supersede_record(store, target, CorrectionRequest(
            reason='The retry requirement changed.',
            expected_revisions=reviewed_revisions(store, target, winner=store.get(winner)),
        ), replacement=Replacement(store.get(winner)))
    for name, item in _views(tools, last):
        if name == 'explore_link':
            assert item['lineage_members'] == 3 and 'correction' not in item
        else:
            assert item['correction']['older_history'] is True, name


@pytest.mark.parametrize(('now', 'status'), [('', 'gone'), ('Run the installer once.', 'changed')])
def test_known_source_problem_has_the_same_body_repair_handle_everywhere(served, now, status):
    tools, base, store = served
    memory_id = _remember(store, base, 'The installer guide requires two runs.',
                          CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    _write(base, GUIDE.replace('Run the installer twice.', now))
    supports = []
    for name, item in _views(tools, memory_id):
        if name == 'explore_link':
            assert 'support' not in item
            continue
        assert (item['support']['status'], item['support'].get('now', '')) == (status, now), name
        assert item['support']['tool'] == 'update_citations', name
        assert item['support']['memory_revision'] == item['memory_revision'], name
        supports.append(item['support'])
    assert all(value == supports[0] for value in supports)
    walked = rendered(tools['explore_link'](root=memory_id, workspaces='all'))
    assert [problem['repair'] for problem in walked['attention'] if problem['from'] == shown(memory_id)] == [supports[0]]


def test_exact_memory_keeps_its_text_when_support_index_is_unavailable(served, monkeypatch):
    from daecore.server.lifecycle import get_context

    tools, base, store = served
    identity = _remember(store, base, 'The installer support must be checked.',
                         CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))

    def unavailable():
        raise OSError('support index unavailable')

    monkeypatch.setattr(get_context(), 'inspection_index', unavailable)
    result = rendered(tools['inspect'](id=identity))
    assert result['outcome'] == 'served'
    assert result['content'] == store.get(identity).content
    assert result['support'] == {'status': 'unavailable'}


@pytest.mark.parametrize('fault', ['prefetch', 'cached'])
@pytest.mark.parametrize('document_first', [False, True])
def test_source_lookup_failure_preserves_known_memory_citation_trouble(served, monkeypatch, fault, document_first):
    from daecore.storage.index.citation_reading import IndexCitationView

    tools, base, store = served
    target = store.remember('The installer needs its original support.').record
    citations = [CitationInput(target.id), CitationInput(GUIDE_ID, target_quote='Run the installer twice.')]
    identity = _remember(store, base, 'The installer has mixed support.',
                         *(reversed(citations) if document_first else citations))
    supersede_record(store, target.id, CorrectionRequest(
        reason='The support was withdrawn.', expected_revisions=reviewed_revisions(store, target.id),
    ))
    ordinary = rendered(tools['inspect'](id=identity))
    assert ordinary['support']['status'] == 'gone'

    def unavailable(*_args, **_kwargs):
        raise OSError('Source cache unavailable.')

    monkeypatch.setattr(IndexCitationView, fault, unavailable)
    result = rendered(tools['inspect'](id=identity))
    assert result['outcome'] == 'served'
    assert result['support'] == {**ordinary['support'], 'unchecked': True}
    assert result['support']['memory_revision'] == result['memory_revision']


def test_lineage_continuation_binds_the_relationship_snapshot(served):
    from tests.server.test_inspect_pages import _family

    tools, _base, store = served
    winner, _ = _family(store, [f'Prior wording {i}' for i in range(35)])
    first = rendered(tools['inspect'](id=winner.id, include=['lineage']))
    assert not first['lineage']['complete'] and first['lineage']['relationships_shown'] == 32
    additional = store.remember('Another prior wording.').record
    supersede_record(store, additional.id, CorrectionRequest(
        reason='Another correction.',
        expected_revisions=reviewed_revisions(store, additional.id, winner=store.get(winner.id)),
    ), replacement=Replacement(store.get(winner.id)))
    second = rendered(tools['inspect'](id=winner.id, include=['lineage'], cursor=first['cursor']))
    assert second['outcome'] == 'refused' and second['error']['code'] == 'cursor_stale'


def test_lineage_continuation_survives_an_unrelated_write(served):
    from tests.server.test_inspect_pages import _family

    tools, _base, store = served
    winner, _ = _family(store, [f'Prior wording {i}' for i in range(35)])
    first = rendered(tools['inspect'](id=winner.id, include=['lineage']))
    assert not first['lineage']['complete']
    store.remember('An unrelated decision about the deploy window.')
    second = rendered(tools['inspect'](id=winner.id, include=['lineage'], cursor=first['cursor']))
    assert second['outcome'] == 'served' and second['lineage']['complete']
    assert first['lineage']['relationships_shown'] + second['lineage']['relationships_shown'] == 35


def test_lineage_continuation_refuses_a_relationship_change_elsewhere_in_the_component(served):
    from tests.server.test_inspect_pages import _family

    tools, _base, store = served
    winner, targets = _family(store, [f'Prior wording {i}' for i in range(35)])
    retired = targets[0]
    first = rendered(tools['inspect'](id=retired.id, include=['lineage']))
    assert not first['lineage']['complete']
    # The retired memory itself is unchanged; only its replacement is replaced.
    later = store.remember('A later consolidated statement.').record
    supersede_record(store, winner.id, CorrectionRequest(
        reason='A later decision.',
        expected_revisions=reviewed_revisions(store, winner.id, winner=store.get(later.id)),
    ), replacement=Replacement(store.get(later.id)))
    assert rendered(tools['inspect'](id=retired.id))['memory_revision'] == first['memory_revision']
    second = rendered(tools['inspect'](id=retired.id, include=['lineage'], cursor=first['cursor']))
    assert second['outcome'] == 'refused' and second['error']['code'] == 'cursor_stale'


def test_finished_lineage_leaves_the_bodies_cursor_bound_to_the_memory_only(served):
    from tests.server.test_inspect_pages import _family

    tools, _base, store = served
    # Lineage fits one page; these bodies need two.
    winner, targets = _family(store, [f'Prior wording {i}: ' + 'detail ' * 200 for i in range(25)])
    first = rendered(tools['inspect'](id=winner.id, include=['bodies', 'lineage']))
    assert first['lineage']['complete'] and 'cursor' in first
    store.remember('An unrelated decision about the deploy window.')
    second = rendered(tools['inspect'](id=winner.id, include=['bodies', 'lineage'], cursor=first['cursor']))
    assert second['outcome'] == 'served' and 'cursor' not in second
    assert {**first['bodies'], **second['bodies']} == {shown(record.id): record.content for record in targets}


def test_more_names_component_history_without_claiming_a_direct_relationship_count(served):
    tools, _base, store = served
    a, b, c = [store.remember(f'Installer decision {letter}.').record for letter in 'ABC']
    for before, after in ((a, b), (b, c)):
        supersede_record(store, before.id, CorrectionRequest(
            reason='A later decision.',
            expected_revisions=reviewed_revisions(store, before.id, winner=store.get(after.id)),
        ), replacement=Replacement(store.get(after.id)))
    default = rendered(tools['inspect'](id=c.id))
    assert isinstance(default['more'], list) and 'lineage' in default['more']
    assert not {'scope', 'relationships_total'} & default['correction'].keys()
    history = rendered(tools['inspect'](id=c.id, include=['lineage']))
    assert history['lineage']['relationships_total'] == 2
    assert 'lineage' not in history.get('more', [])


@pytest.mark.parametrize('change', ['annotation', 'supersession'])
def test_inspection_never_mixes_facts_from_concurrent_memory_states(served, monkeypatch, change):
    from contextvars import copy_context

    from daecore.memory.read_facts import MemoryRead

    tools, base, store = served
    identity = _remember(store, base, 'The installer has a reviewed state.')
    winner = store.remember('The installer uses a different procedure.').record if change == 'supersession' else None
    before = store.observe(identity).memory_revision
    revisions = reviewed_revisions(store, identity, winner=winner)
    writer_context = copy_context()
    read_facts = MemoryRead.facts
    changed = False

    def concurrent_annotation(reader, observation):
        nonlocal changed
        facts = read_facts(reader, observation)
        if not changed and observation.record.id == identity:
            changed = True
            if change == 'annotation':
                writer_context.run(annotate_record, store, identity,
                                   content='New evidence arrived during inspection.',
                                   expected_revisions=revisions)
            else:
                writer_context.run(supersede_record, store, identity, CorrectionRequest(
                    reason='The procedure changed during inspection.', expected_revisions=revisions,
                ), replacement=Replacement(winner))
        return facts

    monkeypatch.setattr(MemoryRead, 'facts', concurrent_annotation)
    result = rendered(tools['inspect'](id=identity))
    assert changed
    if change == 'annotation':
        assert result['outcome'] == 'served'
        assert result['memory_revision'] == before
        assert not result.get('notes')
    else:
        assert result['outcome'] == 'error'
        assert result['error']['code'] == 'inspection_unavailable'
        assert result['error']['retryable'] is True
        assert 'content' not in result

    fresh = rendered(tools['inspect'](id=identity))
    assert fresh['outcome'] == 'served'
    assert fresh['memory_revision'] != before


def test_recall_shows_a_replacement_first_date_in_the_request_calendar(served, monkeypatch):
    """Only the composed card shows this date, so the request calendar has to reach it."""
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    tools, base, store = served
    original = store.remember('The installer runs once.', now=datetime(2026, 9, 5, 3, tzinfo=UTC)).record
    winner_id = _remember(store, base, 'The installer runs twice.')
    supersede_record(store, original.id, CorrectionRequest(
        reason='The retry requirement changed.',
        expected_revisions=reviewed_revisions(store, original.id, winner=store.get(winner_id)),
    ), replacement=Replacement(store.get(winner_id)))
    reply = rendered(tools['recall'](query='installer'))
    item = next(item for item in reply['items'] if item['id'] == shown(winner_id))
    assert item['first_recorded_at'] == '2026-09-04T22:00:00-05:00'
