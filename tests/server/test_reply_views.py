"""MCP views disclose retained detail without changing the shared read or envelope."""
from __future__ import annotations

import copy
import json
from datetime import UTC, datetime

import pytest

from daecore.classifier.inputs import input_digest
from daecore.memory import evidence_inspection
from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
from daecore.memory.records.annotations import build_note_entry
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citations import CitationTarget, build_citation_entry
from daecore.memory.records.contracts import (
    ANNOTATIONS_KEY,
    SAC_FIRST_RECORDED_KEY,
    MemoryEventType,
)
from daecore.memory.records.schema import MemoryEvent
from daecore.server.packets import (
    browse_packet,
    inspection_result,
    shortened_references,
    stats_packet,
)
from daecore.server.rendering import ReplyView, render
from daecore.server.reply_contracts import IncludeError, include_sections, validate_include
from daecore.server.reply_views import (
    InspectionExtras,
    browse_view,
    inspection_view,
    stats_view,
)
from tests._helpers.evidence_ids import corp_ref, evt_ref, imp_ref, mem_ref
from tests._helpers.inspection import CurrentInspectionStore
from tests._helpers.labels import CONTRACT, label
from tests._helpers.read_facts import correction_facts
from tests._helpers.records import make_record
from tests.retrieval.test_roles import stamp

_AT = datetime(2026, 1, 2, tzinfo=UTC)
NOTE_ID = 'note_' + 'a' * 16


def memory_packet(first_recorded=None):
    record = make_record('The stored memory, in full.', created_at=_AT, updated_at=_AT)
    if first_recorded is not None:
        record.metadata[SAC_FIRST_RECORDED_KEY] = {'corr_prior': first_recorded}
    support = make_record('support')
    citation = build_citation_entry(
        source_record=record, target=CitationTarget(support.id, support.content, {
            'incarnation_id': support.incarnation_id, 'content_revision': support.correction_revision_identity,
        }), source_quote=None, target_quote='support', now=_AT,
    )
    record.citations = [citation]
    note = build_note_entry(note_id=NOTE_ID, content='Exact note.', at=_AT, author=MemoryAuthor(client='Claude Code', model=None))
    record.metadata[ANNOTATIONS_KEY] = [note]
    record.metadata['custom'] = {'null': None, 'empty': []}
    events = [MemoryEvent(record.id, MemoryEventType.CREATED, created_at=_AT,
                         metadata={'client': 'Codex', 'model': 'model-a'})]
    events.append(MemoryEvent(record.id, MemoryEventType.REAFFIRMED, created_at=_AT,
                              metadata={'client': 'Claude Code', 'model': None, 'session': None}))
    store = CurrentInspectionStore(
        record, events=events,
        label_reader=lambda digests, *, contract: {input_digest(record.content): label('decision', posteriors=stamp(decision=1)['facet_posteriors'])},
    )
    with pytest.MonkeyPatch.context() as patch:
        # One event per page, so the second one needs a continuation.
        patch.setattr(evidence_inspection, '_EVENTS_PAGE_DEFAULT', 1)
        patch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
        produced = inspect_evidence(record.id, store=store, options=InspectionOptions(now=_AT, classifier_installed=True))
    payload = {'kind': 'evidence_inspection',
               'lane': 'owned_memory',
               'record': produced['record'],
               'annotations': produced['annotations'],
               'events': produced['events'],
               'created_by': produced['created_by'],
               'lifecycle': {'effective_tier': 'short', 'attention': 'active', 'credited_deliveries': 0},
               'read_facts': {'current': True, 'corrected': True,
                              'correction': correction_facts(record.id, [mem_ref('prior')], 'Fixed', at=_AT.isoformat())},
               'lineage': {**correction_facts(record.id, [mem_ref('prior')], 'Fixed', at=_AT.isoformat()),
                           'scope': 'component'},
               'delivered_queries': {'total': 0, 'returned': 0, 'truncated': False, 'rows': []},
               'expanded_bodies': {mem_ref('prior'): 'Earlier exact body.'},
               'other_wording': True}
    packet = inspection_result(outcome='served', duration_ms=1, inspection=payload).packet
    packet['notices'] = [{'code': 'test_notice', 'message': 'A meaningful notice.'}]
    return packet


def passage_packet():
    return inspection_result(outcome='served', duration_ms=1, inspection={
        'kind': 'evidence_inspection',
        'lane': 'source_projection',
        'occurrence': {'id': corp_ref('passage'), 'content': 'Title\nHeading\nThe whole passage.',
                       'source_path': 'docs/a.md', 'section_path': 'Heading', 'workspace_root': 'C:/work',
                       'date': '2026-01-01', 'corpus_date': '2025-12-31',
                       'recorded_at': '2026-01-01', 'time_basis': 'dated_in_document',
                       'corpus_date_basis': 'last_committed',
                       'created_at': '2026-03-01T00:00:00+00:00', 'updated_at': _AT.isoformat(),
                       'workspace_id': 'ws-a', 'origin': 'authored', 'governance': 'source',
                       'corpus_state': 'live', 'passage_ordinal': 0, 'passage_count': 1,
                       'title': 'Title', 'source': 'docs', 'identities': {'passage_content_hash': 'a' * 64},
                       **stamp(trap=1)},
        'context': {'siblings': [{'id': corp_ref('neighbor'), 'content': 'Nearby.'}]},
        'lifecycle': None, 'lineage': None, 'delivered_queries': None,
        'source_note': 'Old source explanation', 'lineage_note': 'No history',
    }).packet


def test_memory_default_is_closed_and_preserves_action_pointers():
    packet = memory_packet()
    before = copy.deepcopy(packet)
    result = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
    assert set(result) == {
        'tool', 'ok', 'outcome', 'duration_ms', 'notices', 'id', 'content', 'created_by', 'created_at',
        'memory_revision', 'recorded_at', 'time_basis',
        'tier', 'lifecycle', 'roles', 'citations', 'notes', 'current', 'correction', 'corrected', 'more',
    }
    assert result['content'] == 'The stored memory, in full.'
    # The first creation event's author; the later reaffirmation's is not the creator.
    assert result['created_by'] == {'client': 'Codex', 'model': 'model-a'}
    assert result['roles'] == ['decision']
    assert result['tier'] == 'short' and result['lifecycle'] == 'active'
    assert result['corrected'] is True and result['correction']['events'][0]['replaces'] == [mem_ref('prior')]
    note = result['notes'][0]
    # Named as annotate_memory takes it, so an edit copies it as shown.
    assert note['note_id'] == NOTE_ID
    assert note['written_by'] == {'client': 'Claude Code'} and note['content'] == 'Exact note.'
    assert 'created_by' not in note
    assert 'target_binding' not in result['citations'][0] and 'source_quote' not in result['citations'][0]
    assert result['citations'][0]['target_span'] == [0, 7]
    assert result['citations'][0]['at'] and note['at']
    for key in ('tool', 'ok', 'outcome', 'duration_ms', 'notices'):
        assert result[key] == packet[key]
    assert packet == before


def test_inspect_shows_when_the_claim_was_first_recorded_only_when_earlier():
    carried = inspection_view(memory_packet(first_recorded='2025-07-16T15:52:57.535642Z'), include=frozenset(),
                              extras=InspectionExtras())
    assert carried['first_recorded_at'] == '2025-07-16T15:52:57Z'
    assert carried['created_at'] == _AT.isoformat().replace('+00:00', 'Z')
    own = inspection_view(memory_packet(), include=frozenset(), extras=InspectionExtras())
    assert 'first_recorded_at' not in own
    # An earlier claim within the same second would show the creation time twice.
    within = inspection_view(memory_packet(first_recorded='2025-12-31T23:59:59.500000Z'), include=frozenset(),
                             extras=InspectionExtras())
    assert within['first_recorded_at'] == '2025-12-31T23:59:59Z'
    same = inspection_view(memory_packet(first_recorded='2026-01-02T00:00:00.000001Z'), include=frozenset(),
                           extras=InspectionExtras())
    assert 'first_recorded_at' not in same


def test_inspect_shows_the_times_daecore_wrote_in_the_request_calendar():
    from datetime import timedelta, timezone

    from daecore.local_zone import Zone, tzinfo_zone
    from daecore.time_utils import LocalCalendar

    local = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    packet = memory_packet(first_recorded='2025-07-16T15:52:57.535642Z')
    # Updated within the second it was created, so the update time is not shown.
    packet['inspection']['record']['updated_at'] = '2026-01-02T00:00:00.400000Z'
    packet['inspection']['record']['metadata'].update({
        'authors': [{'action': 'authored', 'at': '2026-01-02T00:00:00Z'}],
        '_daecore_imported_at': '2026-01-02T00:00:00Z', '_daecore_source_written_at': '2026-01-02T00:00:00Z',
        'continuity_provenance': {'first_seen_at': '2026-01-02T00:00:00Z', 'last_seen_at': '2026-01-02T00:00:00Z'},
        '_daecore_parser_date': '2026-01-02T00:00:00Z', 'provider_updated_at': '2026-01-02T00:00:00Z'})
    before = copy.deepcopy(packet)
    view = inspection_view(packet, include=frozenset({'events', 'lineage', 'provenance'}),
                           extras=InspectionExtras(), calendar=local)
    evening = '2026-01-01T19:00:00-05:00'
    assert (view['created_at'], view['first_recorded_at']) == (evening, '2025-07-16T10:52:57-05:00')
    assert 'updated_at' not in view
    # Unless the offset changed within that second, so the two show different seconds.
    shift = datetime(2026, 1, 2, 0, 0, 0, 400000, tzinfo=UTC)
    shifting = LocalCalendar(Zone('shifting', lambda instant: timedelta(hours=-4 if instant >= shift else -5),
                                  datetime(2000, 1, 1, tzinfo=UTC), datetime(2100, 1, 1, tzinfo=UTC)))
    shifted = inspection_view(packet, include=frozenset(), extras=InspectionExtras(), calendar=shifting)
    assert (shifted['created_at'], shifted['updated_at']) == (evening, '2026-01-01T20:00:00-04:00')
    assert view['notes'][0]['at'] == view['citations'][0]['at'] == evening
    assert [row['created_at'] for row in view['events']['rows']] == [evening]
    assert view['lineage']['events'][0]['at'] == view['correction']['events'][0]['at'] == evening
    # Stored metadata shows its times locally, the date its parser read from the source included; a
    # provider's own value, stored as the provider wrote it, stays as written.
    metadata = view['provenance']['metadata']
    assert metadata[SAC_FIRST_RECORDED_KEY] == {'corr_prior': '2025-07-16T10:52:57-05:00'}
    assert (metadata['authors'][0]['at'], metadata['_daecore_imported_at'],
            metadata['_daecore_source_written_at'], *metadata['continuity_provenance'].values(),
            metadata['_daecore_parser_date']) == (evening,) * 6
    assert metadata['provider_updated_at'] == '2026-01-02T00:00:00Z'
    assert packet == before
    # A passage's dates known only to the day stay as written; a source's timestamp, stored only as its
    # UTC instant, shows locally like every other time.
    passage = inspection_view(passage_packet(), include=frozenset(), extras=InspectionExtras(), calendar=local)
    assert (passage['date'], passage['corpus_date'], passage['revision_first_seen_at']) == (
        '2026-01-01', '2025-12-31', evening)
    timed = passage_packet()
    timed['inspection']['occurrence'].update(date='2026-01-02T00:00:00Z', corpus_date='2026-01-02T00:00:00.5Z')
    timed_view = inspection_view(timed, include=frozenset(), extras=InspectionExtras(), calendar=local)
    assert (timed_view['date'], timed_view['corpus_date']) == (evening, evening)


def test_inspect_shows_the_citation_times_retained_events_keep_in_the_request_calendar():
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    packet = memory_packet()
    current = packet['inspection']['record']['citations'][0]
    support = make_record('Earlier support.')
    removed = build_citation_entry(
        source_record=make_record('The memory.'), target=CitationTarget(support.id, support.content, {
            'incarnation_id': support.incarnation_id, 'content_revision': support.correction_revision_identity,
        }), source_quote=None, target_quote='Earlier', now=datetime(2025, 12, 31, 17, tzinfo=UTC))
    # A citation since removed keeps its whole entry.
    packet['inspection']['events']['rows'] += [
        {'event_id': evt_ref('cited'), 'event_type': 'citations_changed', 'created_at': current['at'],
         'metadata': {'added': [current, removed]}},
    ]
    view = inspection_view(packet, include=frozenset({'events'}), extras=InspectionExtras(),
                           calendar=LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5)))))
    (cited,) = view['events']['rows'][1:]
    # The current citation is named by its id, as the memory shows it in full.
    noon = '2025-12-31T12:00:00-05:00'
    assert cited['metadata']['added'] == [{'edge_id': current['edge_id']}, {**removed, 'at': noon}]


@pytest.mark.parametrize('kind', ['superseded', 'canceled_correction'])
def test_inspect_localizes_correction_prior_states_without_rewriting_the_source_packet(kind):
    from copy import deepcopy
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    packet = memory_packet()
    instant = '2026-01-02T00:00:00Z'
    snapshot = {'invalid_at': instant, 'authors': [{'at': instant}],
                'first_recorded': {'created_at': instant, 'carried': {'operation': instant}},
                'provenance': {'producer_history': [{'ts': instant}]}}
    metadata = {'snapshot': deepcopy(snapshot), 'operation': {'winner_before': deepcopy(snapshot)},
                'state_after': {'invalid_at': instant}}
    if kind == 'canceled_correction':
        metadata['canceled_at'] = instant
    packet['inspection']['events']['rows'] = [
        {'event_id': evt_ref('reopened'), 'event_type': kind, 'created_at': instant, 'metadata': metadata},
    ]
    before = deepcopy(packet)

    view = inspection_view(packet, include=frozenset({'events'}), extras=InspectionExtras(),
                           calendar=LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5)))))

    shown = view['events']['rows'][0]['metadata']
    expected = '2026-01-01T19:00:00-05:00'
    if kind == 'canceled_correction':
        assert shown['canceled_at'] == expected
    assert shown['state_after']['invalid_at'] == expected
    for state in (shown['snapshot'], shown['operation']['winner_before']):
        assert state['invalid_at'] == state['authors'][0]['at'] == expected
        assert state['first_recorded']['created_at'] == state['first_recorded']['carried']['operation'] == expected
        assert state['provenance']['producer_history'][0]['ts'] == expected
    assert packet == before


@pytest.mark.parametrize('factory', [memory_packet, passage_packet])
def test_more_names_only_sections_that_can_be_requested(factory):
    packet = factory()
    payload = packet['inspection']
    reference = (payload.get('record') or payload['occurrence'])['id']
    before = copy.deepcopy(packet)
    hidden = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
    full = inspection_view(packet, include=frozenset(include_sections('inspect', reference)), extras=InspectionExtras())
    assert 'more' not in full
    assert isinstance(hidden['more'], list)
    for section in hidden['more']:
        assert section not in hidden
        assert section in full
    assert full['scores']['facet_posteriors']
    assert packet == before


def test_hidden_events_never_expose_a_continuation_and_inclusion_keeps_the_page():
    packet = memory_packet()
    hidden = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
    shown = inspection_view(packet, include=frozenset({'events'}), extras=InspectionExtras())
    assert 'events' in hidden['more'] and 'events' not in hidden
    assert shown['events']['total'] == 2 and shown['events']['returned'] == 1
    assert shown['events']['continuation'] == packet['inspection']['events']['continuation']
    assert 'schema_version' not in shown['events']['rows'][0]


def test_bodies_are_disclosed_without_loading_them_and_empty_sections_stay_empty():
    packet = memory_packet()
    del packet['inspection']['expanded_bodies']
    result = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
    assert 'bodies' in result['more']
    packet['inspection']['lineage'] = None
    packet['inspection']['other_wording'] = False
    del packet['inspection']['read_facts']['correction']
    packet['inspection']['events'] = {'total': 0, 'returned': 0, 'continuation': None, 'rows': []}
    result = inspection_view(packet, include=frozenset({'events'}), extras=InspectionExtras())
    assert 'bodies' not in result['more']
    assert result['events'] == packet['inspection']['events']


@pytest.mark.parametrize('expanded', [False, True])
@pytest.mark.parametrize('successor_exists', [False, True])
@pytest.mark.usefixtures('canonical_store_authority')
def test_body_availability_uses_the_producers_resolved_lineage(expanded, successor_exists, tmp_path):
    from contextlib import closing

    from daecore.memory.records.succession import SuccessionEndpoint
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.memory_store import store_config
    from tests._helpers.records import commit_test_records

    successor = make_record('successor exact text', created_at=_AT, updated_at=_AT)
    with closing(MemoryStore(store_config(tmp_path))) as store:
        record = store.remember('retired exact text', now=_AT).record
        if successor_exists:
            commit_test_records(store.database, [successor])
        record.invalid_at, record.superseded_by = _AT, successor.id
        record.succession = SuccessionEndpoint('successor', successor.id, successor.incarnation_id)
        set_exact_record_state(store, [record])
        payload = inspect_evidence(record.id, store=store, options=InspectionOptions(include_bodies=expanded, now=_AT, classifier_installed=False))
    packet = inspection_result(outcome='served', duration_ms=0, inspection=payload).packet
    hidden = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
    assert ('bodies' in hidden.get('more', [])) is successor_exists
    if expanded:
        shown = inspection_view(packet, include=frozenset({'bodies'}), extras=InspectionExtras())
        assert shown['bodies'] == ({successor.id: successor.content} if successor_exists else {})


def test_unknown_and_retired_memory_facts_survive():
    packet = memory_packet()
    record = packet['inspection']['record']
    record.update(classifier_version='older', classification='pending', current=False, invalid_at=_AT.isoformat(),
                  updated_at='2026-02-02', linked_memory_ids=[mem_ref('linked')])
    packet['inspection']['read_facts']['current'] = False
    packet['inspection']['read_facts']['correction']['replaced_by'] = mem_ref('next')
    # No creation event was retained, so nobody is named as the creator.
    del packet['inspection']['created_by']
    result = inspection_view(packet, include=frozenset(), extras=InspectionExtras(origin_workspaces=('alpha', 'beta')))
    assert result['roles'] is None and result['classification'] == 'pending'
    assert result['current'] is False and result['invalid_at'] == '2026-01-02T00:00:00Z'
    assert result['correction']['replaced_by'] == mem_ref('next') and result['updated_at'] == '2026-02-02'
    assert result['origin_workspaces'] == ['alpha', 'beta'] and result['linked_memory_ids'] == [mem_ref('linked')]
    assert 'created_by' not in result


def test_many_origin_workspaces_show_four_until_provenance_is_requested():
    packet = memory_packet()
    origins = ('alpha', 'beta', 'gamma', 'delta', 'epsilon')
    hidden = inspection_view(packet, include=frozenset(), extras=InspectionExtras(origin_workspaces=origins))
    assert hidden['origin_workspaces'] == ['alpha', 'beta', 'gamma', 'delta']
    assert hidden['origin_workspaces_total'] == 5
    # The item carries no call of its own; the reply's `next` offers the fuller read.
    assert 'origin_details' not in hidden
    shown = inspection_view(packet, include=frozenset({'provenance'}), extras=InspectionExtras(origin_workspaces=origins))
    assert shown['origin_workspaces'] == list(origins)
    assert 'origin_workspaces_total' not in shown


def test_a_readopted_memory_shows_its_adoption():
    packet = memory_packet()
    adoption = {'event_id': evt_ref('adopted'), 'memory_id': packet['inspection']['record']['id'],
                'at': _AT.isoformat(), 'reason': 'Still holds'}
    packet['inspection']['adoption'] = adoption
    result = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
    assert result['adoption'] == {**adoption, 'at': '2026-01-02T00:00:00Z'}


@pytest.mark.parametrize('total', [0, 1])
def test_code_references_are_offered_only_when_a_name_has_gone_missing(total):
    packet = memory_packet()
    if total:
        # The read's support warning counts the missing names whose details the section holds.
        packet['inspection']['read_facts']['support'] = {'code_references': {'missing': 1}}
    result = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
    assert ('code_references' in result['more']) is bool(total)
    assert 'code_references' not in result


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('retired', [False, True])
def test_inspect_keeps_a_correction_on_its_only_surviving_participant(tmp_path, retired):
    from contextlib import closing

    from daecore.memory.correction import supersede_record
    from daecore.memory.correction_request import CorrectionRequest, Replacement
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_revisions import reviewed_revisions
    from tests._helpers.memory_store import store_config

    with closing(MemoryStore(store_config(tmp_path))) as store:
        target, winner = [store.remember(text).record for text in ('First wording.', 'Retained corrected wording.')]
        decision = supersede_record(store, target.id, CorrectionRequest(
            reason='Fixed.', expected_revisions=reviewed_revisions(store, target.id, winner=winner)),
            replacement=Replacement(winner))
        store.database.commit_erasure({target.id: target.incarnation_id})
        if retired:
            supersede_record(store, winner.id, CorrectionRequest(
                reason='Out of date.', expected_revisions=reviewed_revisions(store, winner.id)))
        timeline = [event.event_id for event in store.subject_events_for_record(winner.id)]
        payload = inspect_evidence(winner.id, store=store, options=InspectionOptions(classifier_installed=False))
        packet = inspection_result(outcome='served', duration_ms=0, inspection=payload).packet
        result = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
        events = result['correction']['events']
        (event,) = [item for item in events if item['correction_id'] == decision['correction_id']]
        assert result['corrected'] and event['replaced_forgotten'] == 1 and event['reason'] == 'Fixed.'
        assert event['replaces'] == [] and result['correction']['relationships_total'] is None
        assert [entry.event_id for entry in store.subject_events_for_record(winner.id)] == timeline


def test_imported_view_uses_provider_without_inventing_owned_lifecycle_or_creator():
    packet = memory_packet()
    record = packet['inspection']['record']
    record.update(id=imp_ref(), origin='imported', metadata={'_daecore_source_kind': 'codex'})
    packet['inspection'].update(lane='mirrored_memory', lifecycle=None, lineage=None, delivered_queries=None,
                                 read_facts={'current': True}, created_by={'client': 'wrong'})
    result = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
    assert result['source_provider'] == 'codex'
    assert not {'created_by', 'tier', 'lifecycle', 'replaces', 'corrected'} & result.keys()


def test_passage_keeps_full_framing_roots_dates_and_zero_ordinal():
    packet = passage_packet()
    result = inspection_view(packet, include=frozenset({'occurrence', 'scores'}),
                             extras=InspectionExtras())
    assert result['content'] == packet['inspection']['occurrence']['content']
    assert result['occurrence']['workspace_root'] == 'C:/work' and 'workspace_root' not in result
    assert result['source_path'] == 'docs/a.md'
    assert result['date_basis'] == 'dated_in_document' and result['corpus_date_basis'] == 'last_committed'
    # A rebuild restarts the index's own time; only the revision's first sighting is shown.
    assert result['revision_first_seen_at'] == '2026-01-02T00:00:00Z'
    assert not {'created_at', 'updated_at', 'created_at_basis', 'updated_at_basis'} & result.keys()
    assert result['occurrence']['passage_ordinal'] == 0
    assert not {'declared_types', 'declared_by', 'content_type', 'facet_confidence'} & result['scores'].keys()
    packet['inspection']['occurrence']['workspace_root'] = None
    result = inspection_view(packet, include=frozenset(), extras=InspectionExtras())
    assert 'workspace_root' not in result and result['corpus_date_basis'] == 'last_committed'


def test_event_projection_preserves_unknown_payloads_and_names_held_citations():
    packet = memory_packet()
    unknown = {'event_type': 'future_event', 'schema_version': 900, 'metadata':
               {'id': mem_ref('opaque'), 'content': 'Uninterpreted', 'null': None, 'empty': [], 'false': False}}
    citation = packet['inspection']['record']['citations'][0]
    citation_event = {'event_type': 'citations_changed', 'schema_version': 1,
                      'metadata': {'added': [citation, {**citation, 'target_quote': 'Earlier support'}], 'removed': []}}
    packet['inspection']['events'] = {'total': 2, 'returned': 2, 'continuation': None,
                                     'rows': [unknown, citation_event]}
    before = copy.deepcopy(packet)
    result = inspection_view(packet, include=frozenset({'events'}), extras=InspectionExtras())
    rows = result['events']['rows']
    assert rows[1]['metadata']['added'][0] == {'edge_id': citation['edge_id']}
    assert rows[1]['metadata']['added'][1]['target_quote'] == 'Earlier support'
    assert shortened_references(result)['events']['rows'][0] == unknown
    assert packet == before


def test_opaque_provenance_remains_reachable():
    packet = memory_packet()
    result = inspection_view(packet, include=frozenset({'lineage', 'provenance', 'hashes'}), extras=InspectionExtras())
    assert result['provenance']['metadata']['custom'] == {'null': None, 'empty': []}
    assert result['hashes']['citations'][0]['target_binding'] == packet['inspection']['record']['citations'][0]['target_binding']


def test_provenance_leaves_out_only_what_the_same_reply_states():
    def provenance(change):
        packet = memory_packet()
        change(packet['inspection']['record'])
        return inspection_view(packet, include=frozenset({'provenance'}), extras=InspectionExtras())['provenance']

    def copies_its_metadata(record):
        record['provenance'] = {'source_path': 'notes/a.md', 'content_hash': None}
        record['metadata']['_daecore_source_path'] = 'notes/a.md'

    # A memory saved here keeps its evidence whole, whatever its metadata repeats.
    owned = provenance(copies_its_metadata)
    assert owned['provenance'] == {'source_path': 'notes/a.md', 'content_hash': None}
    assert owned['metadata']['_daecore_source_path'] == 'notes/a.md'

    # An imported memory leaves out evidence its metadata holds with the same value; an explicit unknown that
    # no stored key repeats stays.
    def imported(record):
        copies_its_metadata(record)
        record['origin'] = 'imported'

    assert provenance(imported)['provenance'] == {'content_hash': None}

    # A transfer's stored record keeps the fields `continuity` does not show, and any it shows differently.
    def transferred(record):
        seen = {'kinds': ['codex'], 'first_seen_at': '2026-01-02T00:00:00Z', 'last_seen_at': '2026-01-03T00:00:00Z'}
        record['continuity'] = {'converted': True, **seen, 'combined': 1, 'summary': 'Converted from codex.'}
        record['metadata']['continuity_provenance'] = {'schema_version': 1, **seen, 'combined': 2}

    assert provenance(transferred)['metadata']['continuity_provenance'] == {'schema_version': 1, 'combined': 2}


def test_included_occurrence_counts_and_provenance_preserve_explicit_unknowns():
    packet = passage_packet()
    packet['inspection']['occurrence'].update(passage_count=None, workspace_id=None)
    result = inspection_view(packet, include=frozenset({'occurrence'}), extras=InspectionExtras())
    assert result['occurrence']['passage_count'] is None
    assert result['occurrence']['workspace'] is None
    packet = memory_packet()
    packet['inspection']['record']['workspace_id'] = None
    result = inspection_view(packet, include=frozenset({'provenance'}), extras=InspectionExtras())
    assert result['provenance']['workspace'] is None
    # A passage names its workspace publicly by default and in its occurrence detail.
    result = inspection_view(passage_packet(), include=frozenset({'occurrence'}), extras=InspectionExtras(workspace='repo'))
    assert result['workspace'] == 'repo' and result['occurrence']['workspace'] == 'repo'
    assert 'workspace_id' not in json.dumps(result)


@pytest.mark.parametrize('tool,reference', [('inspect', mem_ref()), ('inspect', imp_ref()),
                                         ('inspect', corp_ref()), ('browse', None), ('fetch_stats', None)])
def test_include_validation_lists_the_correct_lane(tool, reference):
    allowed = include_sections(tool, reference)
    assert validate_include(tool, None, reference) == frozenset()
    assert validate_include(tool, list(allowed), reference) == frozenset(allowed)
    for bad in ('events', {}, True, ['unknown'], [allowed[0], allowed[0]], [1], [['events']], ('events',)):
        with pytest.raises(IncludeError) as error:
            validate_include(tool, bad, reference)
        assert all(name in str(error.value) for name in allowed)
    if tool == 'inspect':
        with pytest.raises(IncludeError):
            validate_include(tool, ['context' if reference.startswith(('mem_', 'imp_')) else 'lineage'], reference)


def test_stats_preserves_unknown_counts_null_buckets_and_incomplete_reason():
    source = {'complete': True, 'unit': 'records', 'totals': {'records': 1},
              'groups': {'dimensions': ['creator_model'], 'buckets': [{'key': {'creator_model': None}, 'records': 1}]},
              'attribution': {'creator_model': {'known': 0, 'unknown': None}, 'population': 1, 'note': 'explanation'},
              'classification': {'labeled': 0, 'unlabeled': 1, 'population': 1, 'unit': 'owned'},
              'citations': {'cited': 0, 'population': 1, 'unit': 'current'},
              'labels': {'strict': {}, 'unscored': 1, 'population': 1, 'unit': 'labels'},
              'links': {'counts': {}, 'population': 1, 'note': 'explanation'}, 'snapshot': {'index_revision': None},
              'population': {'id_prefix': ['mem_', 'imp_'], 'where': {'created_by': {'client': 'Codex'}}}}
    packet = stats_packet(source, duration_ms=1)
    before = copy.deepcopy(packet)
    hidden = stats_view(packet, include=frozenset(), workspace_names={})
    full = stats_view(packet, include=frozenset(include_sections('fetch_stats')), workspace_names={})
    assert 'complete' not in hidden and hidden['totals']['records'] == 1
    # The request's selection is not echoed back, even when the source carried one.
    assert 'population' not in hidden and 'population' not in full
    assert full['groups'] == source['groups']
    assert full['attribution']['creator_model'] == {'known': 0, 'unknown': None}
    assert full['snapshot']['index_revision'] is None
    assert hidden['more'] == list(include_sections('fetch_stats'))
    assert 'more' not in full
    assert packet == before
    packet.update(complete=False, reason='The count could not finish.')
    result = stats_view(packet, include=frozenset(), workspace_names={})
    assert result['complete'] is False and result['reason'] == packet['reason']


def test_a_report_with_no_records_to_measure_is_left_out_with_a_notice_naming_it():
    source = {'complete': True, 'totals': {'records': 2},
              'citations': {'cited': 0, 'population': 0}, 'classification': {'labeled': 0, 'population': 0},
              'links': {'citations': {'current': 1}, 'written': {'held': 0}, 'population': 2}}
    packet = stats_packet(source, duration_ms=1)
    assert 'citations' not in packet and 'classification' not in packet
    assert packet['links'] == source['links']
    # Nothing failed or was cut short, so the read stays served.
    assert packet['outcome'] == 'served'
    assert [(notice['code'], notice['reason']) for notice in packet['notices']] == [
        ('reports_empty', 'classification, citations')]


def test_browse_facts_count_rows_and_keep_item_order_scope_and_unknowns():
    rows = [
        {'id': mem_ref('one'), 'recorded_at': None, 'time_basis': 'recorded', 'time_precision': 'instant',
         'roles': None, 'content': 'Memory', 'shortened': False, 'workspace_id': 'ws-a', 'current': True,
         'created_by': {'client': 'Codex', 'model': None}, 'classification': 'pending', 'citations': 0},
        {'id': mem_ref('two'), 'recorded_at': '2026-01-02T08:00:00Z', 'time_basis': 'recorded',
         'time_precision': 'instant', 'roles': ['observation'], 'content': 'Retired memory', 'shortened': True,
         'workspace_id': 'ws-b', 'current': False, 'tier': 'short', 'invalid_at': '2026-01-03T09:30:00Z',
         'replaced_by': mem_ref('three')},
        {'id': corp_ref(), 'recorded_at': '2026-01-01', 'time_basis': 'dated_in_document', 'time_precision': 'day',
         'roles': None, 'content': 'Passage', 'shortened': False, 'source_path': 'a.md', 'section_path': 'Heading',
         'workspace_id': None},
    ]
    packet = browse_packet({'items': rows, 'cursor': None, 'order': 'newest_first',
                            'population': {'id_prefix': ['mem_', 'imp_', 'corp_'], 'where': {}}}, duration_ms=1)
    before = copy.deepcopy(packet)
    hidden = browse_view(packet, include=frozenset(), classifier_installed=True)
    full = browse_view(packet, include=frozenset({'record_facts'}), classifier_installed=True)
    assert hidden['more'] == ['record_facts']
    assert full['record_facts'] == [{'id': rows[0]['id'], 'classification': 'pending', 'citations': 0},
                                    {'id': rows[1]['id'], 'tier': 'short'}]
    assert len(full['record_facts']) == 2
    assert [item['id'] for item in full['items']] == [item['id'] for item in rows]
    assert full['items'][0]['roles'] is None and full['items'][0]['recorded_at'] is None
    assert full['items'][0]['created_by'] == {'client': 'Codex'}
    # The view keeps each id; the rendering names it, or not for the reply's own workspace.
    assert [item['workspace_id'] for item in full['items']] == ['ws-a', 'ws-b', None]
    shown = render(packet, ReplyView(include=frozenset({'record_facts'}), workspace=('ws-a', 'a'),
                                     workspace_names={'ws-a': 'a', 'ws-b': 'b'}))
    assert [item.get('workspace', '-') for item in shown['items']] == ['-', 'b', None]
    assert full['items'][1]['current'] is False and full['items'][1]['shortened'] is True
    # A retired revision says when it stopped being current and what replaced it.
    assert (full['items'][1]['invalid_at'], full['items'][1]['replaced_by']) == ('2026-01-03T09:30:00Z', mem_ref('three'))
    assert not {'invalid_at', 'replaced_by'} & full['items'][0].keys()
    # An instant is the default precision; only a date known to the day says so.
    assert full['items'][2]['time_precision'] == 'day' and 'time_precision' not in full['items'][1]
    assert full['items'][0]['content'] == 'Memory'
    assert not {'cursor', 'order', 'population'} & full.keys()
    assert packet == before


@pytest.mark.parametrize('view', [inspection_view, stats_view, browse_view])
def test_failure_packet_is_preserved_without_any_view_requirements(view):
    packet = {'tool': 'inspect', 'ok': False, 'outcome': 'refused', 'duration_ms': 0,
              'code': 'unavailable', 'error': 'Unavailable', 'retryable': False,
              'notices': [], 'requested_id': 'bad', 'action': 'retry'}
    options = ({'extras': InspectionExtras()} if view is inspection_view
               else {'workspace_names': {}} if view is stats_view else {'classifier_installed': False})
    assert view(packet, include=frozenset(), **options) == packet


def test_cli_json_and_markdown_are_unchanged_after_mcp_projection():
    from daecore.cli.commands.retrieval.inspection import render_inspection_markdown

    payload = memory_packet()['inspection']
    before_json = json.dumps(payload, sort_keys=True)
    before_markdown = render_inspection_markdown(payload)
    pending = inspection_result(outcome='served', duration_ms=0, inspection=payload)
    inspection_view(pending.packet, include=frozenset(include_sections('inspect', payload['record']['id'])),
                    extras=InspectionExtras())
    assert json.dumps(payload, sort_keys=True) == before_json
    assert render_inspection_markdown(payload) == before_markdown
