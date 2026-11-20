"""The reply an agent reads is one rendering of the validated internal packet."""
from __future__ import annotations

import copy
import json

import pytest

from daecore.server.packets import envelope, reply_body
from daecore.server.refusals import next_step
from daecore.server.rendering import EVIDENCE_LINE, SOURCE_EVIDENCE_LINE, ReplyView, render
from tests._helpers.recall_packet import with_recording_date

_WORKSPACE = ReplyView(workspace=('ws-test', 'test'))


def _served(tool, **fields):
    if tool == 'inspect' and fields['inspection']['kind'] == 'evidence_inspection':
        inspection = fields['inspection']
        body = 'record' if inspection['lane'] == 'owned_memory' else 'occurrence'
        fields['inspection'] = {**inspection, body: with_recording_date(inspection[body])}
    return {**envelope(tool, outcome='served', duration_ms=12.5), **fields}


def test_the_internal_envelope_never_reaches_the_reply_and_the_packet_is_left_as_it_was():
    packet = _served('recent_context', items=[{'id': 'mem_0123', 'activity_at': 't', 'activity_kind': 'created',
                                               'content': 'text'}], count=1)
    before = copy.deepcopy(packet)

    body = render(packet, _WORKSPACE)

    assert not {'tool', 'ok'} & body.keys()
    assert list(body)[:3] == ['duration_ms', 'outcome', 'workspace'] and body['workspace'] == 'test'
    assert packet == before


def test_the_evidence_lines_fit_their_bound():
    assert all(len(line.encode('utf-8')) <= 100 for line in (EVIDENCE_LINE, SOURCE_EVIDENCE_LINE))


@pytest.mark.parametrize('packet, line', [
    (_served('recall', returned=1, items=[{'rank': 1, 'id': 'mem_1', 'content': 'x'}], notices=[]), EVIDENCE_LINE),
    (_served('recall', returned=1, items=[{'rank': 1, 'id': 'corp_1', 'content': 'x'}], notices=[]),
     SOURCE_EVIDENCE_LINE),
    (_served('recall', returned=0, items=[], notices=[], pending=[{'id': 'mem_2', 'content': 'y'}]), EVIDENCE_LINE),
    ({**envelope('recall', outcome='empty', duration_ms=1.0), 'returned': 0, 'items': [], 'notices': []}, None),
    (_served('recent_context', items=[{'id': 'mem_1', 'activity_at': 't', 'activity_kind': 'created'}], count=1),
     EVIDENCE_LINE),
    (_served('browse', items=[{'id': 'mem_1', 'content': 'x'}], count=1, cursor=None, order='newest_first'),
     EVIDENCE_LINE),
    (_served('browse', items=[{'id': 'corp_1', 'content': 'x'}], count=1, cursor=None, order='oldest_first'),
     SOURCE_EVIDENCE_LINE),
    (_served('inspect', inspection={'kind': 'evidence_inspection', 'lane': 'owned_memory',
                                    'record': {'id': 'mem_1', 'content': 'x'}}), EVIDENCE_LINE),
    (_served('inspect', inspection={'kind': 'evidence_inspection', 'lane': 'source_projection',
                                    'occurrence': {'id': 'corp_1', 'content': 'x'}}), SOURCE_EVIDENCE_LINE),
    (_served('inspect', inspection={'kind': 'link_inspection', 'lane': 'links', 'links': {
        'of': {'id': 'mem_1', 'kind': 'memory', 'recorded_at': '2026-01-01T00:00:00Z', 'time_basis': 'recorded'},
        'items': []}}), None),
    (_served('explore_link', root='mem_1', items=[{'id': 'mem_1', 'content': 'x'}], status='complete',
             links_changed=False), EVIDENCE_LINE),
    (_served('explore_link', root='corp_1', items=[{'id': 'corp_1', 'content': 'x'}], status='complete',
             links_changed=False), SOURCE_EVIDENCE_LINE),
    ({**envelope('browse', outcome='error', ok=False, code='metadata_unavailable', error='e', duration_ms=1.0),
      'items': [], 'count': 0, 'cursor': None, 'order': None}, None),
])
def test_one_evidence_line_marks_every_reply_that_returns_stored_text(packet, line):
    assert render(packet).get('evidence_policy') == line


def test_an_item_names_its_workspace_publicly_unless_the_reply_does():
    removed = 'ws-' + 'a' * 26
    items = [{'id': 'mem_0123', 'content': 'here', 'workspace_id': 'ws-test'},
             {'id': 'corp_4567', 'content': 'elsewhere', 'workspace_id': 'ws-other'},
             {'id': 'mem_89ab', 'content': 'nowhere', 'workspace_id': None},
             {'id': 'mem_cdef', 'content': 'kept after removal', 'workspace_id': removed},
             {'id': 'imp_0123', 'content': 'an import scope', 'workspace_id': 'src-local'}]
    packet = _served('recent_context', items=copy.deepcopy(items), count=5)
    names = {'ws-test': 'test', 'ws-other': 'other'}

    named = render(packet, ReplyView(workspace=('ws-test', 'test'), workspace_names=names))
    unnamed = render(packet, ReplyView(workspace_names=names))

    # The reply's own workspace goes unsaid, and an item in none says so. A
    # removed workspace's id still selects its memory; an import scope is no workspace.
    assert [item.get('workspace', '-') for item in named['items']] == ['-', 'other', None, 'Unknown project', None]
    assert [item.get('workspace', '-') for item in unnamed['items']] == ['test', 'other', '-', 'Unknown project', None]
    assert not any('workspace_id' in item for item in [*named['items'], *unnamed['items']])
    assert packet['items'] == items


def test_a_memory_names_the_workspaces_that_saved_it_publicly():
    removed = 'ws-' + 'b' * 26
    items = [{'id': 'mem_0123', 'content': 'shared', 'origin_workspace_ids': ['ws-test', 'ws-other', removed]},
             {'id': 'mem_4567', 'content': 'one workspace and an import scope',
              'origin_workspace_ids': ['ws-test', 'src-local']}]
    packet = _served('recent_context', items=copy.deepcopy(items), count=2)

    body = render(packet, ReplyView(workspace_names={'ws-test': 'test', 'ws-other': 'other'}))

    # Names sort; a project whose name was lost is shown as unknown. An import scope is no workspace;
    # the one known origin still appears when there is no primary workspace label.
    assert [item.get('origin_workspaces') for item in body['items']] == [['Unknown project', 'other', 'test'], ['test']]
    assert not any('origin_workspace_ids' in item for item in body['items'])


def test_a_failure_is_its_outcome_and_one_error_object():
    packet = {**envelope('browse', outcome='refused', ok=False, code='invalid_filter', error='bad',
                         action='fix the filter', duration_ms=1.0),
              'items': [], 'count': 0, 'cursor': None, 'order': None}

    body = render(packet, _WORKSPACE)

    # No workspace, no empty result and nothing the request sent: only what to do next.
    assert body == {'duration_ms': 1.0, 'outcome': 'refused', 'error': {
        'code': 'invalid_filter', 'message': 'bad', 'retryable': False, 'action': 'fix the filter', 'by': 'agent'}}
    assert packet['code'] == 'invalid_filter' and packet['items'] == [], 'the packet itself is left as it was'


@pytest.mark.parametrize('outcome, code, by', [
    ('refused', 'invalid_filter', 'agent'),
    # An error the agent can act on: a narrower question fits the reply.
    ('error', 'composition_failed', 'agent'),
    ('error', 'metadata_unavailable', 'operator'),
])
def test_a_failure_says_who_takes_the_next_step_its_cause_needs(outcome, code, by):
    packet = envelope('recall', outcome=outcome, ok=False, code=code, error='y', duration_ms=1.0)

    error = render(packet)['error']
    assert (error['by'], error['action']) == (by, next_step(code).action)


def test_a_failure_site_that_knows_a_more_precise_step_names_it():
    packet = envelope('explore_link', outcome='error', ok=False, code='links_unavailable', error='y',
                      action='The operator repairs the index.', by='operator', duration_ms=1.0)

    error = render(packet)['error']
    assert (error['by'], error['action']) == ('operator', 'The operator repairs the index.')


def test_a_failed_reply_keeps_its_notices():
    notice = {'code': 'corpus_workspace_unresolved', 'message': 'no workspace'}
    packet = {**envelope('inspect', outcome='refused', ok=False, code='stale_id', error='gone', duration_ms=1.0),
              'notices': [notice]}

    assert render(packet)['notices'] == [notice]


def test_a_failure_outcome_is_refused_or_error():
    with pytest.raises(ValueError, match='refused or error'):
        envelope('inspect', outcome='stale', ok=False, code='stale_id', error='gone', duration_ms=1.0)


@pytest.mark.parametrize('retry, shown', [
    ({'replayed': False, 'result_availability': 'unchanged'}, False),
    ({'replayed': True, 'result_availability': 'unchanged'}, True),
    ({'replayed': False, 'result_availability': 'unavailable'}, True),
])
def test_a_write_reply_carries_retry_only_when_it_is_news(retry, shown):
    packet = {**envelope('remember', outcome='created', duration_ms=3.0), 'id': 'mem_1', 'retry': retry}

    assert ('retry' in render(packet)) is shown


def test_a_saved_retry_outcome_from_before_this_contract_replays_in_the_new_shape():
    # What the replay ledger held for an update_citations call, rebuilt the way
    # the mutation boundary rebuilds it, including lists saved while empty.
    replay = {**envelope('update_citations', outcome='updated', duration_ms=0.0), 'id': 'mem_1',
              'added': ['edge_1'], 'removed': [], 'reasserted': [],
              'retry': {'replayed': True, 'result_availability': 'unchanged'}}

    assert json.loads(reply_body(replay)) == {
        'duration_ms': 0.0, 'outcome': 'updated', 'id': 'mem_1', 'added': ['edge_1'],
        'retry': {'replayed': True, 'result_availability': 'unchanged'},
    }


def test_a_correction_block_leaves_out_only_what_a_reader_already_knows():
    from daecore.server.rendering import final_disclosure
    from tests._helpers.evidence_ids import corr_ref, mem_ref

    winner, earlier = mem_ref('winner'), mem_ref('earlier')
    event = {'correction_id': corr_ref('winner'), 'operation': 'replace', 'at': '2026-09-12T00:00:00Z',
             'reason': 'The limit changed.', 'replaces': [earlier], 'replacement': winner}
    known = {'scope': 'direct', 'resolution': 'current', 'events': [event], 'events_total': 1,
             'relationships_shown': 1, 'relationships_total': 1}
    saved = copy.deepcopy(known)
    body = {'items': [{'id': winner, 'corrected': True, 'correction': known}]}
    lean = final_disclosure(body, {'tool': 'browse', 'ok': True})['items'][0]['correction']
    assert lean == {'events': [{key: value for key, value in event.items() if key != 'replacement'}]}
    assert known == saved, 'the saved facts are not rewritten'
    # What a reader cannot infer stays: another resolution, partial counts, another replacement.
    partial = {**known, 'resolution': 'retired', 'events_total': 3, 'relationships_total': 5,
               'events': [{**event, 'replacement': mem_ref('other')}]}
    body = {'items': [{'id': winner, 'corrected': True, 'correction': partial}]}
    shown = final_disclosure(body, {'tool': 'browse', 'ok': True})['items'][0]['correction']
    assert {key: shown[key] for key in ('resolution', 'events_total', 'relationships_shown', 'relationships_total')} == {
        'resolution': 'retired', 'events_total': 3, 'relationships_shown': 1, 'relationships_total': 5}
    assert shown['events'][0]['replacement'] == mem_ref('other') and 'scope' not in shown


def test_empty_lists_leave_only_where_their_absence_reads_the_same():
    empty = {**envelope('recall', outcome='empty', duration_ms=1.0), 'returned': 0, 'items': [], 'notices': []}
    browse = _served('browse', items=[], count=0)
    stats = _served('fetch_stats', totals={'records': 0}, groups={})

    # A read's main list stays, even empty; an empty notice list says nothing.
    assert render(empty)['items'] == [] and 'notices' not in render(empty)
    assert render(browse) == {'duration_ms': 12.5, 'outcome': 'served', 'items': [], 'count': 0}
    assert render(stats)['groups'] == {}
def test_graph_tuple_references_keep_their_names_across_pages_without_shortening_quotes():
    from daecore.server.packets import shortened_references

    first = 'mem_' + 'a' * 16 + 'b' * 48
    second = 'mem_' + 'a' * 16 + 'c' * 48
    names = {}
    initial = shortened_references({'root': first, 'links': [(first, 'mentions', first, {'quote': first})]}, names)
    original_name = initial['root']
    assert initial['links'] == [(original_name, 'mentions', original_name, {'quote': first})]
    later = shortened_references({'root': first, 'links': [(second, 'replaces', first)]}, names)
    assert later['root'] == later['links'][0][2] == original_name
    assert later['links'][0][0] != original_name and second.startswith(later['links'][0][0])
    assert names[first] == original_name
