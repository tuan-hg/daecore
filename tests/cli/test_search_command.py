from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.cli.commands.retrieval.search import cmd_search
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.retrieval.contracts import RetrievalResponse
from tests._helpers.memory_revisions import ABSENT_REVISION, reviewed_revisions
from tests._helpers.memory_store import store_config


def _response(request, *, items, **kwargs):
    return RetrievalResponse.success_search(
        request, items=items, pending=[],
        selection={'policy': 'relevance-threshold', 'status': 'calibration_unavailable',
                   'depth': len(items), 'calibration_id': None, 'estimated_precision': None}, **kwargs,
    )


def test_inspection_renderer_tolerates_optional_continuity_details() -> None:
    from daecore.cli.commands.retrieval.inspection import render_inspection_markdown

    rendered = render_inspection_markdown({
        'id': 'mem_' + 'a' * 64,
        'lane': 'owned_memory',
        'record': {
            'current': True,
            'memory_revision': ABSENT_REVISION,
            'revision_identity': 'b' * 64,
            'origin': 'authored',
            'origin_subtype': 'continuity-transfer',
            'governance': 'owned',
            'content_types': ['observation'],
            'classifier_version': None,
            'tau_version': None,
            'content': 'Transferred memory.',
            'continuity': {'converted': True},
        },
        'events': {'total': 0, 'returned': 0, 'rows': []},
    })

    assert 'Transferred memory.' in rendered
    assert '## Continuity' not in rendered


def test_inspection_renderer_keeps_a_context_preview_cut_to_nothing_and_says_so() -> None:
    """A section or sibling preview cut to nothing still appears with its disclosure; text the command
    line shortens further is disclosed too."""
    from daecore.cli.commands.retrieval.inspection import render_inspection_markdown

    rendered = render_inspection_markdown({
        'id': 'corp_' + 'c' * 64,
        'lane': 'source_projection',
        'occurrence': {
            'source': 'docs', 'source_path': 'docs/guide.md', 'section_path': 'Guide', 'corpus_state': 'live',
            'workspace_id': 'ws', 'identities': {'passage_content_hash': 'd' * 64}, 'content_types': [],
            'classifier_version': None, 'content': 'The cited passage.',
        },
        'lineage_note': 'Source passages have no lineage.',
        'context': {
            'section': {'content': '', 'shortened': True, 'original_chars': 1500},
            'siblings': [
                {'id': 'corp_' + 'f' * 64, 'section_path': 'Guide > Before', 'content': '', 'shortened': True,
                 'original_chars': 2000},
                {'id': 'corp_' + 'e' * 64, 'section_path': 'Guide > Next', 'content': 'word ' * 60},
                {'id': 'corp_' + 'a' * 64, 'section_path': None, 'content': 'A record.'},
            ],
        },
    })

    assert '## Current source context (3 siblings)' in rendered
    # The section's text comes first, on a line of its own.
    assert '_(shortened from 1500 characters)_' in rendered.splitlines()
    cut = next(line for line in rendered.splitlines() if 'Guide > Before' in line)
    assert cut.endswith('; _(shortened from 2000 characters)_')
    sibling = next(line for line in rendered.splitlines() if 'Guide > Next' in line)
    assert sibling.endswith('_(shortened from 300 characters)_') and 'word word' in sibling
    # A passage under no heading, such as a record, names no section.
    record = next(line for line in rendered.splitlines() if 'A record.' in line)
    assert record.split('`')[2].startswith(': ') and sibling.split('`')[2].startswith(' (Guide > Next): ')


def _args(**updates):
    values = {
        'query': 'why did the daemon restart?',
        'inspect': None,
        'focus': None,
        'workspace': None,
        'all_workspaces': False,
        'result_type': None,
        'verbose': False,
        'json': False,
        'include_bodies': False,
        'cursor': None,
    }
    values.update(updates)
    return SimpleNamespace(**values)


def test_inspection_renders_retained_predecessors(tmp_path, canonical_store_authority):
    from contextlib import closing
    from datetime import UTC, datetime, timedelta

    from daecore.cli.commands.retrieval.inspection import render_inspection_markdown
    from daecore.memory.correction import supersede_record
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.store import MemoryStore

    at = datetime(2026, 1, 1, tzinfo=UTC)
    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'r' * 32)) as store:
        prior = store.remember('Original wording.', now=at).record
        winner = store.remember('Corrected wording.', now=at + timedelta(seconds=1)).record
        supersede_record(store, prior.id, CorrectionRequest(
            reason='Corrected.', now=at + timedelta(seconds=2),
            expected_revisions=reviewed_revisions(store, prior.id, winner=winner),
        ), replacement=Replacement(winner),
        )
        payload = inspect_evidence(winner.id, store=store)
    rendered = render_inspection_markdown(payload)
    assert '## Corrections' in rendered and 'replaces: ' + prior.id[:36] in rendered
    assert 'Corrected.' in rendered
    assert '2026-01-01T00:00:02' in rendered
    assert 'Lifecycle' not in rendered


def _search_response(request):
    return _response(
        request,
        items=[{
            'reference': 'mem_' + 'a' * 64,
            'memory_revision': ABSENT_REVISION,
            'kind': 'owned_memory',
            'channel': 'memory',
            'rank': 1,
            'score': 0.9,
            'score_kind': 'reranker',
            'excerpt': 'The daemon was replaced after the update.',
            'source': None,
            'source_path': None,
            'section_path': None,
            'origin': 'authored',
            'annotations': [],
            'evidence': {},
            'fused_rank': 0,
            'hybrid_rank': 0,
            'usefulness_probability': None, 'selection_confident': False,
            'search_text_id': None, 'provenance': [], 'provenance_count': 1,
            'original_length': 41, 'truncated': False, 'origin_workspace_ids': None, 'recorded_at': None, 'time_basis': None,
            'created_at': None,
            'pending_projection': False,
        }],
        ranking={
            'pipeline': 'hybrid_rerank',
            'fusion': 'rrf',
            'embedder': 'embedder',
            'reranker': 'reranker',
            'reranker_state': 'served',
            'generation': 8,
            'index_signature': 'a' * 16,
            'memory_pipeline': 'memory_hybrid',
            'identity': 'f' * 64,
        },
        channels={
            'corpus': {
                'attempted': request.searches_corpus, 'delivered': 0, 'degraded': False, 'reason': None,
            },
            'memory': {
                'attempted': True, 'delivered': 1, 'degraded': False, 'reason': None,
            },
        },
    )


def test_search_builds_the_daemon_request_and_renders_the_result(
    monkeypatch,
    capsys,
) -> None:
    seen = []

    def execute(request, **_waits):
        seen.append(request)
        return _search_response(request)

    monkeypatch.setattr(
        'daecore.daemon.retrieval_client.execute_daemon_retrieval',
        execute,
    )

    assert cmd_search(_args(workspace=['daecore'], focus='decision')) == 0

    assert seen[0].workspaces == ('daecore',)
    assert seen[0].focus == 'decision'
    output = capsys.readouterr().out
    assert 'mem_' in output
    assert 'The daemon was replaced after the update.' in output
    assert 'score 0.900' not in output


@pytest.mark.parametrize('starts', [True, False], ids=['starts Daecore', 'Daecore running'])
def test_one_loader_row_names_the_wait_while_daecore_starts_then_searches(monkeypatch, starts) -> None:
    from tests.term.streams import PlainTTY

    def execute(request, *, starting, ready):
        if starts:
            starting()
        ready()
        return _search_response(request)

    out = PlainTTY()
    monkeypatch.setattr('sys.stdout', out)
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)

    assert cmd_search(_args()) == 0
    # The suite shows each label at once; a terminal without animation holds
    # each for the row's first second, so a quick search shows only results.
    expected = ('    Searching...\n    Starting Daecore...\n    Searching...\n' if starts
                else '    Searching...\n')
    assert out.getvalue().startswith(expected)
    assert out.getvalue().count('Searching...') == (2 if starts else 1)


def test_json_search_emits_exactly_one_versioned_object(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        'daecore.daemon.retrieval_client.execute_daemon_retrieval',
        lambda request, **_waits: _search_response(request),
    )

    assert cmd_search(_args(json=True)) == 0

    payload = json.loads(capsys.readouterr().out)
    assert 'schema_version' not in payload
    assert payload['mode'] == 'search'
    assert payload['items'][0]['reference'] == 'mem_' + 'a' * 64


def _evening(monkeypatch):
    """Pin the command line's calendar to a zone five hours behind UTC."""
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)


def test_json_search_shows_its_times_in_local_time(monkeypatch, capsys) -> None:
    from dataclasses import replace

    _evening(monkeypatch)

    def served(request, **_waits):
        response = _search_response(request)
        response.items[0].update(recorded_at='2026-10-22T02:52:00.123456Z', created_at='2026-10-22T02:52:00+00:00')
        return replace(response, pending=({'reference': 'imp_' + 'b' * 64, 'excerpt': 'Source text.',
                                           'memory_revision': ABSENT_REVISION, 'recorded_at': '2026-10-22T02:52:00Z',
                                           'time_basis': 'source_written'},))

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', served)
    assert cmd_search(_args(json=True)) == 0
    payload = json.loads(capsys.readouterr().out)
    item = payload['items'][0]
    assert item['recorded_at'] == item['created_at'] == '2026-10-21T21:52:00-05:00'
    assert payload['pending'][0]['recorded_at'] == item['recorded_at']
    assert payload['pending'][0]['time_basis'] == 'source_written'


def test_inspection_shows_its_times_in_local_time(tmp_path, canonical_store_authority, monkeypatch, capsys):
    from contextlib import closing
    from datetime import UTC, datetime, timedelta

    from daecore.memory.correction import revert_correction, supersede_record
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(store_config(tmp_path))) as store:
        at = datetime(2026, 10, 22, 2, 52, tzinfo=UTC)
        record = store.remember('An evening memory.', now=at).record
        correction = supersede_record(store, record.id, CorrectionRequest(
            reason='An accidental retirement.', now=at,
            expected_revisions=reviewed_revisions(store, record.id),
        ))
        revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=1))
        inspection = inspect_evidence(record.id, store=store)
    # A memory carried from another device names when it was first and last seen there.
    inspection['record']['continuity'] = {
        'converted': True, 'kinds': ['memory'], 'combined': 1, 'first_seen_at': '2026-10-01T12:00:00Z',
        'last_seen_at': '2026-10-02T12:00:00Z', 'summary': 'the daemon wrote this in UTC'}
    # Stored metadata: the times Daecore wrote into it, and a source's own stamp.
    inspection['record']['metadata'].update({
        'authors': [{'action': 'authored', 'at': '2026-10-22T02:52:00Z'}],
        '_daecore_imported_at': '2026-10-22T02:52:00Z', '_daecore_source_written_at': '2026-10-22T02:52:00Z',
        'continuity_provenance': {'first_seen_at': '2026-10-22T02:52:00Z', 'last_seen_at': '2026-10-22T02:52:00Z'}})
    _evening(monkeypatch)
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval',
                        lambda request, **_waits: RetrievalResponse.success_inspection(request, inspection))
    evening = '2026-10-21T21:52:00-05:00'
    assert cmd_search(_args(query=None, inspect=record.id, json=True)) == 0
    shown = json.loads(capsys.readouterr().out)['inspection']
    assert shown['record']['recorded_at'] == shown['record']['created_at'] == shown['events']['rows'][0]['created_at'] == evening
    undone = next(row for row in shown['events']['rows'] if row['event_type'] == 'correction_reverted')
    assert undone['created_at'] == '2026-10-21T21:52:01-05:00'
    assert 'first seen 2026-10-01T07:00:00-05:00, last seen 2026-10-02T07:00:00-05:00' in (
        shown['record']['continuity']['summary'])
    metadata = shown['record']['metadata']
    assert (metadata['authors'][0]['at'], metadata['_daecore_imported_at'], metadata['_daecore_source_written_at'],
            *metadata['continuity_provenance'].values()) == (evening,) * 5
    assert cmd_search(_args(query=None, inspect=record.id)) == 0
    rendered = capsys.readouterr().out
    assert f'- `{evening}` `created`' in rendered and 'first seen 2026-10-01T07:00:00-05:00' in rendered
    assert f'recorded {evening}' in rendered


def test_available_correction_details_use_the_same_local_date_as_the_required_summary(
    tmp_path, canonical_store_authority, monkeypatch, capsys,
):
    from contextlib import closing
    from datetime import UTC, datetime, timedelta

    from daecore.memory.correction import merge_records
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.store import MemoryStore

    at = datetime(2026, 10, 22, 2, 52, tzinfo=UTC)
    with closing(MemoryStore(store_config(tmp_path))) as store:
        winner = store.remember('The consolidated installer decision.', now=at).record
        priors = [store.remember(f'Prior installer decision {number}.', now=at).record for number in range(5)]
        merge_records(store, [record.id for record in priors], CorrectionRequest(
            reason='One supported decision.', now=at + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(
                          store, [record.id for record in priors], winner=winner),
        ), replacement=Replacement(winner))
        inspection = inspect_evidence(winner.id, store=store)
    _evening(monkeypatch)
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval',
                        lambda request, **_waits: RetrievalResponse.success_inspection(request, inspection))
    assert cmd_search(_args(query=None, inspect=winner.id, json=True)) == 0
    facts = json.loads(capsys.readouterr().out)['inspection']['read_facts']
    assert facts['correction']['relationships_shown'] == 4
    assert facts['details']['correction']['relationships_shown'] == 5
    assert facts['correction']['events'][0]['at'] == facts['details']['correction']['events'][0]['at'] == (
        '2026-10-21T21:52:01-05:00')


def test_a_passage_inspection_shows_a_source_timestamp_in_local_time(monkeypatch, capsys):
    _evening(monkeypatch)
    passage = 'corp_' + 'c' * 64
    inspection = {
        'kind': 'evidence_inspection', 'id': passage,
        'lane': 'source_projection', 'lineage_note': 'Source passages have no lineage.', 'context': {'siblings': []},
        'occurrence': {
            'source': 'docs', 'source_path': 'docs/guide.md', 'section_path': 'Guide', 'corpus_state': 'live',
            'workspace_id': 'ws', 'identities': {}, 'content_types': [], 'classifier_version': None,
            'content': 'The passage.', 'corpus_date': '2026-10-21',
            'recorded_at': '2026-10-22T02:52:00Z', 'time_basis': 'dated_in_document',
        },
    }
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval',
                        lambda request, **_waits: RetrievalResponse.success_inspection(request, inspection))
    assert cmd_search(_args(query=None, inspect=passage, json=True)) == 0
    occurrence = json.loads(capsys.readouterr().out)['inspection']['occurrence']
    # The timestamp is stored only as its UTC instant; the date known only to the day stays as written.
    assert (occurrence['recorded_at'], occurrence['corpus_date']) == ('2026-10-21T21:52:00-05:00', '2026-10-21')


def test_nested_inspection_dates_use_the_same_calendar_and_preserve_days(monkeypatch, capsys):
    _evening(monkeypatch)
    at = '2026-10-22T02:52:00Z'
    date = {'recorded_at': at, 'time_basis': 'recorded'}
    reference = 'doc_' + 'a' * 64
    payload = {'kind': 'evidence_inspection', 'id': reference, 'lane': 'source_document',
               'document': {**date, 'content': 'Retained file text.'}, 'body_dates': {'mem_example': date},
               'context': {'section': {'content': 'Current section.'},
                           'siblings': [date, {'recorded_at': '2026-10-22', 'time_basis': 'dated_in_document'}]}}
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval',
                        lambda request, **_waits: RetrievalResponse.success_inspection(request, payload))
    assert cmd_search(_args(query=None, inspect=reference, json=True)) == 0
    result = json.loads(capsys.readouterr().out)['inspection']
    assert {result['document']['recorded_at'], result['body_dates']['mem_example']['recorded_at'],
            result['context']['siblings'][0]['recorded_at']} == {
                '2026-10-21T21:52:00-05:00'}
    assert result['context']['section'] == {'content': 'Current section.'}
    assert result['context']['siblings'][1]['recorded_at'] == '2026-10-22'
    assert payload['document']['recorded_at'] == at


@pytest.mark.parametrize(
    'updates, expected',
    [
        ({'query': None}, 'provide a query or --inspect'),
        ({'inspect': 'mem_' + 'a' * 64}, 'not both'),
        (
            {'query': None, 'inspect': 'mem_' + 'a' * 64, 'focus': 'decision'},
            '--inspect does not accept --focus',
        ),
        ({'include_bodies': True}, 'require --inspect'),
    ],
)
def test_invalid_mode_combinations_fail_before_daemon_demand(
    monkeypatch,
    capsys,
    updates,
    expected,
) -> None:
    monkeypatch.setattr(
        'daecore.daemon.retrieval_client.execute_daemon_retrieval',
        lambda _request, **_waits: pytest.fail('invalid usage must not demand-start the daemon'),
    )

    assert cmd_search(_args(**updates)) == 2
    assert expected in capsys.readouterr().err


def test_a_memory_search_passes_a_workspace_choice_to_the_daemon(monkeypatch) -> None:
    """A workspace choice scopes documents only, so a memory search keeps it and the daemon checks the name."""
    seen = []

    def execute(request, **_waits):
        seen.append(request)
        return _search_response(request)

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)

    assert cmd_search(_args(result_type='memory', workspace=['repo'])) == 0
    assert seen[0].workspaces == ('repo',) and not seen[0].searches_corpus


def test_identity_shaped_query_is_not_reinterpreted_as_inspection(monkeypatch) -> None:
    seen = []

    def execute(request, **_waits):
        seen.append(request)
        return _search_response(request)

    monkeypatch.setattr(
        'daecore.daemon.retrieval_client.execute_daemon_retrieval',
        execute,
    )
    identity = 'mem_' + 'b' * 64

    assert cmd_search(_args(query=identity)) == 0
    assert seen[0].mode == 'search'
    assert seen[0].query == identity


def test_json_flag_conflict_emits_one_machine_usage_envelope(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        'daecore.daemon.retrieval_client.execute_daemon_retrieval',
        lambda _request, **_waits: pytest.fail('invalid usage must not demand-start the daemon'),
    )

    assert cmd_search(_args(json=True, include_bodies=True)) == 2

    streams = capsys.readouterr()
    payload = json.loads(streams.out)
    assert streams.err == ''
    assert 'schema_version' not in payload
    assert payload['ok'] is False
    assert payload['code'] == 'invalid_request'


def test_piped_search_prints_a_one_paragraph_passage_whole(monkeypatch, capsys):
    from dataclasses import replace

    full = 'The complete selected passage. ' * 35

    def execute(request, **_waits):
        response = _search_response(request)
        item = {**response.items[0], 'excerpt': full, 'original_length': len(full)}
        return replace(response, items=(item,))

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args()) == 0
    output = capsys.readouterr().out
    assert full.strip() in output
    assert 'more line' not in output
    assert 'Usefulness estimates unavailable' in output


@pytest.mark.parametrize('status,probability', [('confident', .93), ('low_confidence_best_available', .31),
                                             ('ranking_degraded', None), ('reranker_not_configured', None)])
def test_cards_distinguish_estimates_from_unavailable_ranking(monkeypatch, capsys, status, probability):
    from dataclasses import replace

    def execute(request, **_waits):
        response = _search_response(request)
        body = 'Quoted evidence: owned_memory and 0.93 stay verbatim.'
        item = {**response.items[0], 'usefulness_probability': probability,
                'selection_confident': status == 'confident',
                'excerpt': body, 'original_length': len(body)}
        selection = {**response.selection, 'status': status, 'estimated_precision': probability,
                     'calibration_id': 'b' * 64 if probability is not None else None}
        return replace(response, items=(item,), selection=selection)

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args()) == 0
    text = capsys.readouterr().out
    assert '1. mem_' in text and 'saved memory' in text
    assert 'Quoted evidence: owned_memory and 0.93 stay verbatim.' in text
    if probability is None:
        assert 'usefulness estimate unavailable' in text and '%' not in text
    else:
        assert f'estimated usefulness {probability:.0%}' in text
    # An installation without a reranker is told so plainly, not warned of a fault.
    settled = status in ('confident', 'reranker_not_configured')
    assert ('✓ 1 result' if settled else '▲ 1 result') in text
    assert ('Reranking is turned off' in text) is (status == 'reranker_not_configured')
    assert ('Usefulness estimates unavailable' in text) is (status == 'ranking_degraded')


def test_card_bodies_wrap_to_six_lines_and_pipes_ignore_width(monkeypatch):
    import io
    import sys
    from dataclasses import replace

    from rich.cells import cell_len

    from daecore.evidence_identity import abbreviate

    class Stream(io.StringIO):
        encoding = 'utf-8'
        def __init__(self, tty):
            super().__init__()
            self.tty = tty
        def isatty(self):
            return self.tty

    body = 'Quoted: 東京資料 and e\u0301vidence. ' * 12
    pending_reference = 'imp_' + 'b' * 64
    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, items=({**response.items[0], 'excerpt': body, 'original_length': len(body)},),
                       pending=({'reference': pending_reference, 'excerpt': 'Pending content.',
                                 'memory_revision': ABSENT_REVISION,
                                 'recorded_at': '2026-10-22T02:52:00Z', 'time_basis': 'source_written'},))
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    monkeypatch.setenv('NO_COLOR', '1')
    for tty in (False, True):
        for width in (24, 40, 80):
            stream = Stream(tty)
            monkeypatch.setattr(sys, 'stdout', stream)
            monkeypatch.setenv('COLUMNS', str(width))
            assert cmd_search(_args()) == 0
            text = stream.getvalue()
            reference_line = f"  1. {abbreviate('mem_' + 'a' * 64)}"
            pointer = [line for line in text.splitlines() if line.lstrip().startswith('… ')]
            assert reference_line in text.splitlines()  # Copyable, including at 24 columns.
            # A pending memory is a card too, apart from the ranked results; its kind comes from its id.
            pending_line = f'  · {abbreviate(pending_reference)}'
            assert pending_line in text.splitlines()
            assert 'agent memory · awaiting indexing, not ranked' in ' '.join(text.split())
            if tty:
                lines = text.split(reference_line)[1].splitlines()
                start = next(i for i, line in enumerate(lines) if 'Quoted' in line)
                end = next((i for i, line in enumerate(lines) if line in pointer), None)
                if end is None:
                    end = next(i for i in range(start, len(lines)) if not lines[i].strip())
                    assert ''.join(''.join(lines[start:end]).split()) == ''.join(body.split())
                else:
                    assert end - start <= 6 and 'daecore search --inspect' in lines[end]
                    assert ''.join(body.split()).startswith(''.join(''.join(lines[start:end]).split()))
                assert all(line == line.rstrip() and not line[4:5].isspace() for line in lines[start:end])
                # The pointer carries a copyable command, so it may exceed the width.
                assert max(cell_len(line) for line in text.splitlines()
                           if line not in (reference_line, pending_line, *pointer)) <= width
            else:
                assert body.strip() in text and not pointer


def test_wrapped_quote_keeps_indentation_and_spaces_and_inspection_command(monkeypatch, capsys):
    import sys
    from dataclasses import replace

    from daecore.evidence_identity import abbreviate

    body = '    child(argument_one,  argument_two, argument_three)\n        nested_body()'
    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, items=({**response.items[0], 'excerpt': body,
                       'original_length': len(body) + 20, 'truncated': True},))
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    monkeypatch.setattr(sys.stdout, 'isatty', lambda: True)
    monkeypatch.setenv('COLUMNS', '24')
    monkeypatch.setenv('NO_COLOR', '1')
    assert cmd_search(_args()) == 0
    rows = capsys.readouterr().out.splitlines()
    first = next(i for i, row in enumerate(rows) if row.lstrip().startswith('child('))
    nested = next(i for i, row in enumerate(rows) if row.lstrip().startswith('nested'))
    pointer = next(i for i, row in enumerate(rows) if row.lstrip().startswith('… '))
    assert all(row.startswith('        ') for row in rows[first:nested])
    assert ''.join(row[8:] for row in rows[first:nested]) == body.splitlines()[0][4:]
    assert all(row.startswith('            ') for row in rows[nested:pointer])
    assert ''.join(row[12:] for row in rows[nested:pointer]) == body.splitlines()[1][8:]
    assert rows[pointer].endswith(f"daecore search --inspect {abbreviate('mem_' + 'a' * 64)}` for details")


@pytest.mark.parametrize('source_indent', [20, 2000])
def test_deeply_indented_evidence_does_not_expand_into_one_row_per_character(monkeypatch, capsys, source_indent):
    import sys
    from dataclasses import replace

    body = ' ' * source_indent + 'x' * 2000
    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, items=({**response.items[0], 'excerpt': body, 'original_length': len(body)},))
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    monkeypatch.setattr(sys.stdout, 'isatty', lambda: True)
    monkeypatch.setenv('COLUMNS', '24')
    monkeypatch.setenv('NO_COLOR', '1')
    assert cmd_search(_args()) == 0
    output = capsys.readouterr().out
    assert '    ' + body in output.splitlines()
    assert len(output) < len(body) + 1000


def test_pending_unranked_memory_and_notices_precede_the_closing_count(monkeypatch, capsys):
    from dataclasses import replace

    from daecore.server.notices import tool_notice

    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, items=(), pending=({'reference': 'mem_'+'b'*64,
                       'memory_revision': ABSENT_REVISION,
                       'recorded_at': '2026-10-22T02:52:00Z', 'time_basis': 'recorded',
                       'excerpt': 'Saved but not searchable yet.'},),
                       selection={'policy': 'relevance-threshold', 'status': 'no_candidates',
                                  'depth': 0, 'calibration_id': None, 'estimated_precision': None},
                       channels={name: {**state, 'delivered': 0} for name, state in response.channels.items()},
                       notices=(tool_notice('corpus_index_unavailable'),))
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args()) == 0
    captured = capsys.readouterr()
    assert 'corpus_index_unavailable' not in captured.err
    assert 'Files were not searched: the file index could not be read' in captured.err
    assert 'fix: daecore doctor' in captured.err
    assert captured.out.index('Saved but not searchable yet.') < captured.out.index('No matches')
    assert '▲ No matches · 1 awaiting indexing' in captured.out


def test_unresolved_workspace_notice_names_the_disabled_workspace(monkeypatch, capsys):
    from dataclasses import replace

    from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE, unresolved_notice

    def execute(request, **_waits):
        notice = {'code': CORPUS_UNRESOLVED_CODE, 'reason': 'workspace_disabled',
                  'message': unresolved_notice('workspace_disabled', 'docs')}
        return replace(_search_response(request), notices=(notice,))

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args()) == 0
    err = capsys.readouterr().err
    assert "Searched memory only: the workspace 'docs' owning this directory is disabled" in err
    assert '`daecore enable docs` restores it' in err
    assert CORPUS_UNRESOLVED_CODE not in err and 'channel' not in err


@pytest.mark.parametrize('omitted', [3, 0])
def test_the_limit_notice_tells_a_person_to_narrow_the_query(monkeypatch, capsys, omitted):
    """The agent notice routes past the limit to browse, a tool search does not offer."""
    from dataclasses import replace

    from daecore.server.notices import tool_notice

    def execute(request, **_waits):
        notice = tool_notice('recall_limit_reached', count=omitted, limit=10)
        return replace(_search_response(request), notices=(notice,))

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args()) == 0
    err = capsys.readouterr().err
    assert ('3 more matching results not shown' if omitted
            else 'More matching results may exist') in err
    assert 'narrow or rephrase the query to see them' in err
    assert 'browse' not in err


@pytest.mark.parametrize('json_mode', [False, True])
@pytest.mark.parametrize('failure', ['deadline_exceeded', 'operation_refused', 'transport_timeout'])
def test_search_deadline_and_capacity_failures_exit_one(monkeypatch, capsys, json_mode, failure):
    from daecore.daemon.retrieval_client import DaemonRetrievalError

    message = {
        'deadline_exceeded': 'Retrieval timed out after 30 seconds. Retry once; if it repeats, run `daecore doctor`.',
        'operation_refused': 'Daecore is busy with other requests; retry shortly.',
        'transport_timeout': 'Daecore did not answer before the response deadline; the request may still be running.',
    }[failure]
    code = 'deadline_exceeded' if failure == 'transport_timeout' else failure

    def execute(request, **_waits):
        if failure == 'transport_timeout':
            raise DaemonRetrievalError(message, code=code)
        return RetrievalResponse.failure(request, mode=request.mode, error=message, code=code, retryable=True)

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args(json=json_mode)) == 1
    streams = capsys.readouterr()
    if json_mode:
        payload = json.loads(streams.out)
        assert streams.err == ''
        assert payload['ok'] is False and payload['retryable'] is True
        assert payload['mode'] == 'search' and payload['code'] == code
        assert payload['error'] == message and payload['items'] == []
    else:
        assert 'Search failed' in streams.err and message in streams.err


@pytest.mark.parametrize(('stored', 'shown'), [
    ('2. Settled decisions > 2.2 Rendering', '2. Settled decisions > 2.2 Rendering'),
    ('Verification', 'Verification'),
    # Nothing writes split counters, so a heading whose own words look like one is shown as written.
    ('part 2/3', 'part 2/3'),
    ('chunk', 'chunk'),
    ('Release > Notes (part 3/3)', 'Release > Notes (part 3/3)'),
    ('#Tags > ## Literal marks', '#Tags > ## Literal marks'),
    ('', ''),
])
def test_a_card_names_its_section_by_the_heading_titles_as_written(stored, shown):
    from daecore.cli.commands.retrieval.search import section_label

    assert section_label(stored) == shown


@pytest.mark.parametrize(('fields', 'shown'), [
    ({'recorded_at': '2026-10-20T15:04:00Z', 'time_basis': 'recorded'}, 'recorded 20 Oct 15:04'),
    ({'recorded_at': '2026-10-20T15:04:00Z', 'time_basis': 'source_written'}, 'written 20 Oct 15:04'),
    ({'recorded_at': '2026-10-18', 'time_basis': 'dated_in_document'}, 'dated 18 Oct in the document'),
    ({'recorded_at': '2026-10-18', 'time_basis': 'last_committed'}, 'last committed 18 Oct'),
    ({'recorded_at': '2026-10-20T15:04:00Z', 'time_basis': 'first_indexed'}, 'first indexed 20 Oct 15:04'),
    ({'recorded_at': None, 'time_basis': 'unknown'}, 'date unknown'),
    ({'recorded_at': 'not a date', 'time_basis': 'recorded'}, 'recorded not a date'),
])
def test_a_card_labels_its_date_by_what_the_date_is(monkeypatch, fields, shown):
    from datetime import UTC, datetime

    from daecore import term, time_utils
    from daecore.evidence_dates import date_label

    monkeypatch.setattr(time_utils, 'calendar', lambda: time_utils.UTC_CALENDAR)
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 11, 1, tzinfo=UTC))
    assert date_label(fields, term.format_when) == shown


def _notices_case():
    from daecore.inference.failures import CALLER_LIMIT_CODES, TEMPORARY_ACCELERATOR_CODES
    from daecore.server.notices import tool_notice
    from daecore.server.reads import degradation
    from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE, unresolved_notice

    memory_reasons = (degradation.MEMORY_EMBEDDER_UNAVAILABLE, degradation.MEMORY_INDEX_UNAVAILABLE,
                      'memory_store_unavailable', 'memory_context_unavailable', 'memory_record_unreadable')
    return [
        tool_notice(degradation.CORPUS_EMBEDDER_UNAVAILABLE), tool_notice(degradation.CORPUS_INDEX_UNAVAILABLE),
        tool_notice('source_index_building'),
        *(tool_notice('memory_channel_degraded', reason=reason) for reason in memory_reasons),
        *({'code': code, 'message': 'agent text'}
          for code in ('rerank-failed', 'rerank-suspended', *sorted(TEMPORARY_ACCELERATOR_CODES | CALLER_LIMIT_CODES))),
        tool_notice('recall_limit_reached', count=4, limit=20),
        {'code': CORPUS_UNRESOLVED_CODE, 'reason': 'workspace_disabled',
         'message': unresolved_notice('workspace_disabled', 'docs')},
    ]


@pytest.mark.parametrize('index', range(len(_notices_case())))
def test_every_notice_search_can_send_reads_as_plain_words(monkeypatch, capsys, index):
    """The agent notice names channels, tools and fusion order; a person reads what was searched and why."""
    from dataclasses import replace

    notice = _notices_case()[index]
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval',
                        lambda request, **_waits: replace(_search_response(request), notices=(notice,)))
    assert cmd_search(_args()) == 0
    err = capsys.readouterr().err
    assert err.count('▲') == 1
    assert 'Results may be incomplete' not in err and notice['code'] not in err
    assert not [word for word in ('channel', 'health', 'browse', 'fusion', 'lexical', 'agent text') if word in err]


def test_verbose_search_distinguishes_keyword_candidates_from_their_final_ranking(monkeypatch, capsys):
    from dataclasses import replace

    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, ranking={**response.ranking, 'reranker_state': 'served', 'pipeline': 'lexical_fallback'})

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args(verbose=True)) == 0
    assert 'keywords, then reranked' in capsys.readouterr().out


@pytest.mark.parametrize('verbose', [False, True])
def test_a_failed_reranker_is_told_once(monkeypatch, capsys, verbose):
    """The failed reranker leaves its cards unestimated and in search order: one row says so, with its cause
    code under -v, instead of a generic row beside each model notice."""
    from dataclasses import replace

    from daecore.server.notices import tool_notice

    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, selection={**response.selection, 'status': 'ranking_degraded'},
                       ranking={**response.ranking, 'reranker_state': 'degraded', 'pipeline': 'hybrid_fusion'},
                       notices=({'code': 'gpu_memory_insufficient', 'message': 'agent text'},
                                tool_notice('gpu_memory_insufficient', reason='reduced quality')))

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args(verbose=verbose)) == 0
    captured = capsys.readouterr()
    rows = [line for line in (captured.out + captured.err).splitlines() if line.startswith('  ▲')]
    assert rows == ['  ▲ Reranking failed: matches are in search order'
                    + (' — gpu_memory_insufficient' if verbose else '')]
    assert 'usefulness estimate unavailable' in captured.out
    assert ('reranker  failed' in captured.out) is verbose


@pytest.mark.parametrize('verbose', [False, True])
def test_a_device_too_slow_to_rerank_is_not_told_as_a_failure(monkeypatch, capsys, verbose):
    """No model failed: the device could not rerank in the time a search has, and one row says that."""
    from dataclasses import replace

    from daecore.retrieval.reranking import RerankDegradation

    slow = RerankDegradation(code='rerank_time_limited', reason='out of time', provider='CPUExecutionProvider')

    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, selection={**response.selection, 'status': 'ranking_degraded'},
                       ranking={**response.ranking, 'reranker_state': 'time_limited', 'pipeline': 'hybrid_fusion'},
                       notices=({'code': slow.code, 'message': slow.message},))

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args(verbose=verbose)) == 0
    captured = capsys.readouterr()
    rows = [line for line in (captured.out + captured.err).splitlines() if line.startswith('  ▲')]
    assert rows == ['  ▲ Reranking did not fit in the time a search allows on this device: matches are in search '
                    'order' + (' — rerank_time_limited' if verbose else '')]
    assert 'failed' not in captured.out + captured.err
    assert ('reranker  not finished: too slow for the time limit' in captured.out) is verbose


def test_a_search_reranked_from_its_top_candidates_says_so(monkeypatch, capsys):
    from dataclasses import replace

    from daecore.server.notices import tool_notice

    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, ranking={**response.ranking, 'reranker_state': 'partial'},
                       notices=(tool_notice('ranking_partial', count=30, limit=50),))

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args()) == 0
    captured = capsys.readouterr()
    rows = [line for line in (captured.out + captured.err).splitlines() if line.startswith('  ▲')]
    assert '  ▲ Reranked only the top candidates: this device could not rerank them all in time' in rows
    assert 'failed' not in captured.out + captured.err and 'may be incomplete' not in captured.err


def test_an_unknown_notice_is_told_by_its_code(monkeypatch, capsys):
    from dataclasses import replace

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', lambda request, **_waits: replace(
        _search_response(request), notices=({'code': 'new_fault', 'message': 'Agent wording.'},)))
    assert cmd_search(_args()) == 0
    err = capsys.readouterr().err
    assert '▲ Results may be incomplete — new_fault' in err and 'Agent wording' not in err


def test_no_match_is_one_closing_line(monkeypatch, capsys):
    from dataclasses import replace

    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, items=(), selection={**response.selection, 'status': 'no_candidates', 'depth': 0},
                       channels={name: {**state, 'delivered': 0} for name, state in response.channels.items()})

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args()) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 1 and lines[0].startswith('✓ No matches · ')


@pytest.mark.parametrize('code', ['invalid_request', 'invalid_reference'])
def test_a_refused_request_reads_as_a_usage_error(monkeypatch, capsys, code):
    """Daecore refused the request as written, so it reads as a refusal before sending would: exit 2 with
    the help pointer, not a failed search."""
    inspect = code == 'invalid_reference'

    def execute(request, **_waits):
        return RetrievalResponse.failure(request, mode=request.mode, error='nothing you can read has this id',
                                         code=code)

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    args = _args(query=None, inspect='mem_' + 'z' * 8) if inspect else _args()
    assert cmd_search(args) == 2
    err = capsys.readouterr().err
    assert '✗ nothing you can read has this id' in err and 'daecore search --help' in err
    assert 'failed' not in err


def test_an_inspection_failure_names_inspection(monkeypatch, capsys):
    from daecore.daemon.retrieval_client import DaemonRetrievalError

    def execute(request, **_waits):
        return RetrievalResponse.failure(request, mode=request.mode, error='Daecore is busy; retry shortly.',
                                         code='operation_refused', retryable=True)

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args(query=None, inspect='mem_' + 'z' * 8)) == 1
    assert '✗ Inspection failed — Daecore is busy; retry shortly.' in capsys.readouterr().err

    def unavailable(request, **_waits):
        raise DaemonRetrievalError('CLI search requires the local authenticated Daecore service; remove '
                                   'DAECORE_DAEMON_URL and retry', code='explicit_daemon_url_unsupported',
                                   retryable=False)

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', unavailable)
    assert cmd_search(_args()) == 1
    err = capsys.readouterr().err
    # Its message names its own remedy, so no second one follows.
    assert '✗ Search unavailable — CLI search requires' in err and 'fix:' not in err


def test_a_failed_reranker_without_results_is_still_told(monkeypatch, capsys):
    """With no results there is no order to tell, so the model's notice keeps its own row and the search closes
    with attention instead of a clean no-match."""
    from dataclasses import replace

    def execute(request, **_waits):
        response = _search_response(request)
        return replace(response, items=(), selection={**response.selection, 'status': 'no_candidates', 'depth': 0},
                       channels={name: {**state, 'delivered': 0} for name, state in response.channels.items()},
                       ranking={**response.ranking, 'reranker_state': 'degraded'},
                       notices=({'code': 'rerank-suspended', 'message': 'agent text'},))

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args()) == 0
    captured = capsys.readouterr()
    assert '▲ A model failed during this search: results may be less relevant' in captured.err
    assert 'Reranking failed' not in captured.out
    assert '▲ No matches' in captured.out
