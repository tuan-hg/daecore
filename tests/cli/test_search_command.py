from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.cli.retrieval_commands.search import cmd_search
from daecore.retrieval.contracts import RetrievalResponse


def _response(request, *, items, **kwargs):
    return RetrievalResponse.success_search(
        request, items=items, pending=[],
        selection={'policy': 'relevance-threshold', 'status': 'calibration_unavailable',
                   'depth': len(items), 'calibration_id': None, 'estimated_precision': None}, **kwargs,
    )


def test_inspection_renderer_tolerates_optional_continuity_details() -> None:
    from daecore.cli.retrieval_commands.inspection import render_inspection_markdown

    rendered = render_inspection_markdown({
        'id': 'mem_' + 'a' * 64,
        'lane': 'owned_memory',
        'record': {
            'current': True,
            'revision_identity': 'b' * 64,
            'kind': 'memory',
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


def _search_response(request):
    return _response(
        request,
        items=[{
            'reference': 'mem_' + 'a' * 64,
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
            'lifecycle': {'attention': 'active'},
            'annotations': [],
            'evidence': {},
            'fused_rank': 0,
            'hybrid_rank': 0,
            'usefulness_probability': None, 'selection_confident': False,
            'search_text_id': None, 'provenance': [], 'provenance_count': 1,
            'original_length': 41, 'truncated': False,
            'created_at': None, 'revised_at': None,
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
                'attempted': True, 'delivered': 0, 'degraded': False, 'reason': None,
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

    def execute(request):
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


def test_json_search_emits_exactly_one_versioned_object(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        'daecore.daemon.retrieval_client.execute_daemon_retrieval',
        lambda request: _search_response(request),
    )

    assert cmd_search(_args(json=True)) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload['schema_version'] == 4
    assert payload['mode'] == 'search'
    assert payload['items'][0]['reference'] == 'mem_' + 'a' * 64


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
        (
            {'result_type': 'memory', 'workspace': ['repo']},
            'workspace selection applies only',
        ),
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
        lambda _request: pytest.fail('invalid usage must not demand-start the daemon'),
    )

    assert cmd_search(_args(**updates)) == 2
    assert expected in capsys.readouterr().err


def test_identity_shaped_query_is_not_reinterpreted_as_inspection(monkeypatch) -> None:
    seen = []

    def execute(request):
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
        lambda _request: pytest.fail('invalid usage must not demand-start the daemon'),
    )

    assert cmd_search(_args(json=True, result_type='memory', workspace=['repo'])) == 2

    streams = capsys.readouterr()
    payload = json.loads(streams.out)
    assert streams.err == ''
    assert payload['schema_version'] == 4
    assert payload['ok'] is False
    assert payload['code'] == 'invalid_request'


def test_search_prints_the_selected_passage_without_a_second_length_cap(monkeypatch, capsys):
    from dataclasses import replace

    full = 'The complete selected passage. ' * 35

    def execute(request):
        response = _search_response(request)
        item = {**response.items[0], 'excerpt': full, 'original_length': len(full)}
        return replace(response, items=(item,))

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    assert cmd_search(_args()) == 0
    output = capsys.readouterr().out
    assert full in output
    assert 'confidence unavailable' in output


def test_inspection_renders_retained_predecessors(tmp_path, canonical_store_authority):
    from contextlib import closing
    from datetime import UTC, datetime, timedelta

    from daecore.cli.retrieval_commands.inspection import render_inspection_markdown
    from daecore.memory.correction import supersede_record
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.store import MemoryStore

    at = datetime(2026, 1, 1, tzinfo=UTC)
    with closing(MemoryStore(tmp_path, encryption_key=b'r' * 32)) as store:
        prior = store.remember('Original wording.', now=at).record
        winner = store.remember('Corrected wording.', now=at + timedelta(seconds=1)).record
        supersede_record(store, prior.id, winner=winner, reason='Corrected.', now=at + timedelta(seconds=2))
        rendered = render_inspection_markdown(inspect_evidence(winner.id, store=store))
    assert 'predecessor' in rendered and 'superseded_at' in rendered
    assert '2026-01-01T00:00:02' in rendered
