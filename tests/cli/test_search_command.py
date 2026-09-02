from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.cli.retrieval_commands.search import cmd_search
from daecore.retrieval.contracts import RetrievalResponse


def test_inspection_renderer_tolerates_optional_continuity_details() -> None:
    from daecore.cli.retrieval_commands.inspection import render_inspection_markdown

    rendered = render_inspection_markdown({
        'reference': 'mem_' + 'a' * 64,
        'lane': 'owned_memory',
        'record': {
            'current': True,
            'revision_identity': 'b' * 64,
            'kind': 'memory',
            'origin': 'authored',
            'origin_subtype': 'continuity-transfer',
            'standing': 'owned',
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
        'limit': None,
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
    return RetrievalResponse.success_search(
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
            'standing': 'owned',
            'lifecycle': {'attention': 'active'},
            'continuity_cue': 'short-term · active',
            'annotations': [],
            'evidence': {},
            'fused_rank': 0,
            'hybrid_rank': 0,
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

    assert cmd_search(_args(limit=7, workspace='daecore')) == 0

    assert seen[0].limit == 7
    assert seen[0].workspace == 'daecore'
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
    assert payload['schema_version'] == 1
    assert payload['mode'] == 'search'
    assert payload['items'][0]['reference'] == 'mem_' + 'a' * 64


@pytest.mark.parametrize(
    'updates, expected',
    [
        ({'query': None}, 'provide a query or --inspect'),
        ({'inspect': 'mem_' + 'a' * 64}, 'not both'),
        (
            {'query': None, 'inspect': 'mem_' + 'a' * 64, 'limit': 10},
            '--inspect does not accept --limit',
        ),
        ({'include_bodies': True}, 'require --inspect'),
        (
            {'result_type': 'memory', 'workspace': 'repo'},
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

    assert cmd_search(_args(json=True, result_type='memory', workspace='repo')) == 2

    streams = capsys.readouterr()
    payload = json.loads(streams.out)
    assert streams.err == ''
    assert payload['schema_version'] == 1
    assert payload['ok'] is False
    assert payload['code'] == 'invalid_request'
