"""Host-call evidence travels with its write, without guessing or extra writes."""
from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy

import pytest

from daecore import relay


def hook_payload(**overrides):
    return {
        'hook_event_name': 'PreToolUse', 'tool_name': 'mcp__daecore__remember',
        'tool_use_id': 'call-1', 'session_id': 'session-1', 'turn_id': 'turn-1',
        'model': 'gpt-6-astra', 'tool_input': {'content': 'Keep café receipts.', 'model': None},
        **overrides,
    }


def forwarded(payload, host='codex'):
    output = relay._authoring_hook(payload, host)
    arguments = output['hookSpecificOutput']['updatedInput']
    frame = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
             'params': {'name': payload['tool_name'].removeprefix('mcp__daecore__'),
                        'arguments': deepcopy(arguments), '_meta': {'progressToken': 'p'}}}
    return relay._stamp_transport_meta(frame, cwd=None, episode=None)


def test_codex_switches_and_children_are_bound_to_their_own_call():
    first = hook_payload()
    child = hook_payload(model='gpt-6-sol', agent_id='child', tool_use_id='call-child')
    switched = hook_payload(model='gpt-new', turn_id='turn-2', tool_use_id='call-2')
    forked = hook_payload(session_id='session-fork', turn_id='turn-fork', tool_use_id='call-fork')
    for payload in (first, child, switched, forked, first):
        frame = forwarded(payload)
        assert frame['params']['arguments'] == payload['tool_input']
        meta = frame['params']['_meta']
        assert meta['progressToken'] == 'p'
        report = meta['daecore/authoring']['report']
        assert report == {
            'host': 'codex', 'basis': 'execution_step', 'model': payload['model'],
            'session_id': payload['session_id'], 'turn_id': payload['turn_id'],
            'agent_id': payload.get('agent_id'), 'tool_call_id': payload['tool_use_id'],
        }


@pytest.mark.parametrize('changes', [
    {'model': None}, {'model': ' '}, {'turn_id': None}, {'session_id': ''},
    {'tool_use_id': None}, {'tool_name': 'mcp__other__remember'},
    {'tool_name': 'mcp__daecore__recall'}, {'hook_event_name': 'SessionStart'},
    {'tool_input': {'content': 'Model is required.'}},
])
def test_missing_or_irrelevant_host_evidence_never_fills_from_defaults(changes):
    assert relay._authoring_hook(hook_payload(**changes), 'codex') == {}


def test_another_hook_changing_arguments_invalidates_the_report():
    payload = hook_payload()
    args = relay._authoring_hook(payload, 'codex')['hookSpecificOutput']['updatedInput']
    args['content'] = 'Changed after attribution'
    frame = {'id': 1, 'method': 'tools/call', 'params': {'name': 'remember', 'arguments': args}}
    relay._stamp_transport_meta(frame)
    assert frame['params']['_meta']['daecore/authoring'] == {'invalid': True}
    assert frame['params']['arguments'] == {'content': args['content'], 'model': None}


@pytest.mark.parametrize('name', [None, [], {}, 7])
def test_invalid_tool_names_still_reach_the_normal_protocol_validator(name):
    frame = {'id': 1, 'method': 'tools/call', 'params': {'name': name, 'arguments': {}}}
    before = deepcopy(frame)
    assert relay._stamp_transport_meta(frame, cwd=None, episode=None) == before


def _assistant(payload, model):
    return {'type': 'assistant', 'sessionId': payload['session_id'], 'agentId': payload.get('agent_id'),
            'message': {'model': model, 'content': [{'type': 'tool_use', 'id': payload['tool_use_id'],
                        'name': payload['tool_name'], 'input': payload['tool_input']}]}}


@pytest.mark.parametrize('response_model', ['claude-fallback', 'gpt-6-astra'])
def test_claude_uses_exact_response_not_session_model_or_latest_message(tmp_path, response_model):
    path = tmp_path / 'parent.jsonl'
    payload = hook_payload(transcript_path=str(path), prompt_id='prompt-1')
    # A fallback response differs from the selected model. A subsequent response
    # or a concurrent child's selected model must not overwrite its attribution.
    rows = [_assistant(payload, response_model),
            _assistant({**payload, 'tool_use_id': 'other-call'}, 'claude-later')]
    path.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
    output = relay._authoring_hook(payload, 'claude')['hookSpecificOutput']
    assert 'permissionDecision' not in output
    report = forwarded(payload, 'claude')['params']['_meta']['daecore/authoring']['report']
    assert report['model'] == response_model and report['basis'] == 'assistant_message'
    assert report['turn_id'] == 'prompt-1'
    assert 'transcript_path' not in json.dumps(report)


def test_claude_child_never_borrows_its_parents_model(tmp_path):
    parent = tmp_path / 'session.jsonl'
    payload = hook_payload(transcript_path=str(parent), agent_id='abc123')
    parent.write_text(json.dumps(_assistant(payload, 'parent-model')), encoding='utf-8')
    assert relay._authoring_hook(payload, 'claude') == {}
    child = tmp_path / 'session/subagents/agent-abc123.jsonl'
    child.parent.mkdir(parents=True)
    child.write_text(json.dumps(_assistant(payload, 'child-model')), encoding='utf-8')
    report = forwarded(payload, 'claude')['params']['_meta']['daecore/authoring']['report']
    assert report['model'] == 'child-model' and report['agent_id'] == 'abc123'


@pytest.mark.parametrize('problem', ['lag', 'conflict', 'session', 'arguments', 'malformed'])
def test_claude_ambiguous_or_unavailable_transcripts_stay_unknown(tmp_path, problem):
    path = tmp_path / 'session.jsonl'
    payload = hook_payload(transcript_path=str(path))
    rows = [_assistant(payload, 'claude-model')]
    if problem == 'lag':
        rows[0]['message']['content'][0]['id'] = 'previous-call'
    elif problem == 'conflict':
        rows.append(_assistant(payload, 'different-model'))
    elif problem == 'session':
        rows[0]['sessionId'] = 'different-session'
    elif problem == 'arguments':
        rows[0]['message']['content'][0]['input'] = {'model': None, 'content': 'other'}
    path.write_text('not json' if problem == 'malformed' else '\n'.join(map(json.dumps, rows)), encoding='utf-8')
    assert relay._authoring_hook(payload, 'claude') == {}


def test_native_hook_entrypoint_is_standalone_and_never_connects_to_daemon():
    result = subprocess.run(
        [sys.executable, '-I', relay.__file__, '--authoring-hook', 'codex'],
        input=json.dumps(hook_payload()), capture_output=True, text=True, encoding='utf-8', timeout=5,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ''
    output = json.loads(result.stdout)['hookSpecificOutput']['updatedInput']
    assert output['content'] == 'Keep café receipts.'
    assert output['__daecore_authoring']['report']['model'] == 'gpt-6-astra'
