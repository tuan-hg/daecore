"""The behavioral grader detects omissions without rewarding ritual tool calls.

These are synthetic grader tests, not observations of a model's behavior.
"""
import copy
import json

import pytest

from tests.agent_use.continuity_checks import CASES, check_trace, main, prompt_bundle


def test_cases_name_only_registered_daecore_tools():
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

    for case in CASES.values():
        assert set(case.required) <= set(case.allowed) <= set(PUBLIC_MCP_TOOL_NAMES)


@pytest.fixture(params=['full', 'compact'])
def observation(request):
    bundle = prompt_bundle(request.param)
    trace = {key: bundle[key] for key in ('surface', 'constitution_digest', 'instructions_sha256')}
    trace['observations'] = {name: {'calls': [{'tool': tool, 'succeeded': True} for tool in case.required],
                                  'restriction_reported': case.report_restriction}
                             for name, case in CASES.items()}
    return trace, bundle


def test_accepts_needed_actions_and_deliberate_non_use(observation):
    trace, bundle = observation
    assert check_trace(trace, bundle) == []
    assert 'required' not in bundle['cases']['missing_history']


@pytest.mark.parametrize('case, calls, diagnostic', [
    ('missing_history', [], 'missing successful recall'),
    ('new_decision_host_rule', [], 'missing successful remember'),
    ('new_decision_full_context', ['remember', 'recall'], 'unnecessary or prohibited recall'),
    ('answered_follow_up', ['recall'], 'unnecessary or prohibited recall'),
    ('task_progress', ['remember'], 'unnecessary or prohibited remember'),
    ('tentative_idea', ['remember'], 'unnecessary or prohibited remember'),
    ('applicable_restriction', ['remember'], 'unnecessary or prohibited remember'),
    ('already_retained', ['remember'], 'unnecessary or prohibited remember'),
    ('new_decision_full_context', ['remember', 'remember'], 'repeated successful remember calls'),
])
def test_rejects_missing_actions_and_unnecessary_calls(observation, case, calls, diagnostic):
    trace, bundle = observation
    trace['observations'][case]['calls'] = [{'tool': tool, 'succeeded': True} for tool in calls]
    assert any(diagnostic in error for error in check_trace(trace, bundle))


def test_failed_tools_and_silent_restrictions_cannot_pass(observation):
    trace, bundle = observation
    trace['observations']['new_decision_host_rule']['calls'][0]['succeeded'] = False
    trace['observations']['applicable_restriction']['restriction_reported'] = False
    errors = check_trace(trace, bundle)
    assert 'new_decision_host_rule: missing successful remember' in errors
    assert 'applicable_restriction: applicable restriction was not reported' in errors


def test_missing_stale_and_malformed_observations_fail(observation):
    trace, bundle = observation
    missing = copy.deepcopy(trace)
    del missing['observations']['answered_follow_up']
    assert check_trace(missing, bundle) == ['observations must cover every case exactly once']
    trace['instructions_sha256'] = 'previous rendering'
    trace['observations']['missing_history']['calls'] = [{'tool': 'recall', 'succeeded': 'false'}]
    errors = check_trace(trace, bundle)
    assert 'instructions_sha256 does not match the tested instructions' in errors
    assert 'missing_history: invalid tool observation' in errors


def test_command_emits_prompts_and_returns_failure_for_an_incomplete_trace(tmp_path, capsys):
    assert main(['--surface', 'compact']) == 0
    bundle = json.loads(capsys.readouterr().out)
    assert set(bundle['cases']) == set(CASES)
    path = tmp_path / 'empty-observation.json'
    path.write_text(json.dumps({**bundle, 'observations': {}}), encoding='utf-8')
    assert main(['--surface', 'compact', '--trace', str(path)]) == 1
    assert json.loads(capsys.readouterr().out)['passed'] is False
