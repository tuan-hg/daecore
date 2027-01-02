"""Report cold recall failures without publishing server messages or inventing route results."""
import json
from types import SimpleNamespace

import pytest
from installation_verifier import daemon_readiness, mcp_probe, runner
from installation_verifier.receipt import STATUS_FAILED, STATUS_NOT_RUN, Receipt
from mcp.shared.exceptions import MCPError


@pytest.mark.parametrize(('code', 'warming'), [(-32037, True), (-32603, False)])
def test_first_call_refusal_keeps_the_cause_and_leaves_routes_unrun(tmp_path, monkeypatch, code, warming):
    progress = mcp_probe._initial_result('recall')
    progress.update(initialized=True, required_tools_present=True, first_call_started=1)
    error = MCPError(code, 'private message', {'code': 'models_warming' if warming else 'internal_error',
                                               'reason': 'private detail', 'cold_component': 'reranker'})
    failure = ExceptionGroup('transport', [ExceptionGroup('session', [error])])
    payload = mcp_probe._failed_result(progress, failure)
    assert 'private' not in json.dumps(payload)

    receipt = Receipt(
        path=tmp_path / 'receipt.json', profile='release', run_id='failed-probe',
        started_at='2026-12-11T00:00:00Z', roles={},
        required_scenarios=('first_mcp_recall', 'unauthenticated_routes_refused'),
    )
    drive = runner.Runner(SimpleNamespace(port=61234), receipt)
    calls = []

    def probe(**kwargs):
        calls.append(kwargs['first_call'])
        return runner.Outcome(('python', 'mcp_probe.py'), 1, json.dumps(payload), '', 12.0), payload

    monkeypatch.setattr(drive, 'probe_mcp', probe)
    monkeypatch.setattr(drive, 'installed_transport_contract', lambda: {})
    monkeypatch.setattr(daemon_readiness, 'port_settles', lambda *_a, **_kw: False)
    passed, result = daemon_readiness.record_cold_mcp_recall(drive, bank_cold=True, first_call='recall')
    assert not passed and calls == ['recall']
    assert not daemon_readiness.record_unauthenticated_route_sweep(drive, result)
    assert receipt.finish(finished_at='2026-12-11T00:01:00Z') == STATUS_FAILED
    steps = {step['name']: step for step in receipt.payload['steps']}
    first = steps['first_mcp_recall']
    assert first['status'] == STATUS_FAILED
    assert first['data']['first_call_completed'] == 0
    assert first['data']['error_type'] == 'MCPError'
    assert first['data']['first_call_error_code'] == code
    assert str(code) in first['detail']
    assert ('warming' in first['detail']) is warming
    assert first['data'].get('cold_component') == ('reranker' if warming else None)
    assert ('reranker' in first['detail']) is warming
    routes = steps['unauthenticated_routes_refused']
    assert routes['status'] == STATUS_NOT_RUN
    assert 'mismatched' not in routes.get('data', {})
    assert not receipt.payload['scenario_coverage']['complete']
    receipt.close()


@pytest.mark.parametrize('component', ['recall-path', 'private detail', ['private detail']])
def test_warming_report_only_names_known_components(component):
    progress = mcp_probe._initial_result('recall')
    progress['first_call_started'] = 1
    error = MCPError(-32037, 'private message', {'code': 'models_warming', 'cold_component': component})
    payload = mcp_probe._failed_result(progress, error)
    assert 'private' not in json.dumps(payload)
    assert payload.get('cold_component') == ('recall-path' if component == 'recall-path' else None)


def test_independent_failures_do_not_get_reported_as_one_cause():
    failure = ExceptionGroup('several errors', [TimeoutError(), ValueError()])
    result = mcp_probe._failed_result(mcp_probe._initial_result('recall'), failure)
    assert result['error_type'] == 'ExceptionGroup'
    assert 'first_call_error_code' not in result
