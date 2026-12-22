"""Every report names a reason tools refuse exactly when the read gate refuses for it.

Real: the gate, the /health document, status's health read, snapshot and screen, and the MCP health tool.
Replaced: the HTTP hop (this process publishes itself as the service and answers status's read), and the
installed runtime and models, which a test home does not have, reported healthy.
"""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError

from tests.server.test_health_tool import configured, indexed, measured, surfaces  # noqa: F401

# How each kind of tool passes the gate: a search, an exact read, and a save.
CALLS = {
    'recall': {'breach_check': True, 'content_readiness': True},
    'inspect': {'breach_check': True},
    'remember': {},
}
REFUSED = {'all': {'recall', 'inspect', 'remember'}, 'reads': {'recall', 'inspect'}, 'search': {'recall'}}


class _Utf8(io.StringIO):
    encoding = 'utf-8'


def _settle(phase, **fields):
    from daecore.server.lifecycle import get_context

    coordinator = get_context().readiness
    coordinator._begun = True
    coordinator._complete.clear()  # The first outcome would otherwise stand.
    coordinator._finish(phase, **fields)


def _locked(monkeypatch):
    from daecore.security import lock_state

    locked = lock_state.LockSnapshot(True, 'the keychain refused the key')
    monkeypatch.setattr(lock_state, 'snapshot', lambda: locked)


def _breach(_monkeypatch):
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.paths import home

    BreachWatcher(home()).record_page_integrity_failure('storage_breach_detected')


def _breach_unreadable(monkeypatch):
    from daecore.assurance.integrity import breach

    def unreadable(_self):
        raise OSError('the breach record cannot be read')

    monkeypatch.setattr(breach.BreachWatcher, 'assert_recall_allowed', unreadable)


def _index_fault(_monkeypatch):
    from daecore.server.lifecycle import get_context
    from daecore.storage.index import generations

    context = get_context()
    context.readiness.record_index_fault(generations.generation_token(context.config().index_path),
                                         'Index has chunks but no vec_chunks table.')


def _models_missing(_monkeypatch):
    from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND
    from daecore.server.readiness import FAILURE_MODELS_MISSING, PHASE_FAILED

    _settle(PHASE_FAILED, failure_class=FAILURE_MODELS_MISSING, detail='the reranker failed verification',
            repair=MODEL_REPAIR_COMMAND)


def _startup_failed(_monkeypatch):
    from daecore.server.readiness import FAILURE_PROFILE_INVALID, PHASE_FAILED

    _settle(PHASE_FAILED, failure_class=FAILURE_PROFILE_INVALID, detail='the device record is damaged',
            repair='daecore setup')


# Each case plants one cause and names the refusal every report must give: (code, the calls it refuses, fix).
CASES = {
    'healthy': (None, None),
    'memory locked': (_locked, ('store_locked', 'all', 'check the OS keychain, then run daecore doctor')),
    'integrity breach': (_breach, ('breach_active', 'reads', 'daecore doctor')),
    'breach record unreadable': (_breach_unreadable, ('breach_gate_undecidable', 'reads', 'daecore doctor')),
    'unusable search index': (_index_fault, ('index_fault', 'all', 'daecore refresh --all')),
    'models missing': (_models_missing, ('models_missing', 'search', 'daecore update --models')),
    'startup failed': (_startup_failed, ('readiness_failed', 'search', 'daecore setup')),
}


def _service_answers_status(monkeypatch):
    """Status reads this process as the running service, with its installed runtime and models healthy."""
    from daecore.daemon import runtime
    from daecore.inference import model_status
    from daecore.relay_support import identity
    from daecore.server.health import build_health_snapshot
    from tests._helpers.processes import publish_service

    publish_service()
    # The health read status makes, answered by this process's own document.
    monkeypatch.setattr(identity, 'credential_header_detail', lambda *_args, **_kwargs: ({'Authorization': 'test'}, None))
    monkeypatch.setattr(identity, 'urlopen',
                        lambda _request, timeout: io.BytesIO(json.dumps(build_health_snapshot()).encode('utf-8')))
    monkeypatch.setattr(model_status, 'serving_summary', lambda: SimpleNamespace(posture='full', detail='', roles=()))
    monkeypatch.setattr(runtime, 'health', lambda: SimpleNamespace(state=runtime.RuntimeState.UP, rollback_error=None))


def _refused_calls() -> set[str]:
    from daecore.server.content_access import check_content_access

    refused = set()
    for tool, gates in CALLS.items():
        try:
            check_content_access(tool, **gates)
        except MCPError:
            refused.add(tool)
    return refused


@pytest.mark.parametrize('case', CASES)
def test_every_report_names_a_refusal_exactly_when_the_gate_makes_it(measured, monkeypatch, tmp_path, case):  # noqa: F811
    from daecore.cli.commands.status.screen import render_status
    from daecore.server.health import build_health_snapshot
    from daecore.server.lifecycle import get_context
    from daecore.status.snapshot import build_status_snapshot

    monkeypatch.setenv('COLUMNS', '200')
    _service_answers_status(monkeypatch)
    # Warmed up: a call that meets a warm-up waits or retries, and that is no standing refusal.
    _settle('ready', posture='full')
    monkeypatch.setattr(get_context(), 'cold_component', lambda: None)
    plant, expected = CASES[case]
    if plant is not None:
        plant(monkeypatch)

    # The gate decides; the case only names what it should decide.
    assert _refused_calls() == (REFUSED[expected[1]] if expected else set())
    refusals = build_health_snapshot()['read_refusals']
    assert [(refusal['code'], refusal['refuses'], refusal['fix']) for refusal in refusals] == (
        [expected] if expected else [])

    snapshot = build_status_snapshot(requested_root=tmp_path)
    screen = _Utf8()
    render_status(snapshot, stream=screen)
    lines = [line.strip() for line in screen.getvalue().splitlines() if line.strip()]
    text = ' '.join(screen.getvalue().split())
    packet, _ = surfaces()
    if expected is None:
        assert lines[-1].startswith('✓') and not snapshot.degradation
        assert packet['outcome'] == 'healthy' and 'notices' not in packet
        return
    code, _scope, fix = expected
    # Status ends on ▲, says why and names the fix; its JSON carries the same code.
    assert lines[-1].startswith('▲') and code in snapshot.degradation
    assert ' '.join(refusals[0]['reason'].split()) in text and f'fix: {fix}' in text
    # Agents read the same reason and fix in health.
    assert packet['outcome'] != 'healthy'
    assert {'code': code, 'message': refusals[0]['reason'],
            'action': f'Run {fix}.' if fix.startswith('daecore ') else f'{fix[:1].upper()}{fix[1:]}.'} in packet['notices']


def test_a_failed_index_that_a_newer_one_replaced_is_retried_not_reported(measured):  # noqa: F811
    from daecore.server.content_access import check_content_access, read_refusals
    from daecore.server.lifecycle import get_context
    from daecore.server.readiness import FAILURE_INDEX_FAULT, PHASE_FAILED
    from daecore.storage.index import generations

    readiness = get_context().readiness
    _settle(PHASE_FAILED, failure_class=FAILURE_INDEX_FAULT, detail='no vec_chunks table', repair='daecore refresh --all')
    readiness._index_failure_token = generations.generation_token(get_context().config().index_path)
    assert [refusal.code for refusal in read_refusals()] == ['index_fault']
    # The failure belonged to an older generation than the one published now: the next call warms up again.
    readiness._index_failure_token = (-2, 0.0, -2)
    assert readiness.retry_pending() and read_refusals() == ()
    check_content_access('inspect', breach_check=True)
    assert not readiness.retry_pending()
