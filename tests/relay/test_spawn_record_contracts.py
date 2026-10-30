"""Spawn record consumers keep final results distinct from custody claims."""
from __future__ import annotations

import json
import subprocess

import pytest

from daecore.relay_support import spawn_tracking
from tests.relay._support import load_relay


@pytest.fixture(params=['package', 'standalone'])
def owner(request):
    return spawn_tracking if request.param == 'package' else load_relay('spawn_record_contracts')


@pytest.mark.parametrize(('field', 'value'), [
    ('schema', True), ('schema', 1.0), ('schema', 2),
    ('pid', True), ('pid', 0), ('pid', -1), ('pid', '1'),
    ('outcome', 'pending'), ('outcome', ['failed']), ('extra', None),
])
def test_invalid_final_fields_never_claim_peer_or_terminal_evidence(owner, field, value):
    attempt = owner.DaemonSpawnAttempt({})
    payload = {'schema': 1, 'attempt': attempt.identity, 'outcome': 'peer-startup', 'pid': 123}
    payload[field] = value
    encoded = json.dumps(payload).encode('utf-8')
    try:
        attempt.path.write_bytes(encoded)
        assert attempt.outcome() is None
        assert attempt.path.read_bytes() == encoded
    finally:
        attempt.close()


@pytest.mark.parametrize('children', [
    None, {}, [None], [{'pid': True, 'start': None}], [{'pid': 0, 'start': None}],
    [{'pid': 1, 'start': 123}], [{'pid': 1, 'start': None, 'extra': True}],
    [{'pid': 1, 'start': None}] * 129,
])
def test_invalid_custody_refuses_dispatch_without_changing_the_record(owner, monkeypatch, children):
    env = {}
    attempt = owner.DaemonSpawnAttempt(env)
    state = json.loads(attempt.state_path.read_text(encoding='utf-8'))
    state['children'] = children
    encoded = json.dumps(state).encode('utf-8')
    monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_k: pytest.fail('invalid custody dispatched a child'))
    try:
        attempt.state_path.write_bytes(encoded)
        with pytest.raises(OSError, match='daemon spawn attempt was cancelled or released'):
            owner.tracked_daemon_popen(['unused-daemon'], env=env)
        assert attempt.state_path.read_bytes() == encoded
    finally:
        attempt.close()
