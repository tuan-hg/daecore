"""Convergence admission follows the original coordinator's held OS lock."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from daecore.daemon.update import ownership as update_ownership
from daecore.held_lock import hold_file_lock
from daecore.lifecycle_gate import process_start_identity
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import no_window_kwargs
from tests._helpers.handoffs import capture_handoffs

pytestmark = pytest.mark.ci


def test_owner_proof_survives_intended_children_but_not_lock_release(monkeypatch):
    path = update_ownership.update_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps({'pid': os.getpid(), 'state': 'active'}).encode())
    with path.open('r+b') as handle, hold_file_lock(handle):
        proof = update_ownership.update_convergence_environment()
        assert set(proof) == {update_ownership.UPDATE_CONVERGENCE_ENV_VAR}
        monkeypatch.setenv(update_ownership.UPDATE_CONVERGENCE_ENV_VAR, proof[update_ownership.UPDATE_CONVERGENCE_ENV_VAR])
        capture_handoffs(monkeypatch)
        assert update_ownership.update_convergence_owner() == (os.getpid(), process_start_identity(os.getpid()))
        script = ('import json; from daecore.relay_support.environment import capture_handoffs; '
                  'capture_handoffs(); from daecore.daemon.update.ownership import update_convergence_environment; '
                  'print(json.dumps(update_convergence_environment()))')
        child = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=20,
                               env=child_environment(handoff=proof), **no_window_kwargs())
        assert child.returncode == 0, child.stderr
        assert json.loads(child.stdout) == proof
    assert update_ownership.update_convergence_owner() is None


@pytest.mark.parametrize('fault', ['bare-marker', 'malformed', 'deep', 'wrong-home', 'wrong-pid',
                                 'wrong-start', 'idle', 'notice-only', 'unlocked'])
def test_ambient_convergence_value_grants_nothing(monkeypatch, fault):
    path = update_ownership.update_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps({'pid': os.getpid(), 'state': 'active'}).encode())
    with path.open('r+b') as handle, hold_file_lock(handle):
        proof = json.loads(update_ownership.update_convergence_environment()[update_ownership.UPDATE_CONVERGENCE_ENV_VAR])
        state = {'pid': os.getpid(), 'state': 'active'}
        if fault == 'wrong-home':
            proof['home'] += '/other'
        elif fault == 'wrong-pid':
            proof['pid'] += 1
        elif fault == 'wrong-start':
            proof['start'] = 'wrong'
        elif fault == 'idle':
            state['state'] = 'idle'
        elif fault == 'notice-only':
            state['purpose'] = 'release-notice'
        handle.seek(0)
        handle.write(json.dumps(state).encode())
        handle.truncate()
        handle.flush()
        raw = {'bare-marker': '1', 'malformed': '{', 'deep': '[' * 16000}.get(fault, json.dumps(proof))
        monkeypatch.setenv(update_ownership.UPDATE_CONVERGENCE_ENV_VAR, raw)
        capture_handoffs(monkeypatch)
        if fault != 'unlocked':
            assert update_ownership.update_convergence_owner() is None
    assert update_ownership.update_convergence_owner() is None
