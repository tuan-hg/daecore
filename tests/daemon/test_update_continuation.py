"""An update child must prove its live parent before reading the handoff."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from daecore import paths
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import protocol as update_protocol
from daecore.daemon.update import transaction as update_transaction
from daecore.daemon.update.ownership import update_lock_path
from daecore.held_lock import acquire_held_lock
from daecore.lifecycle_gate import process_start_identity

REQUEST_ID = '0123456789abcdef' * 2


@pytest.mark.parametrize(('arguments', 'refusal'), [
    ([REQUEST_ID, '1', 'start'], 'custody is no longer live'),
    ([REQUEST_ID, '1', 'start', '--defer-service-start'], 'custody is no longer live'),
    ([REQUEST_ID, '1'], 'requires a request and live parent custody'),
])
def test_update_child_refuses_missing_or_dead_parent(arguments, refusal):
    with pytest.raises(RuntimeError, match=refusal):
        update_transaction.run_candidate(arguments)


@pytest.mark.parametrize('defer', [False, True], ids=['restart-service', 'defer-service'])
def test_update_child_accepts_live_parent_before_checking_request(tmp_path, defer):
    """A real child accepts the parent's lock, then refuses a different request."""
    home = paths.home()
    home.mkdir(parents=True, exist_ok=True)
    update_journal.active_path().write_text(json.dumps({
        'schema': update_protocol.PROTOCOL_VERSION,
        'id': 'f' * 32, 'request_sha256': '0' * 64,
    }), encoding='utf-8')
    arguments = [
        '-u', '-m', 'daecore.entry', 'update',
        REQUEST_ID, str(os.getpid()), str(process_start_identity(os.getpid())),
        *(['--defer-service-start'] if defer else []),
    ]
    env = {
        key: os.environ[key] for key in (
            'SystemRoot', 'PATH', 'COMSPEC', 'PATHEXT', 'TEMP', 'TMP', 'TMPDIR',
            'LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH', 'DAECORE_TEST_LAUNCH',
        ) if key in os.environ
    }
    env.update({
        'PYTHONPATH': str(Path(__file__).resolve().parents[2] / 'src'),
        'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONIOENCODING': 'utf-8',
        'HOME': str(home), 'USERPROFILE': str(home), 'DAECORE_HOME': str(home),
        'LOCALAPPDATA': str(tmp_path / 'local-app-data'),
        'XDG_STATE_HOME': str(tmp_path / 'xdg-state'),
        'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': '1',
    })
    lock = acquire_held_lock(update_lock_path(), purpose='update')
    assert lock is not None
    with lock:
        completed = subprocess.run(
            [sys.executable, *arguments], capture_output=True, text=True, timeout=180,
            cwd=str(home), env=env,
        )
    assert completed.returncode != 0
    assert 'maintenance names a different update request' in completed.stderr, completed.stderr[-2000:]
