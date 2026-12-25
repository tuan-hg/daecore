"""A build that a person starts goes before Daecore's own."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from daecore.storage.index.generations import build_priority

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_manual_build_priority_fence_lifecycle(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.storage.index.generations import build_priority

    assert build_priority.manual_build_priority_requested_by_other() is False
    with build_priority.manual_build_priority('manual refresh'):
        assert build_priority.build_priority_path().exists()
        # The holder itself never observes its own fence: the prioritized
        # build runs the same pipeline without self-cancelling.
        assert build_priority.manual_build_priority_requested_by_other() is False
    assert not build_priority.build_priority_path().exists()


def _build_fence_owned_by(monkeypatch, tmp_path, pid):
    import json as _json

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.storage.index.generations import build_priority

    build_priority.build_priority_path().parent.mkdir(parents=True, exist_ok=True)
    build_priority.build_priority_path().write_text(
        _json.dumps({'schema': 1, 'pid': pid, 'reason': 'x', 'created_at': 0}), encoding='utf-8',
    )


@pytest.mark.skipif(os.name != 'nt', reason='a Windows process object outlives its exit')
def test_a_build_fence_whose_owner_exited_is_inactive_while_a_handle_keeps_its_pid(monkeypatch, tmp_path):
    owner = subprocess.Popen([sys.executable, '-c', 'pass'])
    owner.wait(timeout=60)
    _build_fence_owned_by(monkeypatch, tmp_path, owner.pid)
    assert build_priority.manual_build_priority_requested_by_other() is False


@pytest.mark.skipif(os.name != 'nt', reason='the System process refuses inspection')
def test_a_build_fence_whose_owner_cannot_be_inspected_stays_active(monkeypatch, tmp_path):
    _build_fence_owned_by(monkeypatch, tmp_path, 4)
    assert build_priority.manual_build_priority_requested_by_other() is True


def test_manual_build_priority_foreign_and_stale_owners(monkeypatch, tmp_path):
    import json as _json
    import os as _os

    import pytest as _pytest

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.relay_support import processes
    from daecore.storage.index.generations import build_priority, lease

    build_priority.build_priority_path().parent.mkdir(parents=True, exist_ok=True)
    build_priority.build_priority_path().write_text(
        _json.dumps({'schema': 1, 'pid': 999999, 'reason': 'x', 'created_at': 0}),
        encoding='utf-8',
    )

    # A LIVE foreign owner is observed and refuses a second fence.
    monkeypatch.setattr(processes, 'pid_is_alive', lambda pid: True)
    assert build_priority.manual_build_priority_requested_by_other() is True
    with _pytest.raises(lease.GenerationLeaseHeldError):
        with build_priority.manual_build_priority():
            pass

    # A DEAD owner's fence is inactive and reclaimed by the next holder —
    # a crashed refresh can never wedge automatic synchronization off.
    monkeypatch.setattr(processes, 'pid_is_alive', lambda pid: False)
    assert build_priority.manual_build_priority_requested_by_other() is False
    with build_priority.manual_build_priority():
        payload = _json.loads(
            build_priority.build_priority_path().read_text(encoding='utf-8')
        )
        assert payload['pid'] == _os.getpid()


@pytest.mark.parametrize('payload', [
    {'schema': 2, 'pid': 123, 'reason': 'future'},
    {'schema': build_priority._BUILD_PRIORITY_SCHEMA, 'pid': 0},
    'malformed',
])
def test_manual_build_priority_refuses_an_unreadable_fence(
    monkeypatch,
    tmp_path,
    payload,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.storage.index.generations import build_priority

    build_priority.build_priority_path().parent.mkdir(parents=True, exist_ok=True)
    build_priority.build_priority_path().write_text(
        json.dumps(payload) if isinstance(payload, dict) else payload,
        encoding='utf-8',
    )

    with pytest.raises(build_priority.BuildPriorityFenceError):
        build_priority.manual_build_priority_requested_by_other()
    with pytest.raises(build_priority.BuildPriorityFenceError):
        with build_priority.manual_build_priority():
            pass
