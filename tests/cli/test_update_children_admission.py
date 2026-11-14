"""Real-child admission drills for the `update` coordinator.

`daecore update` holds the MAINTENANCE lifecycle lease across the
`setup` child processes it spawns. The unit
suite for `update` mocks the child runner, so nothing there would catch an
admission gate that consults the lifecycle lease and refuses the parent's
own children — the exact regression a speculative gate once introduced.
These drills admit from a REAL child process: the lease alone must never
bar admission; only the durable maintenance artifacts may.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from daecore.daemon.update import ownership as update_ownership
from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.operations.contract import Initiator
from daecore.operations.lease import acquire_operation_admission_lease
from daecore.operations.runtime import operation_scope
from tests._helpers.processes import PROCESS_START

_SRC = str(Path(__file__).resolve().parents[2] / 'src')

_CHILD_ADMISSION_PROBE = textwrap.dedent(
    """
    from daecore.operations.admission import admit_operation
    from daecore.operations.contract import Initiator

    for operation_type in (
        'daecore.cli.setup',
        'daecore.cli._drift_plan',
    ):
        context = admit_operation(operation_type, initiator=Initiator.CLI)
        context.close()
    print('CHILDREN_ADMITTED')
    """
)

_DISABLED_UPDATE_CHILD_PROBE = textwrap.dedent(
    """
    import sys
    from unittest import mock

    from daecore.cli import main, dispatch, handlers as command_handlers

    reached = []
    handlers = command_handlers._build_command_handlers()
    handlers['setup'] = lambda _args: reached.append('setup') or 0
    sys.argv = ['daecore', 'setup', '--refresh-templates', '--yes', '--force']
    with (
        mock.patch.object(command_handlers, '_build_command_handlers', return_value=handlers),
        mock.patch.object(dispatch, '_maybe_capture_drift'),
    ):
        try:
            result = main()
        except SystemExit as exc:
            result = exc.code
    print(f'CHILD_RESULT={result};REACHED={reached!r}')
    raise SystemExit(result)
    """
)


def _run_child_probe() -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env['PYTHONPATH'] = _SRC + os.pathsep + env.get('PYTHONPATH', '')
    return subprocess.run(
        [sys.executable, '-c', PROCESS_START + _CHILD_ADMISSION_PROBE],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def _run_disabled_update_child(proof=None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env['PYTHONPATH'] = _SRC + os.pathsep + env.get('PYTHONPATH', '')
    env.update(update_ownership.update_convergence_environment() if proof is None else proof)
    return subprocess.run(
        [sys.executable, '-c', PROCESS_START + _DISABLED_UPDATE_CHILD_PROBE],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def test_update_lifecycle_lease_never_bars_its_own_children(
    isolated_control: Path,
) -> None:
    """While the parent holds the update lease, real child processes admit."""
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation='daecore.cli.update',
    )
    assert attempt.lease is not None
    try:
        result = _run_child_probe()
    finally:
        attempt.lease.release()

    assert result.returncode == 0, result.stderr
    assert 'CHILDREN_ADMITTED' in result.stdout


def test_durable_maintenance_intent_refuses_real_children(
    isolated_control: Path,
) -> None:
    """The durable artifact — not the lease — is the admission barrier."""
    from daecore.daemon.maintenance.intent import begin_maintenance_intent

    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation='daecore.cli.memory.reclassify.apply',
    )
    assert attempt.lease is not None
    try:
        begin_maintenance_intent(lease=attempt.lease)
        result = _run_child_probe()
    finally:
        attempt.lease.release()

    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert 'CHILDREN_ADMITTED' not in combined
    assert 'maintenance' in combined.lower()


@pytest.mark.parametrize('restart_service', [False, True])
def test_update_yields_shared_admission_to_its_candidate_owner(
    isolated_control, tmp_path, monkeypatch, restart_service,
):
    from types import SimpleNamespace

    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal
    from daecore.daemon.update import protocol as update_protocol

    payload = {
        'id': 'a' * 32, 'candidate': str(tmp_path / 'candidate'),
        'home': str(tmp_path), 'cwd': str(tmp_path / 'removed-source'),
    }
    monkeypatch.setattr(update_journal, 'read_request', lambda *_a, **_kw: (payload, tmp_path))
    entered = []
    def child(_argv, **kwargs):
        assert _argv[1:8] == ['-I', '-X', 'utf8', '-u', '-m', 'daecore.entry', 'update']
        assert ('--defer-service-start' in _argv) is not restart_service
        assert kwargs['cwd'] == str(tmp_path)
        lease = acquire_operation_admission_lease(exclusive=True, timeout_sec=0.1)
        assert lease is not None, 'candidate waited on its own parent'
        entered.append(True)
        lease.release()
        assert kwargs['stdout'] is sys.stdout
        assert kwargs['stderr'] is sys.stderr
        update_protocol.write_record(tmp_path / 'result.json', {
            'id': payload['id'], 'request_sha256': update_protocol.digest(payload),
            'status': 'committed', 'detail': 'verified', 'daemon_restarted': False,
        })
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(update_dispatch.runtime_use.subprocess, 'run', child)
    lock = update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    assert lock is not None
    try:
        with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
            assert update_dispatch.dispatch(update_lock=lock, restart_service=restart_service).status == 'committed'
    finally:
        lock.release()
    assert entered == [True]


def test_serve_dispatches_update_recovery_without_a_parent_admission_lease(
    isolated_control, tmp_path, monkeypatch,
):
    from types import SimpleNamespace

    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal
    from daecore.daemon.update import protocol as update_protocol
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.errors import OperationAuthorityError

    payload = {
        'id': 'b' * 32,
        'candidate': str(tmp_path / 'candidate'),
        'home': str(tmp_path),
    }
    monkeypatch.setattr(update_journal, 'read_request', lambda *_a, **_kw: (payload, tmp_path))
    entered = []

    def child(argv, **kwargs):
        assert argv[1:8] == ['-I', '-X', 'utf8', '-u', '-m', 'daecore.entry', 'update']
        assert '--defer-service-start' in argv
        assert kwargs['cwd'] == str(tmp_path)
        assert parent.active
        parent.require(Authority.CONTROL_PLANE, Effect.MUTATE)
        with pytest.raises(OperationAuthorityError):
            parent.require(Authority.RUNTIME, Effect.REPLACE)
        lease = acquire_operation_admission_lease(exclusive=True, timeout_sec=0.1)
        assert lease is not None, 'candidate waited on the serve context'
        lease.release()
        entered.append(True)
        update_protocol.write_record(tmp_path / 'result.json', {
            'id': payload['id'],
            'request_sha256': update_protocol.digest(payload),
            'status': 'committed',
            'detail': 'verified',
            'daemon_restarted': False,
        })
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(update_dispatch.runtime_use.subprocess, 'run', child)
    lock = update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    assert lock is not None
    try:
        with operation_scope('daecore.cli.serve', initiator=Initiator.CLI) as parent:
            outcome = update_dispatch.dispatch(update_lock=lock, restart_service=False)
            assert outcome.status == 'committed'
            assert parent.active
            assert not parent.has_admission_lease
    finally:
        lock.release()
    assert entered == [True]


def test_live_update_lock_admits_its_marked_child_through_the_disabled_gate(
    isolated_control: Path,
) -> None:
    home = Path(os.environ['DAECORE_HOME'])
    home.mkdir(parents=True, exist_ok=True)
    (home / 'disabled').write_text('{}', encoding='utf-8')
    lock = update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    assert lock is not None
    try:
        result = _run_disabled_update_child()
    finally:
        lock.release()

    assert result.returncode == 0, result.stderr
    assert "CHILD_RESULT=0;REACHED=['setup']" in result.stdout


def test_live_update_lock_does_not_admit_a_bare_ambient_marker(isolated_control):
    home = Path(os.environ['DAECORE_HOME'])
    home.mkdir(parents=True, exist_ok=True)
    (home / 'disabled').write_bytes(b'{}')
    lock = update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    assert lock is not None
    with lock:
        result = _run_disabled_update_child({update_ownership.UPDATE_CONVERGENCE_ENV_VAR: '1'})
    assert result.returncode != 0
    assert "REACHED=[]" in result.stdout
