"""Real-child admission drills for the `update` coordinator.

`daecore update` holds the MAINTENANCE lifecycle lease across the
`setup` / `reconcile` / `runtime warm` child processes it spawns. The unit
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

from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease

_SRC = str(Path(__file__).resolve().parents[2] / 'src')

_CHILD_ADMISSION_PROBE = textwrap.dedent(
    """
    from daecore.operations.admission import admit_operation
    from daecore.operations.contract import Initiator

    for operation_type in (
        'daecore.cli.setup',
        'daecore.cli.reconcile',
        'daecore.cli.runtime.warm',
    ):
        context = admit_operation(operation_type, initiator=Initiator.CLI)
        context.close()
    print('CHILDREN_ADMITTED')
    """
)


@pytest.fixture
def isolated_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'system-home'))
    monkeypatch.setenv(
        'DAECORE_MEMORY_HOME',
        str(tmp_path / 'memory-home' / 'projects'),
    )
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))


def _run_child_probe() -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env['PYTHONPATH'] = _SRC + os.pathsep + env.get('PYTHONPATH', '')
    return subprocess.run(
        [sys.executable, '-c', _CHILD_ADMISSION_PROBE],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def test_update_lifecycle_lease_never_bars_its_own_children(
    isolated_control: None,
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
    isolated_control: None,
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
