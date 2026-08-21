"""`daecore update` verdict honesty for the model-preparation step.

The classifier has no first-use staging path, so a hard preparation failure
is not a deferral: the update proceeds (the runtime promotion itself is
sound) but must never exit success-shaped. Exit 4 stays success: it is the
prepare command's documented supported degradation.
"""
from __future__ import annotations

from daecore.cli import exit_codes
from tests.cli.test_update_command import CmdUpdateFlowTests


def _run_update(run_override):
    """Drive one full `cmd_update` flow through the shared harness without
    re-collecting that module's tests here."""
    case = CmdUpdateFlowTests('setUp')
    case.setUp()
    try:
        return case._run_full(run_override=run_override)
    finally:
        case.doCleanups()


def _models_rc(value):
    return lambda cmd: value if list(cmd[-2:]) == ['models', 'prepare'] else None


def test_hard_model_preparation_failure_fails_the_verdict():
    rc, calls, _, _ = _run_update(_models_rc(1))
    assert rc == exit_codes.FAILED
    # The promotion completes — later steps still ran.
    assert any(c[-1] == 'restart' for c in calls), calls


def test_degraded_model_preparation_keeps_the_update_ok():
    rc, _, _, _ = _run_update(_models_rc(exit_codes.PARTIAL))
    assert rc == 0
