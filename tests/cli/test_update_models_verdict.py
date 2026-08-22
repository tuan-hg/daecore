"""`daecore update` verdict honesty for the model-preparation step.

Model preparation is part of candidate staging: a hard failure refuses the
whole activation (the active runtime and its models keep serving), while
exit 4 stays success — it is the prepare command's documented supported
degradation (fusion-only reranking, deterministic stamping).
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


def test_hard_model_preparation_failure_refuses_activation():
    rc, calls, _, _ = _run_update(_models_rc(1))
    assert rc == exit_codes.FAILED
    assert not any(c[-1] == 'restart' for c in calls), calls
    assert not any('_config-migrate' in c for c in calls), calls


def test_degraded_model_preparation_keeps_the_update_ok():
    rc, _, _, _ = _run_update(_models_rc(exit_codes.PARTIAL))
    assert rc == 0
