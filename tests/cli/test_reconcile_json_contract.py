"""`reconcile --json` machine contract (S5 pilot).

The build-from-scratch contracted surface: exercises the envelope across the
three states a machine consumer sees — no drift, drift planned, and a planning
failure — asserting the versioned envelope shape and the exit-code mapping.
"""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from unittest import mock

import pytest

from daecore.cli import exit_codes
from daecore.cli import reconcile_commands as rc
from daecore.cli.update_reconcile import ReconcileRule


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _args(**kw):
    base = {'config': None, 'check': True, 'json': True}
    base.update(kw)
    return Namespace(**base)


def _rule(name, command, cost='cheap'):
    return ReconcileRule(
        name=name, meta_key=f'{name}_key', package_fp=lambda: 'pkg',
        command=command, cost=cost, order=0,
    )


def _run_json(args, plan=None, raises=None):
    """Run cmd_reconcile in --json mode with the planner mocked; return (code, obj)."""
    patch_plan = (
        mock.patch.object(rc, 'plan_reconciliations', side_effect=raises)
        if raises is not None
        else mock.patch.object(rc, 'plan_reconciliations', return_value=plan or [])
    )
    with patch_plan, mock.patch.object(rc, '_run_rule') as run_rule:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = rc.cmd_reconcile(args)
    run_rule.assert_not_called()  # --json never executes a rule
    line = buf.getvalue().strip()
    return code, json.loads(line)


def test_no_drift_envelope_and_exit_zero():
    code, obj = _run_json(_args(), plan=[])
    assert code == exit_codes.OK
    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    assert obj['drift'] is False
    assert obj['planned'] == []


def test_drift_envelope_and_exit_three():
    plan = [_rule('schema', ['refresh', '--all'], cost='expensive')]
    code, obj = _run_json(_args(), plan=plan)
    assert code == exit_codes.DRIFT
    assert obj['ok'] is True
    assert obj['drift'] is True
    assert obj['planned'] == [
        {'name': 'schema', 'cost': 'expensive', 'command': ['refresh', '--all']},
    ]


def test_planning_failure_emits_error_envelope_and_exit_one():
    code, obj = _run_json(_args(), raises=RuntimeError('index unreadable'))
    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 1
    assert obj['ok'] is False
    assert 'index unreadable' in obj['error']
    assert 'planned' not in obj  # a failed probe has no plan


def test_json_implies_check_even_without_check_flag():
    # `--json` on its own still reports-and-exits; it never runs a reconcile.
    code, obj = _run_json(_args(check=False), plan=[_rule('embedder', ['refresh', '--all'])])
    assert code == exit_codes.DRIFT
    assert obj['drift'] is True
