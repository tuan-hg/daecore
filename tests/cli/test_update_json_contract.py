"""`update --check --json` machine contract.

Companion to the reconcile pilot (`test_reconcile_json_contract.py`): exercises
the envelope shape and drift mapping for `update --check --json` without a
real install or network call. The assessment helpers (`_code_current`,
`_templates_current`, `_reconcile_pending`, `detect_seed_drift`) are mocked at
their source, and `build_plan` is mocked wholesale -- it drives real
workspace-identity/registry lookups and a package-version read that have
nothing to do with the contract under test.

State coverage: the four states named in the surface brief are each covered by
one test (up-to-date, update-pending, reconcile-pending, failure) -- all apply
to this surface, none is N/A. Two more are added for distinct fault-detection
value the four don't otherwise reach: `templates_stale` is a sibling disjunct
of `reconcile_pending` in the drift formula that neither the up-to-date nor
the reconcile-pending test would catch if dropped, and the seed-drift test is
the only one exercising the `seed_drift` dict-serialization shape and the
existing code_current-override wiring it feeds into.
"""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli import exit_codes
from daecore.cli import update_commands as uc
from daecore.daemon.auto_update import SeedDrift


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _plan(**kw):
    base = dict(
        venv_root=Path('C:/fake/venv'),
        install_spec='daecore-test-spec-does-not-exist',
        current_version='1.0.0',
        workspace=None,
        workspace_label=None,
    )
    base.update(kw)
    return uc.UpdatePlan(**base)


def _args(**kw):
    base = {'config': None, 'check': True, 'json': True}
    base.update(kw)
    return Namespace(**base)


def _run_json(
    args, *, plan=None, code_current=True, templates_current=True,
    reconcile_pending=False, seed_drift=None, code_current_raises=None,
):
    """Run cmd_update in --json mode with the assessment helpers mocked.

    Returns ``(code, obj, mocks)`` where ``mocks`` exposes the patched
    callables so a test can assert call counts (e.g. proving the
    templates/reconcile probes are skipped once code is not current, mirroring
    the styled --check branch). ``_build_wheel_once`` is patched to raise on
    any call -- a tripwire proving --json never falls through to the install
    path, regardless of what the mocked assessment reports.
    """
    patch_code_current = (
        mock.patch.object(uc, '_code_current', side_effect=code_current_raises)
        if code_current_raises is not None
        else mock.patch.object(uc, '_code_current', return_value=code_current)
    )
    with mock.patch.object(uc, 'build_plan', return_value=plan or _plan()), \
         patch_code_current as code_current_mock, \
         mock.patch.object(uc, '_templates_current',
                           return_value=templates_current) as templates_mock, \
         mock.patch.object(uc, '_reconcile_pending',
                           return_value=reconcile_pending) as reconcile_mock, \
         mock.patch('daecore.daemon.auto_update.detect_seed_drift', return_value=seed_drift), \
         mock.patch.object(
             uc, '_build_wheel_once',
             side_effect=AssertionError('--json must never reach the install path'),
         ):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = uc.cmd_update(args)
    line = buf.getvalue().strip()
    mocks = {
        'code_current': code_current_mock,
        'templates_current': templates_mock,
        'reconcile_pending': reconcile_mock,
    }
    return code, json.loads(line), mocks


# --- The four states named in the brief -------------------------------------

def test_up_to_date_envelope_and_exit_zero():
    code, obj, _ = _run_json(_args(), code_current=True, templates_current=True,
                             reconcile_pending=False)
    assert code == exit_codes.OK
    assert obj == {
        'schema_version': 1,
        'ok': True,
        'code_current': True,
        'templates_stale': False,
        'reconcile_pending': False,
        'update_pending': False,
        'accelerator_pending': False,
        'seed_drift': None,
    }


def test_update_pending_envelope_and_exit_drift():
    # code_current False -- a bare `daecore update` would install something.
    code, obj, mocks = _run_json(_args(), code_current=False)
    assert code == exit_codes.DRIFT
    assert obj['ok'] is True  # the PROBE succeeded; drift rides the payload/exit, not ok:false
    assert obj['code_current'] is False
    assert obj['update_pending'] is True
    assert obj['templates_stale'] is False
    assert obj['reconcile_pending'] is False
    # Mirrors the styled --check branch: templates/reconcile are only probed
    # when code is current (`if code_current:` in cmd_update).
    mocks['templates_current'].assert_not_called()
    mocks['reconcile_pending'].assert_not_called()


def test_reconcile_pending_envelope_and_exit_drift():
    # `_reconcile_pending` is only consulted when `has_workspace` is True
    # (`plan.workspace or plan.workspace_label`); an isolated DAECORE_HOME has
    # neither by default (empty registry, no local daecore.toml), so this
    # state needs an explicit workspace_label to exercise the gate at all.
    plan = _plan(workspace_label='demo-workspace')
    code, obj, _ = _run_json(
        _args(), plan=plan, code_current=True, templates_current=True, reconcile_pending=True,
    )
    assert code == exit_codes.DRIFT
    assert obj['code_current'] is True
    assert obj['update_pending'] is False
    assert obj['reconcile_pending'] is True
    assert obj['templates_stale'] is False


def test_assessment_failure_emits_error_envelope_and_exit_failed():
    code, obj, _ = _run_json(_args(), code_current_raises=RuntimeError('probe exploded'))
    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 1
    assert obj['ok'] is False
    assert 'probe exploded' in obj['error']
    assert 'code_current' not in obj  # a failed probe has no assessment


# --- Additional states: distinct fault-detection value not covered above ----

def test_templates_stale_envelope_and_exit_drift():
    # Sibling disjunct to reconcile_pending in the drift formula
    # (`update_pending or templates_stale or reconcile_pending or seed_drift`)
    # -- dropping it from the OR would only be caught by a test that isolates
    # it. Needs no workspace (host templates are global), unlike reconcile_pending.
    code, obj, _ = _run_json(_args(), code_current=True, templates_current=False,
                             reconcile_pending=False)
    assert code == exit_codes.DRIFT
    assert obj['code_current'] is True
    assert obj['templates_stale'] is True
    assert obj['reconcile_pending'] is False
    assert obj['update_pending'] is False


def test_seed_drift_forces_update_pending_and_serializes_payload():
    # seed_drift overrides code_current to False in cmd_update's pre-existing
    # logic (an external `pipx upgrade` means the code is NOT current) --
    # mocking _code_current True here proves the override actually fires, and
    # this is the only test exercising the seed_drift dict-serialization shape.
    drift = SeedDrift(seed_version='1.5.0', active_version='1.4.0')
    code, obj, _ = _run_json(_args(), code_current=True, seed_drift=drift)
    assert code == exit_codes.DRIFT
    assert obj['code_current'] is False
    assert obj['update_pending'] is True
    assert obj['seed_drift'] == {'seed_version': '1.5.0', 'active_version': '1.4.0'}


def test_json_implies_check_even_without_check_flag():
    # `--json` alone still reports-and-exits, never installs -- mirrors the
    # reconcile pilot's identical guarantee (test_json_implies_check_even_
    # without_check_flag in test_reconcile_json_contract.py).
    code, obj, _ = _run_json(_args(check=False), code_current=False)
    assert code == exit_codes.DRIFT
    assert obj['update_pending'] is True
