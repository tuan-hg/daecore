"""Host-internal `_drift-plan` JSON handoff contract.

Exercises the versioned envelope across the three states the cross-runtime
caller sees — no drift, drift planned, and a planning failure — asserting the
schema-2 shape (one object, ``runtime_version`` identity, no execution) and
the exit-code mapping.
"""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from unittest import mock

import pytest

import daecore.reconcile as reconcile_mod
from daecore import __version__ as runtime_version
from daecore import exit_codes
from daecore.cli.commands import drift as rc
from daecore.reconcile import ReconcileRule


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _args(**kw):
    base = {'config': None}
    base.update(kw)
    return Namespace(**base)


def _rule(name, command):
    return ReconcileRule(
        name=name, meta_key=f'{name}_key', package_fp=lambda: 'pkg',
        command=command, order=0, subject='index',
    )


def _run_json(args, plan=None, raises=None):
    """Run the hidden read-only bridge with its planner mocked."""
    patch_plan = (
        mock.patch.object(reconcile_mod, 'plan_current', side_effect=raises)
        if raises is not None
        else mock.patch.object(
            reconcile_mod, 'plan_current', return_value=tuple(plan or ()),
        )
    )
    with patch_plan:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = rc.cmd_drift_plan(args)
    line = buf.getvalue().strip()
    return code, json.loads(line)


def test_no_drift_envelope_and_exit_zero():
    code, obj = _run_json(_args(), plan=[])
    assert code == exit_codes.OK
    assert obj['schema_version'] == 2
    assert obj['ok'] is True
    assert obj['drift'] is False
    assert obj['planned'] == []
    assert obj['runtime_version'] == runtime_version


@pytest.mark.parametrize('profile_id', ['cpu.r3', 'vulkan.r1', 'cuda-hybrid.r3'])
def test_clean_data_and_current_profile_need_no_update(profile_id):
    from daecore.inference import profile

    selected = profile.get_profile(profile_id)
    profile.write_activation(
        requested_mode=selected.mode, requested_source='explicit',
        profile=selected, runtime_target=None, onnx_runtime_version='1.24.4',
        selection_reason='explicit selection', verification_detail='models prepared',
    )
    code, obj = _run_json(_args(), plan=[])
    assert code == exit_codes.OK
    assert obj['planned'] == []


def test_clean_data_cannot_hide_an_unknown_profile():
    from dataclasses import replace

    from daecore.inference import profile
    from tests._helpers.execution_profile import write_execution_profile

    profile.restore_record(replace(write_execution_profile('cuda'), active_profile='retired-profile'))
    code, obj = _run_json(_args(), plan=[])
    assert code == exit_codes.FAILED
    assert obj['ok'] is False
    assert 'daecore update' in obj['error']
    assert 'planned' not in obj


def test_clean_data_cannot_hide_a_corrupt_profile():
    from daecore.inference import profile

    path = profile.state_path()
    path.parent.mkdir(parents=True)
    path.write_text('{', encoding='utf-8')
    profile.invalidate_cache()
    code, obj = _run_json(_args(), plan=[])
    assert code == exit_codes.FAILED
    assert obj['ok'] is False
    assert 'planned' not in obj


def test_drift_envelope_and_exit_three():
    plan = [_rule('schema', ['refresh', '--all'])]
    code, obj = _run_json(_args(), plan=plan)
    assert code == exit_codes.DRIFT
    assert obj['ok'] is True
    assert obj['drift'] is True
    assert obj['planned'] == [
        {'name': 'schema', 'command': ['refresh', '--all']},
    ]
    assert obj['runtime_version'] == runtime_version


def test_planning_failure_emits_error_envelope_and_exit_one():
    code, obj = _run_json(_args(), raises=RuntimeError('index unreadable'))
    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 2
    assert obj['ok'] is False
    assert 'index unreadable' in obj['error']
    assert 'planned' not in obj  # a failed probe has no plan


def test_hidden_bridge_never_executes_a_migration():
    code, obj = _run_json(_args(), plan=[_rule('embedder', ['refresh', '--all'])])
    assert code == exit_codes.DRIFT
    assert obj['drift'] is True


def test_bridge_rejects_arguments_outside_the_closed_protocol():
    from tests.cli.test_cli_help_surface import _run_cli

    result = _run_cli('_drift-plan', '--verbose')
    assert result.returncode == 2
    result = _run_cli('_drift-plan', 'extra')
    assert result.returncode == 2


def test_public_reconcile_verb_is_removed_and_internal_drift_bridge_is_hidden():
    from daecore.cli.handlers import _build_command_handlers
    from daecore.cli.parser import build_parser

    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(['reconcile'])
    assert exc.value.code == 2

    args = parser.parse_args(['_drift-plan'])
    assert args.cmd == '_drift-plan'
    handlers = _build_command_handlers()
    assert 'reconcile' not in handlers
    assert (handlers['_drift-plan'].module, handlers['_drift-plan'].name) == (
        'commands.drift', 'cmd_drift_plan',
    )
