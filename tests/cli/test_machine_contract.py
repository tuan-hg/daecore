"""The machine-contract coverage gate (canon § 8).

Two guarantees:
1. Every JSON-emitting parser leaf (`--json` action OR a `--format` with a
   `json` choice) is declared in the manifest — a new machine surface cannot
   ship uncontracted by accident.
2. The manifest carries no stale entries — every declared surface is a real
   leaf.

Plus unit coverage of the envelope helpers themselves.
"""
from __future__ import annotations

import argparse
import io
import json
from contextlib import redirect_stdout

import pytest

from daecore import exit_codes
from daecore.cli import machine
from daecore.cli.parser import build_parser


def _subparsers_action(parser):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return None


def _emits_json(parser) -> bool:
    for action in parser._actions:
        if '--json' in getattr(action, 'option_strings', []):
            return True
        if action.dest == 'format' and action.choices and 'json' in action.choices:
            return True
    return False


def _json_leaves(parser, path, out):
    if _emits_json(parser):
        out.add(' '.join(path))
    sub = _subparsers_action(parser)
    if sub is not None:
        for name, child in sub.choices.items():
            _json_leaves(child, [*path, name], out)
    return out


def _live_json_leaves() -> set[str]:
    return _json_leaves(build_parser(), [], set())


def test_every_json_leaf_is_declared_in_the_manifest():
    declared = machine.CONTRACTED | machine.DIRECT_CONTRACTED | machine.UNSTABLE
    undeclared = _live_json_leaves() - declared
    assert not undeclared, (
        f'JSON-emitting leaves missing from the machine manifest: {sorted(undeclared)} '
        '— add each to the shared, command-owned, or unstable machine class '
        '(best-effort, marked unstable in help).'
    )


def test_manifest_has_no_stale_entries():
    declared = machine.CONTRACTED | machine.DIRECT_CONTRACTED | machine.UNSTABLE
    stale = declared - _live_json_leaves()
    assert not stale, f'manifest names non-existent / non-JSON leaves: {sorted(stale)}'


def test_all_operational_surfaces_are_contracted():
    assert machine.CONTRACTED == {
        'status', 'reports stats', 'reports sources', 'reports memory',
        'reports telemetry',
        'remember', 'forget', 'memory tier', 'memory reclassify',
        'sync', 'unregister',
    }
    assert machine.DIRECT_CONTRACTED == {
        'doctor', 'search', 'reports audit', 'reports monitoring',
        'store backup', 'store restore', 'store relocate',
        'store export', 'store import',
    }


# --- envelope helpers --------------------------------------------------------


def _capture(fn) -> dict:
    buf = io.StringIO()
    with redirect_stdout(buf):
        fn()
    return json.loads(buf.getvalue())


def test_emit_success_stamps_version_and_ok():
    obj = _capture(lambda: machine.emit_success({'a': 1}, schema_version=3))
    assert obj == {'a': 1, 'schema_version': 3, 'ok': True}


def test_emit_success_reserved_keys_win_over_payload():
    obj = _capture(lambda: machine.emit_success({'ok': False, 'schema_version': 99}, schema_version=1))
    assert obj['ok'] is True and obj['schema_version'] == 1


def test_emit_error_shape_and_extra_fields():
    obj = _capture(lambda: machine.emit_error('boom', schema_version=2, code='X'))
    assert obj == {'schema_version': 2, 'ok': False, 'error': 'boom', 'code': 'X'}


def test_emit_error_stringifies_non_str_message():
    obj = _capture(lambda: machine.emit_error(ValueError('bad'), schema_version=1))
    assert obj['ok'] is False and 'bad' in obj['error']


def test_guard_json_call_emits_one_error_envelope_and_returns_failure():
    def _raise():
        raise RuntimeError('probe failed')

    captured = io.StringIO()
    with redirect_stdout(captured):
        ok, value = machine.guard_json_call(
            _raise,
            enabled=True,
            schema_version=7,
        )

    assert ok is False
    assert value is None
    assert json.loads(captured.getvalue()) == {
        'schema_version': 7,
        'ok': False,
        'error': 'probe failed',
    }


def test_report_json_help_names_versioned_snapshots():
    root = build_parser()
    reports = _subparsers_action(root).choices['reports']
    report_sub = _subparsers_action(reports)
    for name in ('stats', 'sources', 'memory', 'telemetry'):
        leaf = report_sub.choices[name]
        json_action = next(action for action in leaf._actions if action.dest == 'json')
        assert 'versioned' in json_action.help
        assert 'best-effort' not in json_action.help


@pytest.mark.parametrize(
    'argv',
    [
        ['status', '--live'],
        ['status', '--refresh'],
        ['doctor', '--fix'],
        ['doctor', '--no-repair'],
        ['doctor', '--yes'],
        ['doctor', '--dry-run'],
    ],
)
def test_retired_status_and_doctor_modes_do_not_parse(argv):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(argv)
    assert exc.value.code == exit_codes.USAGE
