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
import inspect
import io
import json
from contextlib import redirect_stdout

import pytest

from daecore.cli import exit_codes, machine
from daecore.cli import parser as parser_module
from daecore.cli.daemon_commands import cmd_doctor, cmd_status
from daecore.cli.parser import build_parser
from daecore.cli.update_commands import cmd_update
from daecore.daemon import update_config
from daecore.doctor import checks as doctor_checks
from daecore.doctor import live_status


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
    declared = machine.CONTRACTED | machine.UNSTABLE
    undeclared = _live_json_leaves() - declared
    assert not undeclared, (
        f'JSON-emitting leaves missing from the machine manifest: {sorted(undeclared)} '
        '— add each to machine.CONTRACTED (versioned envelope) or machine.UNSTABLE '
        '(best-effort, marked unstable in help).'
    )


def test_manifest_has_no_stale_entries():
    declared = machine.CONTRACTED | machine.UNSTABLE
    stale = declared - _live_json_leaves()
    assert not stale, f'manifest names non-existent / non-JSON leaves: {sorted(stale)}'


def test_contracted_and_unstable_are_disjoint():
    assert not (machine.CONTRACTED & machine.UNSTABLE)


def test_all_operational_surfaces_are_contracted():
    assert machine.CONTRACTED == {
        'status', 'doctor', 'reconcile', 'update',
        'runtime versions', 'discover', 'report info', 'report ingestion',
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


def test_unstable_json_help_uses_one_shared_notice_and_sentence_boundary():
    # One shared notice constant across the WHOLE parser package — a second
    # hand-written copy in any submodule is the drift this pins against.
    import importlib
    import pkgutil

    source = inspect.getsource(parser_module)
    for submodule in pkgutil.walk_packages(
        parser_module.__path__, prefix=f'{parser_module.__name__}.'
    ):
        source += inspect.getsource(importlib.import_module(submodule.name))
    assert source.count('JSON output is best-effort and not part of the') == 1

    root = build_parser()
    report = _subparsers_action(root).choices['report']
    inspect_parser = _subparsers_action(report).choices['inspect']
    format_action = next(
        action for action in inspect_parser._actions if action.dest == 'format'
    )
    assert '(default: markdown). JSON output is best-effort' in format_action.help
    help_text = inspect_parser.format_help()
    assert '(default: markdown) JSON output' not in help_text


def test_memory_map_and_clear_flag_json_help_declares_unstable_not_versioned():
    """`memory map` / `memory clear-flag` are classified UNSTABLE (above); their
    `--json` help must carry the same best-effort caveat every sibling
    unstable `memory *` surface uses, not the versioned-contract phrasing that
    belongs to CONTRACTED surfaces only."""
    root = build_parser()
    memory = _subparsers_action(root).choices['memory']
    memory_sub = _subparsers_action(memory)
    for name in ('map', 'clear-flag'):
        leaf = memory_sub.choices[name]
        json_action = next(action for action in leaf._actions if action.dest == 'json')
        assert 'best-effort' in json_action.help
        assert 'shape may change' in json_action.help
        assert 'versioned' not in json_action.help


# --- --json mutual exclusivity with mutating/interactive mode flags ---------
#
# `--json` promises exactly one machine-readable envelope on stdout and no
# side effects (canon § 8). `update --auto`, `status --live`, and
# `doctor --fix` each mutate state or enter an interactive loop; the mode
# flag used to be checked BEFORE the `--json` guard, so the mutating/
# interactive path ran anyway and the machine contract was silently
# discarded. Each combination must now be rejected with a versioned error
# envelope + USAGE, and the guarded call must never happen.


def _tripwire(label):
    def _raise(*_a, **_kw):
        raise AssertionError(f'{label} must not run once --json rejects the combination')
    return _raise


def _update_auto_json_case(monkeypatch):
    monkeypatch.setattr(update_config, 'set_auto_update', _tripwire('set_auto_update'))
    return cmd_update, argparse.Namespace(auto='on', json=True)


def _status_live_json_case(monkeypatch):
    monkeypatch.setattr(live_status, 'run_live', _tripwire('run_live'))
    return cmd_status, argparse.Namespace(live=True, json=True)


def _doctor_fix_json_case(monkeypatch):
    # The guard fires after `run_all_checks` (mirrors the surrounding
    # try/except structure), so the probe itself is stubbed to a fast,
    # trivial result -- only `run_fix` is the tripwire under test.
    monkeypatch.setattr(doctor_checks, 'run_all_checks', lambda *a, **kw: ([], {}))
    monkeypatch.setattr(doctor_checks, 'run_fix', _tripwire('run_fix'))
    args = argparse.Namespace(
        json=True, fix=True, all=False, three_state=False, verbose=False,
        project_root=None, config=None,
    )
    return cmd_doctor, args


@pytest.mark.parametrize('build_case', [
    _update_auto_json_case, _status_live_json_case, _doctor_fix_json_case,
], ids=['update --auto+--json', 'status --live+--json', 'doctor --fix+--json'])
def test_json_rejects_mutating_or_interactive_mode_flags(build_case, monkeypatch):
    fn, args = build_case(monkeypatch)

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = fn(args)
    obj = json.loads(buf.getvalue())

    assert code == exit_codes.USAGE
    assert obj['ok'] is False
    assert isinstance(obj.get('error'), str) and obj['error']
    assert 'schema_version' in obj
