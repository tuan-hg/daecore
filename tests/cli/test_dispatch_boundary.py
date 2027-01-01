"""Dispatch boundary: no raw traceback ever reaches an operator.

An unexpected exception renders one crash frame (type + message + log
pointer) and exits 1; the full traceback appears only under ``--debug``; Ctrl-C
renders ``‒ Cancelled`` with the command's time and exits 130; argparse
usage errors keep exit 2.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from unittest import mock

import pytest

import daecore.cli.dispatch as cli_dispatch
import daecore.cli.entry as cli_entry
import daecore.cli.handlers as cli_handlers
import daecore.cli.parser.builder as parser_builder
from daecore.doctor.contracts import DOCTOR_JSON_SCHEMA_VERSION
from daecore.status.snapshot import STATUS_SCHEMA_VERSION
from daecore.status.sources import SOURCES_SCHEMA_VERSION


def _live_leaf_names() -> tuple[str, ...]:
    leaves: list[str] = []

    def walk(parser: argparse.ArgumentParser, path: tuple[str, ...] = ()) -> None:
        actions = [
            action
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        ]
        if not actions:
            leaves.append(' '.join(path))
            return
        for action in actions:
            for name, child in action.choices.items():
                walk(child, (*path, name))

    walk(parser_builder.build_parser())
    return tuple(sorted(leaves))


def _leaf_id(command: str) -> str:
    return command.replace(" ", "__")


def _subparsers(parser: argparse.ArgumentParser) -> argparse._SubParsersAction:
    actions = [
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    ]
    assert len(actions) == 1
    return actions[0]


def _leaf_parser(
    parser: argparse.ArgumentParser,
    command: str,
) -> argparse.ArgumentParser:
    current = parser
    for word in command.split():
        current = _subparsers(current).choices[word]
    return current


def _leaf_defaults(
    parser: argparse.ArgumentParser,
    command: str,
) -> dict[str, object]:
    defaults: dict[str, object] = dict(parser._defaults)
    current = parser
    for word in command.split():
        current = _subparsers(current).choices[word]
        defaults.update(current._defaults)
    return defaults


def _argument_value(action: argparse.Action) -> str:
    if action.choices:
        return str(next(iter(action.choices)))
    if action.type is int:
        return "1"
    if action.type is float:
        return "0.5"
    return "contract-probe"


def _minimal_leaf_argv(
    parser: argparse.ArgumentParser,
    command: str,
) -> list[str]:
    """Build parseable argv without encoding a second hand-maintained census."""
    argv = command.split()
    leaf = _leaf_parser(parser, command)
    selected: set[argparse.Action] = set()
    for group in leaf._mutually_exclusive_groups:
        if not group.required:
            continue
        action = group._group_actions[0]
        selected.add(action)
        if action.option_strings:  # A positional in the group is given by its value alone.
            argv.append(action.option_strings[0])
        if action.nargs != 0:
            argv.append(_argument_value(action))
    for action in leaf._actions:
        if isinstance(action, argparse._HelpAction | argparse._SubParsersAction):
            continue
        if action in selected:
            continue
        if action.option_strings:
            if not action.required:
                continue
            argv.append(action.option_strings[0])
            if action.nargs != 0:
                argv.append(_argument_value(action))
            continue
        if action.nargs in ("?", "*"):
            continue
        count = action.nargs if isinstance(action.nargs, int) else 1
        argv.extend(_argument_value(action) for _ in range(count))
    return argv


@pytest.fixture
def crash_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    return tmp_path / 'home'


def _run_main_with(handler, argv, monkeypatch, *, command='status'):
    """Drive main() with one verb routed to ``handler``."""
    monkeypatch.setattr(sys, 'argv', argv)
    handlers = cli_handlers._build_command_handlers()
    handlers[command] = handler
    with mock.patch.object(cli_handlers, '_build_command_handlers', return_value=handlers):
        with pytest.raises(SystemExit) as exc:
            cli_entry.main()
    return exc.value.code


@pytest.mark.parametrize('argv, expected', [
    (['sync'], True), (['refresh', '--all'], True), (['add', '.'], True),
    (['memory', 'import', 'transfer'], True), (['memory', 'restore', 'saved', '--yes'], True),
    (['sync', '--off'], False), (['add', '.', '--dry-run'], False),
    (['memory', 'restore', 'saved', '--dry-run'], False), (['status'], False),
])
def test_document_commands_bind_the_enrolled_reader_for_the_handler(crash_home, monkeypatch, argv, expected):
    from daecore.document_extraction import binding
    from tests._helpers.decoder_program import Program, runtime, supply_program

    monkeypatch.setenv('DAECORE_NO_RUNTIME_REEXEC', '1')
    store, path = runtime(crash_home, 'selected')
    (path.parent / 'current').write_text(str(path))
    program = Program(store)
    supply_program(monkeypatch, lambda selected, first, repair: program if selected == path else pytest.fail('runtime'))
    seen = []

    def observe(args):
        seen.append(not binding.reading_paused())
        return 0

    assert _run_main_with(observe, ['daecore', *argv], monkeypatch, command=argv[0]) == 0
    assert seen == [expected] and program.checks == int(expected)
    assert binding.installed_decoder() is None


def test_real_admission_refusals_keep_machine_results(crash_home, monkeypatch):
    from daecore.operations.lease import acquire_operation_admission_lease

    monkeypatch.setenv('DAECORE_NO_RUNTIME_REEXEC', '1')
    crash_home.mkdir()

    def invoke(*args):
        result = subprocess.run(
            [sys.executable, '-B', '-m', 'daecore.cli', *args, '--json'],
            cwd=crash_home, env=dict(os.environ), capture_output=True,
            text=True, encoding='utf-8', timeout=20,
        )
        payload = json.loads(result.stdout)
        assert payload['ok'] is False
        return result, payload

    sentinel = crash_home / 'disabled'
    sentinel.write_text('test fixture', encoding='utf-8')
    disabled, payload = invoke('forget', '--all', '--yes')
    assert disabled.returncode == 5
    assert payload['code'] == 'disabled' and 'schema_version' not in payload
    sentinel.unlink()
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    with lease:
        busy, payload = invoke('remember', 'never admitted')
        assert busy.returncode != 0 and payload['retryable'] is True
        assert payload['code'] == 'operation.admission_busy' and 'schema_version' not in payload
    # Neither refusal is allowed to reach the erasure or memory writer.
    assert not (crash_home / 'erasure.enc').exists()
    assert not (crash_home / 'projects').exists()


# Versioned surfaces keep their result version even when admission fails.
@pytest.mark.parametrize(('route', 'version'), [
    ('add', None), ('remember', None),
    ('forget', None), ('memory revert', None), ('memory health', None),
    ('memory correct', None),
    ('status', STATUS_SCHEMA_VERSION),
    ('sources', SOURCES_SCHEMA_VERSION), ('sync', None), ('remove', None),
    ('doctor', DOCTOR_JSON_SCHEMA_VERSION), ('search', None),
    ('memory backup', None), ('memory restore', None),
    ('relocate', None), ('memory export', None),
    ('memory import', None),
])
@pytest.mark.parametrize('failure', [RuntimeError('preflight failed'), KeyboardInterrupt()])
def test_every_machine_surface_keeps_its_schema_before_admission(
    crash_home, monkeypatch, capsys, route, version, failure,
):
    argv = _minimal_leaf_argv(parser_builder.build_parser(), route) + ['--json']

    def refuse(*_args):
        raise failure

    monkeypatch.setattr(cli_dispatch, '_resolve_dispatch_residency', refuse)
    monkeypatch.setattr(sys, 'argv', ['daecore', *argv])
    with pytest.raises(SystemExit) as raised:
        cli_entry.main()
    assert raised.value.code == (130 if isinstance(failure, KeyboardInterrupt) else 1)
    payload = json.loads(capsys.readouterr().out)
    if version is None:
        assert 'schema_version' not in payload
    else:
        assert payload['schema_version'] == version
    if route == 'doctor':
        assert 'ok' not in payload
        assert payload['completed'] is False and payload['scan']['scan_id'] is None
    else:
        assert payload['ok'] is False
    if route in {'memory backup', 'memory restore', 'relocate', 'memory export', 'memory import'}:
        assert payload['detail'] == (str(failure) or 'Command interrupted.')
        assert 'outcome_unknown' not in payload  # the handler never started
    if route == 'memory restore':
        # Run without a name, restore answers with its list, never a made-up checkpoint.
        assert payload['action'] == 'list' and 'checkpoint' not in payload


def test_a_clock_refusal_reaching_the_boundary_is_designed_and_local(crash_home, monkeypatch, set_clock, capsys):
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone
    from daecore.memory.canonical.errors import MemoryWriteTimeError

    at = datetime(2026, 10, 22, 2, 52, tzinfo=UTC)

    def refuse(_args):
        raise MemoryWriteTimeError.precedes('mem_x', at, at + timedelta(minutes=8))

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    set_clock(datetime(2026, 11, 1, tzinfo=UTC))
    code = _run_main_with(refuse, ['daecore', 'memory', 'backup', 'fixture'], monkeypatch, command='memory')
    error = capsys.readouterr().err
    assert code == 1 and 'Clock behind saved memory' in error and 'unexpected' not in error.lower()
    assert 'the clock time 21 Oct 21:52 precedes retained state at 21 Oct 22:00' in error


@pytest.mark.parametrize('json_mode', [True, False])
@pytest.mark.parametrize('kind', ['admission', 'model-execution'])
@pytest.mark.parametrize('wrapped', [False, True], ids=['direct', 'in-maintenance'])
def test_a_failed_coordination_lock_is_a_designed_operator_error(crash_home, monkeypatch, capsys, json_mode, kind,
                                                                 wrapped):
    import errno

    from daecore._exclusive_lock import ExecutionQueueLockError, OperationAdmissionLockError
    from daecore.daemon.fence import MaintenanceFenceError

    fault, code, title = {
        'admission': (OperationAdmissionLockError.from_fault('operation admission lock', OSError(errno.EACCES, 'denied')),
                      'operation_lock_failed', 'Operation lock failed'),
        'model-execution': (ExecutionQueueLockError('native', errno.EACCES, 5), 'execution_queue_lock_failed',
                            'Model execution lock failed'),
    }[kind]

    def fail(_args):
        if wrapped:
            raise MaintenanceFenceError(f'offline maintenance entry failed: {fault}') from fault
        raise fault

    code_seen = _run_main_with(fail, ['daecore', 'status', *(['--json'] if json_mode else [])], monkeypatch)
    captured = capsys.readouterr()
    assert code_seen == 1
    if json_mode:
        payload = json.loads(captured.out)
        assert (payload['code'], payload['retryable'], payload['error']) == (code, False, str(fault))
    else:
        assert title in captured.err and 'unexpected' not in captured.err.lower()
        # The repair sits on its own fix line, once.
        assert 'daecore doctor' in captured.err and captured.err.count('coordination') == 1


def test_a_custody_handler_crash_does_not_invent_no_change(crash_home, monkeypatch, capsys):
    def fail(_args):
        raise RuntimeError('custody outcome needs inspection')

    code = _run_main_with(fail, ['daecore', 'memory', 'backup', 'fixture', '--json'],
                          monkeypatch, command='memory')
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload == {'ok': False, 'code': 'command_failed',
                       'error': 'custody outcome needs inspection', 'outcome_unknown': True}


@pytest.mark.parametrize('failure', [RuntimeError('cleanup failed'), KeyboardInterrupt()])
def test_post_result_failure_never_appends_another_document(crash_home, monkeypatch, capsys, failure):
    from daecore.cli import data

    def finish_then_fail(_args):
        data.emit_json({'schema_version': 9, 'ok': True, 'observed': True})
        raise failure

    code = _run_main_with(finish_then_fail, ['daecore', 'status', '--json'], monkeypatch)
    assert code == (130 if isinstance(failure, KeyboardInterrupt) else 1)
    assert json.loads(capsys.readouterr().out) == {'schema_version': 9, 'ok': True, 'observed': True}


def test_unexpected_exception_renders_crash_frame_not_traceback(
        crash_home, monkeypatch, capsys):
    def _boom(args):
        raise ValueError('kaput')
    code = _run_main_with(_boom, ['daecore', 'status'], monkeypatch)
    err = capsys.readouterr().err
    assert code == 1
    assert 'unexpected error' in err
    assert 'ValueError' in err and 'kaput' in err
    assert 'Traceback' not in err          # never raw without --debug
    assert '--debug' in err                # the frame teaches the escape hatch


@pytest.mark.parametrize(
    ('error_type', 'heading'),
    [
        ('invalid', 'Configuration authority invalid'),
        ('missing', 'Configuration authority missing'),
    ],
)
def test_authority_errors_are_designed_failures_without_a_crash_log(
    crash_home, monkeypatch, capsys, error_type, heading,
):
    from daecore.config import (
        AuthorityConfigError,
        AuthorityMissingError,
    )

    error = (
        AuthorityMissingError('daecore.toml is absent')
        if error_type == 'missing'
        else AuthorityConfigError('daecore.toml has an invalid key')
    )

    def _refuse(_args):
        raise error

    code = _run_main_with(_refuse, ['daecore', 'status'], monkeypatch)
    err = capsys.readouterr().err

    assert code == 1
    assert heading in err
    assert 'daecore.toml' in err
    assert 'unexpected error' not in err
    assert 'Traceback' not in err
    assert not (crash_home / 'cli-crash.log').exists()


def test_a_workspace_list_that_cannot_be_used_names_the_place_and_the_repair(crash_home, monkeypatch, capsys):
    from daecore.workspace.registry import load_registry, registry_path

    crash_home.mkdir()
    registry_path().write_text('registry_version = \n', encoding='utf-8')

    code = _run_main_with(lambda _args: load_registry(), ['daecore', 'sync'], monkeypatch)
    err = ' '.join(capsys.readouterr().err.split())

    assert code == 1
    assert 'Workspace list unavailable' in err and 'at line 1, column 20' in err
    assert 'fix: correct that place in the file, or delete the file' in err
    assert 'unexpected error' not in err and not (crash_home / 'cli-crash.log').exists()


def test_unserved_candidate_is_a_clean_refusal_and_preserves_the_candidate(
    crash_home, monkeypatch, capsys,
):
    from daecore.storage.index.generations.candidates import refuse_next_generation_candidate
    from daecore.storage.index.pointer import generation_path

    base = crash_home / 'index.db'
    crash_home.mkdir()
    candidate = generation_path(base, 1)
    candidate.write_bytes(b'unfinished candidate evidence')

    def refuse(_args):
        refuse_next_generation_candidate(base)

    code = _run_main_with(refuse, ['daecore', 'status'], monkeypatch)
    err = capsys.readouterr().err
    assert code == 1
    assert 'Unfinished index build' in err
    assert 'daecore refresh --all' in err
    assert 'unexpected error' not in err
    assert 'Traceback' not in err
    assert not (crash_home / 'cli-crash.log').exists()
    assert candidate.read_bytes() == b'unfinished candidate evidence'


def test_unknown_index_control_schemas_fail_cleanly_without_mutation_advice(crash_home, monkeypatch, capsys):
    from daecore.storage.index.pointer import GenerationSchemaError

    def _refuse(_args):
        raise GenerationSchemaError('future pointer schema')

    code = _run_main_with(_refuse, ['daecore', 'status'], monkeypatch)
    err = capsys.readouterr().err

    assert code == 1
    assert 'Index control file uses an unsupported format' in err
    assert 'daecore doctor' in err
    assert 'daecore refresh' not in err
    assert 'unexpected error' not in err
    assert not (crash_home / 'cli-crash.log').exists()


def test_store_fs_refusal_is_clean_failed_precondition_without_crash_log(
        crash_home, monkeypatch, capsys):
    from daecore.storage.database import StoreFsUnsafeError

    def _refuse(_args):
        raise StoreFsUnsafeError(
            'rule=cloud-tag; final_path=X; remediation: move it with '
            '`daecore relocate <folder on a fixed local drive>`',
        )

    code = _run_main_with(
        _refuse,
        ['daecore', 'remember', 'durable fact'],
        monkeypatch,
        command='remember',
    )
    err = capsys.readouterr().err

    assert code == 1
    assert 'cloud-tag' in err
    assert 'daecore relocate' in err
    assert 'unexpected error' not in err
    assert 'Traceback' not in err
    assert not (crash_home / 'cli-crash.log').exists()


def test_custody_refusal_names_the_folder_and_its_fix_without_a_crash_log(
        crash_home, monkeypatch, capsys):
    from daecore.private_files import ControlCustodyError

    locks = crash_home.resolve() / 'locks'

    def _refuse(_args):
        raise ControlCustodyError('control path has untrusted write access', locks, 'write')

    code = _run_main_with(_refuse, ['daecore', 'remember', 'durable fact'], monkeypatch, command='remember')
    lines = [line.strip() for line in capsys.readouterr().err.splitlines()]

    assert code == 1
    assert any(line.endswith("Another account can change files in Daecore's home folder") for line in lines)
    assert str(locks) in lines
    assert "fix: remove other accounts' write access to that folder, then run the command again" in lines
    assert not any('untrusted' in line or 'unexpected error' in line for line in lines)
    assert not (crash_home / 'cli-crash.log').exists()


def test_real_memory_handler_fs_refusal_crosses_clean_dispatch_boundary(
        crash_home, monkeypatch, capsys):
    """A real store verb must reach the centralized precondition boundary."""
    import daecore.memory.store as memory_store
    from daecore.storage.database import StoreFsUnsafeError

    def _refuse(_config, **_kwargs):
        raise StoreFsUnsafeError(
            'rule=drive-remote; final_path=X; remediation: move it with '
            '`daecore relocate <folder on a fixed local drive>`',
        )

    monkeypatch.setattr(memory_store, 'MemoryStore', _refuse)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'remember', 'durable fact'])
    with pytest.raises(SystemExit) as exc:
        cli_entry.main()

    err = capsys.readouterr().err
    assert exc.value.code == 1
    assert 'drive-remote' in err
    assert 'daecore relocate' in err
    assert 'unexpected error' not in err
    assert 'Traceback' not in err
    assert not (crash_home / 'cli-crash.log').exists()


@pytest.mark.parametrize(
    "argv",
    [
        ['daecore', 'remember', 'durable fact'],
    ],
    ids=['mutating'],
)
def test_memory_handlers_render_encrypted_keystore_unavailable_as_designed_failure(
    crash_home, monkeypatch, capsys, argv,
):
    """Representative read/write paths share the encrypted-store boundary."""
    import daecore.memory.store as memory_store
    from daecore.memory.store import EcsRequiredButUnavailableError

    def _refuse(_config, **_kwargs):
        raise EcsRequiredButUnavailableError(
            'encrypted store exists but keystore is locked or absent'
        )

    monkeypatch.setattr(memory_store, 'MemoryStore', _refuse)
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit) as exc:
        cli_entry.main()

    err = capsys.readouterr().err
    assert exc.value.code == 1
    assert 'Store locked: master key unavailable' in err
    assert 'fix: daecore doctor' in err
    assert 'keystore is locked or absent' in err
    assert 'fix: daecore doctor' in err
    assert 'unexpected error' not in err
    assert 'Traceback' not in err


def test_a_file_in_use_is_not_reported_as_a_key_problem(crash_home, monkeypatch, capsys):
    import daecore.memory.store as memory_store
    from daecore.memory.store import EcsRequiredButUnavailableError
    from daecore.security.key_material import KeyMaterialBusyError

    def _refuse(_config, **_kwargs):
        raise EcsRequiredButUnavailableError('its key cannot be resolved') from KeyMaterialBusyError('store.enc is in use; try again')

    monkeypatch.setattr(memory_store, 'MemoryStore', _refuse)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'remember', 'durable fact'])
    with pytest.raises(SystemExit) as exc:
        cli_entry.main()

    err = capsys.readouterr().err
    assert exc.value.code == 1
    assert 'cannot read its encrypted files yet' in err and 'store.enc is in use; try again' in err
    assert 'keychain' not in err and 'master key' not in err
    assert not (crash_home / 'cli-crash.log').exists()


def test_crash_log_pointer_is_real(crash_home, monkeypatch, capsys):
    def _boom(args):
        raise RuntimeError('logged')
    _run_main_with(_boom, ['daecore', 'status'], monkeypatch)
    err = capsys.readouterr().err
    log = crash_home / 'cli-crash.log'
    assert log.exists()
    text = log.read_text(encoding='utf-8')
    assert 'RuntimeError: logged' in text
    assert 'Traceback' in text             # the log carries what the frame hides
    assert 'cli-crash.log' in err


def test_crash_log_redacts_positional_arguments_and_uses_serialized_rotation(
    crash_home, monkeypatch,
):
    captured = {}

    def _capture(path, payload, **kwargs):
        captured['path'] = path
        captured['payload'] = payload
        captured['kwargs'] = kwargs

    monkeypatch.setattr(
        'daecore.observability.rotate.append_with_rotation',
        _capture,
    )
    monkeypatch.setattr(
        sys,
        'argv',
        ['daecore', 'remember', 'private durable content', '--debug'],
    )

    from daecore.observability.crash_log import write_crash_log

    try:
        raise RuntimeError('boom')
    except RuntimeError as exc:
        pointer = write_crash_log(exc, sys.argv[1:])

    assert pointer == str(crash_home / 'cli-crash.log')
    assert captured['path'] == crash_home / 'cli-crash.log'
    assert 'command: remember' in captured['payload']
    assert '--debug' in captured['payload']
    assert 'private durable content' not in captured['payload']
    assert 'Traceback' in captured['payload']


def test_retired_debug_env_cannot_print_a_traceback(crash_home, monkeypatch, capsys):
    monkeypatch.setenv('DAECORE_DEBUG', '1')

    def _boom(args):
        raise ValueError('verbose')
    code = _run_main_with(_boom, ['daecore', 'status'], monkeypatch)
    err = capsys.readouterr().err
    assert code == 1
    assert 'Traceback' not in err
    assert 'ValueError: verbose' in err


def test_debug_flag_is_consumed_before_parsing(crash_home, monkeypatch, capsys):
    def _boom(args):
        raise ValueError('flagged')
    code = _run_main_with(_boom, ['daecore', '--debug', 'status'], monkeypatch)
    err = capsys.readouterr().err
    assert code == 1
    assert 'Traceback' in err              # flag honored...
    assert 'unrecognized arguments' not in err  # ...and never reaches argparse


@pytest.mark.parametrize('literal', ['--debug', '--traceback'])
def test_debug_controls_never_consume_literal_memory_text(crash_home, monkeypatch, capsys, literal):
    def receive(args):
        assert args.content == literal
        raise ValueError('literal received')

    code = _run_main_with(receive, ['daecore', 'remember', '--', literal],
                          monkeypatch, command='remember')
    error = capsys.readouterr().err
    assert code == 1 and 'ValueError: literal received' in error
    assert 'Traceback' not in error




def test_keyboard_interrupt_exits_130_with_one_cancelled_line(
        crash_home, monkeypatch, capsys):
    def _interrupt(args):
        raise KeyboardInterrupt
    code = _run_main_with(_interrupt, ['daecore', 'status'], monkeypatch)
    err = capsys.readouterr().err
    assert code == 130
    # One result line after a blank one: the mark, the word and the command's time.
    assert re.fullmatch(r'\n‒ Cancelled · \d+\.\ds\n', err), err


@pytest.mark.parametrize('owner', ['lifecycle', 'task'])
def test_rendered_interrupt_exits_130_without_a_second_cancelled_line(
    crash_home, monkeypatch, capsys, owner,
):
    from daecore import term

    def _interrupt(_args):
        if owner == 'lifecycle':
            with term.lifecycle('daecore refresh') as flow:
                flow.stage('apply', 'Building candidate')
                raise KeyboardInterrupt
        with term.task('Building candidate'):
            raise KeyboardInterrupt

    code = _run_main_with(_interrupt, ['daecore', 'status'], monkeypatch)
    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert code == 130
    # The flow's verdict or the step's row says it once; the boundary adds nothing.
    assert text.count('Cancelled') == (1 if owner == 'lifecycle' else 0)
    assert text.count('cancelled') == (0 if owner == 'lifecycle' else 1)
    assert 'failed' not in text.lower()
    assert 'KeyboardInterrupt' not in text
    # A prior receipt cannot suppress the next command's unrendered interrupt.
    def _bare_interrupt(_args):
        raise KeyboardInterrupt

    assert _run_main_with(_bare_interrupt, ['daecore', 'status'], monkeypatch) == 130
    assert capsys.readouterr().err.count('Cancelled') == 1


@pytest.mark.parametrize("command", _live_leaf_names(), ids=_leaf_id)
def test_each_parser_leaf_keyboard_interrupt_exits_130(
    command,
    crash_home,
    monkeypatch,
    capsys,
):
    """Every executable leaf reaches the real global Ctrl-C boundary."""
    from daecore.cli.commands import setup as setup_commands

    def _interrupt(_args):
        raise KeyboardInterrupt

    parser = parser_builder.build_parser()
    argv = ["daecore", *_minimal_leaf_argv(parser, command)]
    monkeypatch.setattr(sys, "argv", argv)

    patches = [
        mock.patch.object(cli_dispatch, "_maybe_capture_drift"),
    ]
    if command in {"setup", "install"}:
        monkeypatch.setattr(setup_commands, f"cmd_{command}", _interrupt)
    else:
        words = command.split()
        handlers = cli_handlers._build_command_handlers()
        if len(words) == 1:
            handlers[words[0]] = _interrupt
        else:
            leaf = _leaf_parser(parser, command)
            func_keys = [
                key for key in _leaf_defaults(parser, command) if key.endswith("_func")
            ]
            assert len(func_keys) == 1, (command, func_keys)
            leaf.set_defaults(**{func_keys[0]: _interrupt})
            patches.append(mock.patch.object(parser_builder, "build_parser", return_value=parser))
        patches.append(
            mock.patch.object(cli_handlers, "_build_command_handlers", return_value=handlers)
        )

    with ExitStack() as stack:
        for patcher in patches:
            stack.enter_context(patcher)
        with pytest.raises(SystemExit) as exc:
            cli_entry.main()

    captured = capsys.readouterr()
    assert exc.value.code == 130
    assert captured.out == ""
    assert "Cancelled" in captured.err
    assert "Traceback" not in captured.err


def test_usage_error_keeps_exit_2(crash_home, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['daecore', 'no-such-verb-zzz'])
    with pytest.raises(SystemExit) as exc:
        cli_entry.main()
    assert exc.value.code == 2


def test_handler_return_code_passes_through(crash_home, monkeypatch):
    code = _run_main_with(lambda args: 0, ['daecore', 'status'], monkeypatch)
    assert code == 0
    code = _run_main_with(lambda args: 3, ['daecore', 'status'], monkeypatch)
    assert code == 3


def test_invalid_boolean_is_a_designed_refusal(crash_home, monkeypatch, capsys):
    from daecore import envconf

    monkeypatch.setenv('DAECORE_DISABLE_PROFILE_FILE', 'private\nvalue')

    def read_environment(args):
        envconf.get('DAECORE_DISABLE_PROFILE_FILE')

    code = _run_main_with(read_environment, ['daecore', 'status'], monkeypatch)
    out, err = capsys.readouterr()
    assert code == 1 and not out
    assert 'Environment variable invalid' in err
    assert 'DAECORE_DISABLE_PROFILE_FILE must be 1, 0, true or false' in ' '.join(err.split())
    assert 'private' not in err and 'Traceback' not in err and 'unexpected error' not in err
    assert not (crash_home / 'cli-crash.log').exists()
