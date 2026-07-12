"""Dispatch boundary: no raw traceback ever reaches an operator.

An unexpected exception renders one crash frame (type + message + log
pointer) and exits 1; the full traceback appears only under ``--debug`` /
``DAECORE_DEBUG=1``; Ctrl-C renders ``‒ aborted`` and exits 130; argparse
usage errors keep exit 2.
"""
from __future__ import annotations

import sys
from unittest import mock

import pytest

from daecore.cli import parser as _parser


@pytest.fixture
def crash_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('DAECORE_DEBUG', raising=False)
    return tmp_path / 'home'


def _run_main_with(handler, argv, monkeypatch, *, command='version'):
    """Drive main() with one verb routed to ``handler``."""
    monkeypatch.setattr(sys, 'argv', argv)
    handlers = _parser._build_command_handlers()
    handlers[command] = handler
    with mock.patch.object(_parser, '_build_command_handlers', return_value=handlers), \
         mock.patch.object(_parser, '_maybe_autonomous_forget_sweep'):
        with pytest.raises(SystemExit) as exc:
            _parser.main()
    return exc.value.code


def test_unexpected_exception_renders_crash_frame_not_traceback(
        crash_home, monkeypatch, capsys):
    def _boom(args):
        raise ValueError('kaput')
    code = _run_main_with(_boom, ['daecore', 'version'], monkeypatch)
    err = capsys.readouterr().err
    assert code == 1
    assert 'unexpected error' in err
    assert 'ValueError' in err and 'kaput' in err
    assert 'Traceback' not in err          # never raw without --debug
    assert '--debug' in err                # the frame teaches the escape hatch


def test_store_fs_refusal_is_clean_failed_precondition_without_crash_log(
        crash_home, monkeypatch, capsys):
    from daecore.storage.fs_safety import StoreFsUnsafeError

    def _refuse(_args):
        raise StoreFsUnsafeError(
            'rule=cloud-tag; final_path=X; remediation: move it with '
            '`daecore store relocate --to <local path>`',
        )

    code = _run_main_with(
        _refuse,
        ['daecore', 'memory', 'search', 'query'],
        monkeypatch,
        command='memory',
    )
    err = capsys.readouterr().err

    assert code == 1
    assert 'cloud-tag' in err
    assert 'daecore store relocate' in err
    assert 'unexpected error' not in err
    assert 'Traceback' not in err
    assert not (crash_home / 'cli-crash.log').exists()


def test_real_memory_handler_fs_refusal_crosses_clean_dispatch_boundary(
        crash_home, monkeypatch, capsys):
    """A real store verb must reach the centralized precondition boundary."""
    from daecore import memory
    from daecore.storage.fs_safety import StoreFsUnsafeError

    def _refuse(_config):
        raise StoreFsUnsafeError(
            'rule=drive-remote; final_path=X; remediation: move it with '
            '`daecore store relocate --to <local path>`',
        )

    monkeypatch.setattr(memory, 'MemoryStore', _refuse)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'memory', 'search', 'query'])
    with mock.patch.object(_parser, '_maybe_autonomous_forget_sweep'):
        with pytest.raises(SystemExit) as exc:
            _parser.main()

    err = capsys.readouterr().err
    assert exc.value.code == 1
    assert 'drive-remote' in err
    assert 'daecore store relocate' in err
    assert 'unexpected error' not in err
    assert 'Traceback' not in err
    assert not (crash_home / 'cli-crash.log').exists()


def test_crash_log_pointer_is_real(crash_home, monkeypatch, capsys):
    def _boom(args):
        raise RuntimeError('logged')
    _run_main_with(_boom, ['daecore', 'version'], monkeypatch)
    err = capsys.readouterr().err
    log = crash_home / 'cli-crash.log'
    assert log.exists()
    text = log.read_text(encoding='utf-8')
    assert 'RuntimeError: logged' in text
    assert 'Traceback' in text             # the log carries what the frame hides
    assert 'cli-crash.log' in err


def test_debug_env_prints_traceback(crash_home, monkeypatch, capsys):
    monkeypatch.setenv('DAECORE_DEBUG', '1')

    def _boom(args):
        raise ValueError('verbose')
    code = _run_main_with(_boom, ['daecore', 'version'], monkeypatch)
    err = capsys.readouterr().err
    assert code == 1
    assert 'Traceback' in err


def test_debug_flag_is_consumed_before_parsing(crash_home, monkeypatch, capsys):
    def _boom(args):
        raise ValueError('flagged')
    code = _run_main_with(_boom, ['daecore', '--debug', 'version'], monkeypatch)
    err = capsys.readouterr().err
    assert code == 1
    assert 'Traceback' in err              # flag honored...
    assert 'unrecognized arguments' not in err  # ...and never reaches argparse


def test_keyboard_interrupt_exits_130_with_aborted_line(
        crash_home, monkeypatch, capsys):
    def _interrupt(args):
        raise KeyboardInterrupt
    code = _run_main_with(_interrupt, ['daecore', 'version'], monkeypatch)
    err = capsys.readouterr().err
    assert code == 130
    assert 'aborted' in err
    assert 'Traceback' not in err


def test_usage_error_keeps_exit_2(crash_home, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['daecore', 'no-such-verb-zzz'])
    with pytest.raises(SystemExit) as exc:
        _parser.main()
    assert exc.value.code == 2


def test_handler_return_code_passes_through(crash_home, monkeypatch):
    code = _run_main_with(lambda args: 0, ['daecore', 'version'], monkeypatch)
    assert code == 0
    code = _run_main_with(lambda args: 3, ['daecore', 'version'], monkeypatch)
    assert code == 3
