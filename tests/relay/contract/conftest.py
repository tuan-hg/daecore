"""Run the reference unconditionally. A candidate must pass the very same assertions."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from daecore.subprocesses import WINDOWS_RELAY_LOADER
from tests.relay._support import RELAY_FILE
from tests.relay.contract._native import native_command
from tests.relay.contract._process import Relay


def pytest_addoption(parser):
    parser.addoption('--native-relay', metavar='PATH', help='Test the Rust pilot with its installation arguments.')
    parser.addoption('--relay-models', metavar='DIR', help='Prepared models for the explicit quiet search drill.')
    parser.addoption('--relay-previous', metavar='PATH', help='Trusted older Python relay for the quiet search drill.')
    parser.addoption(
        '--relay-executable', metavar='PATH',
        help='Also exercise this trusted, absolute relay executable or standalone Python script.',
    )


def _command(path: Path) -> list[str]:
    if path.suffix.lower() != '.py':
        return [str(path)]
    if os.name == 'nt':
        python = Path(sys._base_executable).with_name('pythonw.exe')
        return [str(python), *WINDOWS_RELAY_LOADER, str(path)]
    return [sys._base_executable, str(path)]


def _commands(config):
    commands = {'reference': _command(RELAY_FILE)}
    native = config.getoption('--native-relay')
    option = config.getoption('--relay-executable')
    if native is not None:
        if option is not None:
            raise pytest.UsageError('Choose either --native-relay or --relay-executable')
        option = native
    if option is not None:
        path = Path(option)
        flag = '--native-relay' if native is not None else '--relay-executable'
        if not path.is_absolute() or not path.is_file() or path.samefile(RELAY_FILE):
            raise pytest.UsageError(f'{flag} requires a distinct file with an absolute path')
        if (os.name == 'nt' and path.suffix.lower() not in {'.exe', '.py'}) or (
            os.name != 'nt' and path.suffix != '.py' and not os.access(path, os.X_OK)
        ):
            raise pytest.UsageError(f'{flag} requires a runnable binary or Python script')
        if native is not None and path.suffix.lower() == '.py':
            raise pytest.UsageError('--native-relay requires a compiled executable')
        commands['candidate'] = native_command(path, RELAY_FILE) if native is not None else _command(path)
    return commands


def pytest_generate_tests(metafunc):
    if 'relay' in metafunc.fixturenames:
        commands = _commands(metafunc.config)
        metafunc.parametrize('relay', list(commands.values()), ids=list(commands), indirect=True)


@pytest.fixture
def quiet_inputs(pytestconfig):
    models = Path(pytestconfig.getoption('--relay-models') or '')
    previous = Path(pytestconfig.getoption('--relay-previous') or '')
    if not models.is_absolute() or not models.is_dir():
        raise pytest.UsageError('The quiet drill requires --relay-models with an absolute models directory')
    if not previous.is_absolute() or not previous.is_file() or previous.suffix != '.py' or previous.samefile(RELAY_FILE):
        raise pytest.UsageError('The quiet drill requires --relay-previous with a trusted older Python script')
    return models, _command(previous)


@pytest.fixture
def reference_command():
    return _command(RELAY_FILE)


@pytest.fixture
def relay_commands(pytestconfig):
    commands = _commands(pytestconfig)
    if 'candidate' not in commands:
        raise pytest.UsageError('The comparison requires --relay-executable or --native-relay')
    return commands


@pytest.fixture
def relay(request, tmp_path):
    return Relay(request.param, tmp_path)
