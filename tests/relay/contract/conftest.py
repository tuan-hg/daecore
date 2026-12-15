"""Run the reference unconditionally. A candidate must pass the very same assertions."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from daecore.subprocesses import WINDOWS_RELAY_LOADER
from tests.relay._support import RELAY_FILE
from tests.relay.contract._evidence import InstalledResults
from tests.relay.contract._native import native_command
from tests.relay.contract._process import Relay
from tests.relay.contract._wheel import WheelInstall


def pytest_addoption(parser):
    parser.addoption('--host-readers', metavar='FILE', help='Trusted local host executables for the opt-in reader drill.')
    parser.addoption('--managed-relay', action='store_true', help='Run the installed wheel through its permanent path.')
    parser.addoption('--relay-evidence', metavar='FILE', help='Require a complete installed run and save its results.')
    parser.addoption('--relay-wheel', metavar='PATH', help='Install and test a trusted Relay rehearsal wheel offline.')
    parser.addoption('--relay-wheel-sha256', metavar='DIGEST', help='Independent platform wheel SHA-256 from the builder.')
    parser.addoption('--relay-tools', metavar='DIR', help='Local wheels for uv and the locked installation dependencies.')
    parser.addoption('--native-relay', metavar='PATH', help='Test the Rust pilot with its installation arguments.')
    parser.addoption('--relay-models', metavar='DIR', help='Prepared models for the explicit quiet search drill.')
    parser.addoption('--relay-previous', metavar='PATH', help='Trusted previous Python (quiet) or Rust (managed) relay.')
    parser.addoption(
        '--relay-executable', metavar='PATH',
        help='Also exercise this trusted, absolute relay executable or standalone Python script.',
    )


def pytest_configure(config):
    destination = config.getoption('--relay-evidence')
    if config.getoption('--managed-relay') and (not _using_wheel(config) or destination):
        raise pytest.UsageError('--managed-relay requires a wheel and its own run without --relay-evidence')
    if destination is not None:
        if not _using_wheel(config) or config.option.collectonly:
            raise pytest.UsageError('--relay-evidence requires running the installed wheel suite')
        config.pluginmanager.register(InstalledResults(Path(destination)), 'relay-results')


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
        arms = list(_commands(metafunc.config))
        if _using_wheel(metafunc.config):
            arms.append('candidate')
        metafunc.parametrize('relay', arms, indirect=True)


def _using_wheel(config):
    options = [config.getoption(arg) for arg in ('--relay-wheel', '--relay-wheel-sha256', '--relay-tools')]
    if all(value is None for value in options):
        return False
    if not all(options) or config.getoption('--native-relay') or config.getoption('--relay-executable'):
        raise pytest.UsageError('use --relay-wheel, --relay-wheel-sha256 and --relay-tools with no other candidate')
    return True


@pytest.fixture
def wheel_trial(pytestconfig, tmp_path):
    if not _using_wheel(pytestconfig):
        raise pytest.UsageError('this drill requires a platform wheel')
    return WheelInstall(pytestconfig, tmp_path)


@pytest.fixture(scope='session')
def comparison_commands(pytestconfig, tmp_path_factory):
    commands = _commands(pytestconfig)
    if _using_wheel(pytestconfig):
        install = WheelInstall(pytestconfig, tmp_path_factory.mktemp('wheel'))
        install.install()
        commands['candidate'] = install.command()
        if pytestconfig.getoption('--managed-relay'):
            from daecore.daemon import runtime
            from daecore.operations.contract import Initiator
            from daecore.operations.runtime import operation_scope

            with pytest.MonkeyPatch.context() as patch:
                for key in ('LOCALAPPDATA', 'XDG_DATA_HOME', 'HOME'):
                    patch.setenv(key, str(install.root))
                command = runtime.native_relay_command()
                assert Path(command[0]).is_relative_to(install.root)
                with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
                    runtime.publish_native_relay(install.python.parent.parent)
                commands['candidate'] = list(command)
        evidence = pytestconfig.pluginmanager.get_plugin('relay-results')
        if evidence is not None:
            evidence.installation = install
    return commands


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
def relay_commands(comparison_commands):
    if 'candidate' not in comparison_commands:
        raise pytest.UsageError('The comparison requires --relay-executable, --native-relay or --relay-wheel')
    return comparison_commands


@pytest.fixture
def relay(request, tmp_path, comparison_commands):
    return Relay(comparison_commands[request.param], tmp_path)
