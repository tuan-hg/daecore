"""Exercise the direct program and the permanent managed command against the same peers."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from daecore.subprocesses import WINDOWS_RELAY_LOADER
from tests.relay._support import RELAY_FILE
from tests.relay.contract._evidence import InstalledResults
from tests.relay.contract._native import native_command, source_command
from tests.relay.contract._process import Relay
from tests.relay.contract._wheel import WheelInstall, comparison_install


def pytest_addoption(parser):
    parser.addoption('--host-readers', metavar='FILE', help='Trusted local host executables for the opt-in reader drill.')
    parser.addoption('--relay-evidence', metavar='FILE', help='Require a complete installed run and save its results.')
    parser.addoption('--relay-wheel', metavar='PATH', help='Install and test a verified platform wheel offline.')
    parser.addoption('--relay-wheel-sha256', metavar='DIGEST', help='Independent platform wheel SHA-256 from the builder.')
    parser.addoption('--relay-tools', metavar='DIR', help='Local wheels for uv and the locked installation dependencies.')
    parser.addoption('--native-relay', metavar='PATH', help='Test a built Rust relay with its installation arguments.')
    parser.addoption('--relay-models', metavar='DIR', help='Prepared models for the explicit quiet search drill.')
    parser.addoption('--relay-previous', metavar='PATH', help='Trusted previous Python (quiet) or Rust (managed) relay.')
    parser.addoption(
        '--relay-executable', metavar='PATH',
        help='Also exercise this trusted, absolute relay executable or standalone Python script.',
    )


def pytest_configure(config):
    destination = config.getoption('--relay-evidence')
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


def _compiled_program(path):
    return path.is_absolute() and path.is_file() and path.suffix.lower() != '.py'


def _direct(config):
    supplied = config.getoption('--native-relay')
    if supplied:
        binary = Path(supplied)
        if not _compiled_program(binary):
            raise pytest.UsageError('--native-relay requires an absolute compiled program path')
    else:
        return source_command()
    return native_command(binary, RELAY_FILE)


def pytest_generate_tests(metafunc):
    if 'relay' in metafunc.fixturenames:
        config = metafunc.config
        paired = _using_wheel(config) or config.getoption('--relay-executable')
        metafunc.parametrize('relay', ['reference', 'candidate'] if paired else ['candidate'], indirect=True)


def _using_wheel(config):
    options = [config.getoption(arg) for arg in ('--relay-wheel', '--relay-wheel-sha256', '--relay-tools')]
    if all(value is None for value in options):
        return False
    override = config.getoption('--native-relay') or config.getoption('--relay-executable')
    if not all(options) or override:
        raise pytest.UsageError('use --relay-wheel, --relay-wheel-sha256 and --relay-tools with no other candidate')
    return True


def _trial(config, directory, **options):
    if not _using_wheel(config):
        raise pytest.UsageError('this drill requires a platform wheel')
    return WheelInstall(config, directory, **options)


@pytest.fixture
def wheel_trial(pytestconfig, tmp_path):
    return _trial(pytestconfig, tmp_path)


@pytest.fixture
def released_trial(pytestconfig, tmp_path):
    """For drills that provision a managed runtime from the app's own locked lists."""
    return _trial(pytestconfig, tmp_path, released=True)


def _checkout_commands(pytestconfig):
    direct = _direct(pytestconfig)
    baseline = pytestconfig.getoption('--relay-executable')
    if not baseline:
        return {'candidate': direct, 'reference': direct}
    path = Path(baseline)
    if not path.is_absolute() or not path.is_file() or path.samefile(RELAY_FILE) or path.samefile(direct[0]):
        raise pytest.UsageError('--relay-executable requires a distinct, trusted absolute path')
    return {'candidate': direct, 'reference': _command(path)}


@pytest.fixture(scope='session')
def comparison_commands(pytestconfig, tmp_path_factory):
    if not _using_wheel(pytestconfig):
        return _checkout_commands(pytestconfig)

    from daecore.daemon import runtime
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    install = comparison_install(pytestconfig, tmp_path_factory)
    direct = install.command()
    with pytest.MonkeyPatch.context() as patch:
        for key in ('LOCALAPPDATA', 'XDG_DATA_HOME', 'HOME'):
            patch.setenv(key, str(install.root))
        command = runtime.native_relay_command()
        assert Path(command[0]).is_relative_to(install.root)
        with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
            program = runtime.publish_relay(install.python.parent.parent)
        assert program.samefile(command[0])
    return {'reference': direct, 'candidate': list(command)}


def _previous_script(path):
    return path.is_absolute() and path.is_file() and path.suffix == '.py' and not path.samefile(RELAY_FILE)


@pytest.fixture
def quiet_inputs(pytestconfig):
    models = Path(pytestconfig.getoption('--relay-models') or '')
    previous = Path(pytestconfig.getoption('--relay-previous') or '')
    if not models.is_absolute() or not models.is_dir():
        raise pytest.UsageError('The quiet drill requires --relay-models with an absolute models directory')
    if not _previous_script(previous):
        raise pytest.UsageError('The quiet drill requires --relay-previous with a trusted older Python script')
    return models, _command(previous)


@pytest.fixture
def reference_command(comparison_commands):
    return comparison_commands['reference']


@pytest.fixture
def relay_commands(comparison_commands):
    return comparison_commands


@pytest.fixture
def relay(request, tmp_path, comparison_commands):
    return Relay(comparison_commands[request.param], tmp_path)
