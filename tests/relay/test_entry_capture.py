"""Package entries capture handoffs; the independent seed routes their transport."""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.relay_support import environment
from tests.relay._support import load_relay

pytestmark = pytest.mark.ci


class ReachedBoundary(BaseException):
    pass


@pytest.fixture
def entry_values(monkeypatch):
    values = {name: 'entry-' + name for name in environment.HANDOFF_ENV_VARS}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('DAECORE_CLI', 'host-command')
    return values


@pytest.fixture
def entry_probe(entry_values):
    lease = os.environ.get('DAECORE_TEST_LAUNCH')

    def probe(owner=environment):
        def reached(*_args, **_kwargs):
            assert not environment.HANDOFF_ENV_VARS.intersection(os.environ)
            assert {name: owner.handoff_value(name) for name in entry_values} == entry_values
            assert os.environ['DAECORE_CLI'] == 'host-command'
            assert os.environ.get('DAECORE_TEST_LAUNCH') == lease
            raise ReachedBoundary
        return reached
    return probe


@pytest.mark.parametrize('command', ['status', 'serve', 'setup'])
def test_cli_captures_before_dispatch(monkeypatch, entry_probe, command):
    from daecore.cli import dispatch, main

    monkeypatch.setattr(sys, 'argv', ['daecore', command])
    monkeypatch.setattr(dispatch, '_dispatch', entry_probe())
    with pytest.raises(ReachedBoundary):
        main()


@pytest.mark.parametrize('source_entry', [False, True])
def test_mcp_captures_before_routing(monkeypatch, entry_probe, source_entry, tmp_path):
    from daecore import enablement
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(enablement, 'sentinel_state_any', entry_probe())
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ReachedBoundary):
        if source_entry:
            mcp_launcher.run_source_entrypoint(Path(mcp_launcher.__file__))
        else:
            mcp_launcher.main()


@pytest.mark.parametrize('protocol', [False, True])
def test_update_continuation_captures_before_custody(monkeypatch, entry_probe, protocol):
    from daecore.daemon import (
        update_ownership,
        update_transaction,
    )

    if protocol:
        monkeypatch.setattr(update_transaction.json, 'dumps', entry_probe())
    else:
        monkeypatch.setattr(update_ownership, 'update_owner_is_live', entry_probe())
    with pytest.raises(ReachedBoundary):
        update_transaction.main(['--protocol'] if protocol else ['request', '42', 'birth'])


@pytest.mark.parametrize('bundled', [False, True])
@pytest.mark.parametrize('broker', [False, True])
def test_relay_entries_capture_before_threads_or_request_reads(monkeypatch, entry_probe, bundled, broker):
    from daecore.relay_support import spawn_broker, transport

    owner = load_relay() if bundled else (spawn_broker if broker else transport)
    probe = entry_probe(owner if bundled else environment)
    with pytest.raises(ReachedBoundary):
        if broker:
            request = SimpleNamespace(read_bytes=probe, unlink=lambda **_kw: None)
            owner._run_daemon_spawn_broker(request)
        else:
            monkeypatch.setattr(owner, 'force_utf8_stdio', probe)
            owner.main()


@pytest.mark.parametrize('module_name', [
    'daecore.setup.bootstrap.doctor', 'daecore.setup.refresh_snapshot',
    'daecore.transfer._verify', 'daecore.testing.launch',
])
def test_helper_entries_capture_before_work(monkeypatch, entry_probe, module_name):
    module = importlib.import_module(module_name)
    if module_name == 'daecore.transfer._verify':
        monkeypatch.setattr(module.json, 'load', entry_probe())
    elif module_name == 'daecore.testing.launch':
        from daecore import term

        monkeypatch.setattr(term, 'step', entry_probe())
    else:
        monkeypatch.setattr(module.argparse, 'ArgumentParser', entry_probe())
    with pytest.raises(ReachedBoundary):
        if module_name == 'daecore.transfer._verify':
            module.main()
        else:
            module.main([])


def test_seed_selection_leaves_handoffs_for_the_package(monkeypatch, entry_values):
    import _daecore_entry

    def selecting(_home):
        assert {name: os.environ.get(name) for name in entry_values} == entry_values
        assert all(environment.handoff_value(name) is None for name in entry_values)
        raise ReachedBoundary

    monkeypatch.setattr(_daecore_entry, 'select_runtime', selecting)
    with pytest.raises(ReachedBoundary):
        _daecore_entry.main()


@pytest.mark.parametrize('command', ['daecore', 'daecore-mcp'])
def test_seed_fallthrough_is_captured_by_the_package_entry(monkeypatch, entry_probe, command):
    import _daecore_entry

    monkeypatch.setattr(sys, 'argv', [command])
    monkeypatch.setattr(_daecore_entry, 'select_runtime', lambda _home: _daecore_entry.RuntimeSelection(None, False))
    if command == 'daecore':
        from daecore.cli import dispatch

        monkeypatch.setattr(dispatch, '_dispatch', entry_probe())
    else:
        from daecore import enablement

        monkeypatch.setattr(enablement, 'sentinel_state_any', entry_probe())
    with pytest.raises(ReachedBoundary):
        _daecore_entry.main()


@pytest.mark.parametrize('platform', ['nt', 'posix'])
@pytest.mark.parametrize('command', ['daecore', 'daecore-mcp'])
def test_seed_redirect_delivers_only_the_commands_handoffs(monkeypatch, entry_values, tmp_path, platform, command):
    import _daecore_entry

    target = tmp_path / 'managed'
    monkeypatch.setattr(sys, 'argv', [command, 'original-argument'])
    monkeypatch.setattr(sys, 'prefix', str(tmp_path / 'unrecognized-seed'))
    monkeypatch.setattr(_daecore_entry, 'select_runtime', lambda _home: _daecore_entry.RuntimeSelection(target, True))
    forwarded = {
        'DAECORE_SERVE_HANDOFF', 'DAECORE_SPAWN_OUTCOME', 'DAECORE_INSTALL_TRANSACTION_ID',
        'DAECORE_UPDATE_CONVERGENCE',
    } if command == 'daecore' else set()
    stated = {'DAECORE_LAUNCHER_WAITING'} if command == 'daecore' and platform == 'nt' else set()

    def launched(argv, *, env, **_kwargs):
        assert argv[-1] == 'original-argument'
        assert environment.HANDOFF_ENV_VARS.intersection(env) == forwarded | stated
        assert all(env[name] == 'entry-' + name for name in forwarded)
        # A deletion follows from this one, so only the launcher can state it: no inherited value passes.
        assert all(env[name] == '1' for name in stated)
        assert env['DAECORE_CLI'] == 'host-command'
        assert env.get('DAECORE_TEST_LAUNCH') == os.environ.get('DAECORE_TEST_LAUNCH')
        assert {name: os.environ.get(name) for name in entry_values} == entry_values
        assert all(environment.handoff_value(name) is None for name in entry_values)
        raise ReachedBoundary

    entry_os = SimpleNamespace(**vars(os))
    entry_os.name = platform
    entry_os.execve = lambda _executable, argv, env: launched(argv, env=env)
    monkeypatch.setattr(_daecore_entry, 'os', entry_os)
    if platform == 'nt':
        import ctypes
        import subprocess

        def console_window():
            return 1

        monkeypatch.setattr(ctypes, 'windll', SimpleNamespace(kernel32=SimpleNamespace(GetConsoleWindow=console_window)), raising=False)
        # Simulated on another platform, the Windows-only launch flag must exist too.
        monkeypatch.setattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000, raising=False)
        monkeypatch.setattr(subprocess, 'run', launched)
    with pytest.raises(ReachedBoundary):
        _daecore_entry.main()
