"""Opt in with trusted local clients. No prompt, model request or personal profile is required."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from daecore.daemon.pidfile import read_pidfile
from tests._helpers.processes import kill_process_tree
from tests.relay._support import ROOT
from tests.relay.contract import _readers
from tests.relay.contract._qualification import install, run, write_hosts


@contextmanager
def _installed_service(box, python, env):
    """Run installed code, using the same test admission as the offline service comparison."""
    service = subprocess.Popen(
        [python, '-I', '-B', Path(__file__).with_name('_reader_service.py'), 'serve',
         '--host', '127.0.0.1', '--port', str(box.port)],
        env={**env, 'DAECORE_TEST_LAUNCH': os.environ['DAECORE_TEST_LAUNCH']}, cwd=box.workspace,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    try:
        deadline = time.monotonic() + 60
        while not (record := read_pidfile(box.home / 'daemon.pid')):
            if service.poll() is not None:
                pytest.fail(f'installed service exited with {service.returncode} during startup')
            if time.monotonic() >= deadline:
                pytest.fail('installed service did not publish its endpoint')
            time.sleep(0.05)
        assert record.fields['port'] == box.port
        yield
        assert service.poll() is None
    finally:
        if service.poll() is None:
            kill_process_tree(service)


@contextmanager
def _only_this_host(box, host):
    """A client importing another app's registration must not pass for a native reader."""
    from installation_verifier.host_registrations import paths

    moved = {}
    try:
        for other, files in paths(box).items():
            if other != host:
                for path in files:
                    hidden = box.root / f'other-{len(moved)}'
                    path.rename(hidden)
                    moved[path] = hidden
        yield
    finally:
        for path, hidden in moved.items():
            assert not path.exists(), 'a host wrote another registration'
            hidden.rename(path)


def _repair(box, python, env, command):
    """Exercise real republication. Leave the old set intact so a cached path can still run."""
    notices = Path(command[0]).resolve(strict=True).with_name('THIRD-PARTY.txt')
    saved = notices.read_bytes()
    try:
        notices.write_bytes(saved + b'\n')
        publish = """
import sys
from pathlib import Path
from daecore.daemon import operation_hooks, runtime
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope

operation_hooks.install()
with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
    runtime.publish_relay(Path(sys.prefix))
"""
        run([python, '-I', '-B', '-c', publish], box, env)
    finally:
        notices.write_bytes(saved)


@pytest.mark.e2e
def test_readers_follow_the_installed_command_after_repair(released_trial, pytestconfig, tmp_path, monkeypatch):
    clients = _readers.programs(pytestconfig.getoption('--host-readers'))
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    from installation_verifier import (
        host_registrations,
        host_wiring,
        relay_session,
        runner,
        sandbox,
    )
    from installation_verifier.managed_relay import ManagedRelay

    monkeypatch.setattr(sandbox, 'SANDBOX_BASE', tmp_path / 'runs')
    box = sandbox.create(installer='uv')
    try:
        # Some hosts deliberately discard DAECORE_HOME. The default inside
        # their disposable profile must lead to the same test service.
        box = replace(box, home=box.profile / '.daecore')
        box.home.mkdir(mode=0o700)
        (box.home / 'memory').mkdir()
        (box.home / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
        env = sandbox.child_env(box)
        python = install(released_trial, box, env)
        write_hosts(box, env, python)
        expected = ManagedRelay.for_install(released_trial.wheel, Path(sys._base_executable))
        drive = runner.Runner(box, None, managed_relay=expected)
        first = host_registrations.verify_all(drive)['selection']
        for host, program in clients.items():
            _readers.prepare(box, host, program)
        with _installed_service(box, python, env):
            command, settings = host_wiring.host_mcp_command(drive)
            held = relay_session.open_relay(command, drive.child_environment(environment=settings),
                                            cwd=box.workspace, timeout=30)
            assert held is not None
            with closing(held):
                for phase in ('before repair', 'after repair'):
                    if phase == 'after repair':
                        _repair(box, python, env, command)
                    selection = expected.verify(box, python)['selection']
                    assert (first == selection) == (phase == 'before repair')
                    if selection != first:
                        with pytest.raises(ValueError, match='running relay'):
                            expected.check_process(box, selection, held.pid)
                    print(phase, flush=True)
                    for host, program in clients.items():
                        with _only_this_host(box, host):
                            _readers.exercise(box, host, program, selection)
                    expected.check_process(box, first, held.pid)
                    assert held.answers(timeout=30)
    finally:
        sandbox.remove(box)
