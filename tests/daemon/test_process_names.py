"""A process name is another path to the selected Python, never another choice of Python."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

import _daecore_entry
from daecore import runtime_enrollment
from daecore.daemon import runtime, spawning
from daecore.paths import relay_script_path
from daecore.relay_support import processes, startup
from daecore.setup import render
from daecore.subprocesses import no_window_kwargs
from tests._helpers.runtime_targets import make_runtime_target
from tests.setup._rendering import interpreter_layout


@pytest.fixture
def layout(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    target = make_runtime_target(home)
    machine = interpreter_layout(monkeypatch, tmp_path / 'with spaces')
    base = Path(machine._base_executable)
    monkeypatch.setattr(_daecore_entry, 'managed_python_root', lambda: base.parent.parent)
    (target / 'pyvenv.cfg').write_text(f'home = {base.parent}\n', encoding='utf-8')
    monkeypatch.setattr(runtime, 'selected_relay_source', lambda: target / 'relay.py')
    python = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    return target, python, base


def _serve(python):
    return [str(python), '-I', '-m', 'daecore.cli', 'serve', '--port', '7453']


def test_enrollment_names_only_the_selected_interpreters(layout):
    target, python, base = layout
    expected = base if os.name == 'nt' else python
    relay = base.with_name('pythonw.exe') if os.name == 'nt' else base
    # Rendering and ordinary starts do not provision files.
    assert startup.service_command(_serve(python), {}) == _serve(python)
    params = render.build_render_params(daecore_version='test')
    assert Path(params.mcp_command) == relay
    assert not relay.with_name(processes.RELAY_IMAGE).exists()
    for _ in range(2):
        runtime_enrollment.prepare_process_names(target)
    params = render.build_render_params(daecore_version='test')
    assert Path(params.mcp_command).name == processes.RELAY_IMAGE
    assert Path(params.mcp_command).samefile(relay)
    assert json.loads(params.mcp_json_args) == [str(relay_script_path())]
    env = {}
    cmd = startup.service_command(_serve(python), env)
    assert cmd[1:] == _serve(python)[1:]
    assert Path(cmd[0]).name == processes.HOST_IMAGE
    assert Path(cmd[0]).samefile(expected)
    if os.name == 'nt':
        assert env == {'__PYVENV_LAUNCHER__': str(python)}
        # A direct start has already bypassed the venv redirector.
        direct = spawning.DaemonInterpreter(str(base), str(python), managed=True)
        direct_env = spawning.daemon_spawn_env(direct)
        assert startup.service_command(_serve(base), direct_env) == cmd
        assert direct_env['__PYVENV_LAUNCHER__'] == str(python)
    else:
        assert not env and Path(cmd[0]).resolve() == python.resolve()
    # Never apply a service name to an ordinary interpreter or a different command.
    for original in ([str(python), '-m', 'daecore.cli', 'serve'], [str(python), '-I', '-m', 'daecore.cli', 'status']):
        assert startup.service_command(original, {}) == original


def test_unrelated_interpreters_and_conflicting_names_are_left_alone(layout, monkeypatch, tmp_path):
    target, python, base = layout
    host = (base if os.name == 'nt' else python).with_name(processes.HOST_IMAGE)
    relay = base.with_name(processes.RELAY_IMAGE)
    with monkeypatch.context() as patch:
        patch.setattr(_daecore_entry, 'managed_python_root', lambda: tmp_path / 'different')
        runtime_enrollment.prepare_process_names(target)
        assert not host.exists() and not relay.exists()
    for name in (host, relay):
        name.write_bytes(b'unrelated program')
    runtime_enrollment.prepare_process_names(target)
    assert host.read_bytes() == relay.read_bytes() == b'unrelated program'
    env = {}
    assert startup.service_command(_serve(python), env) == _serve(python)
    assert env == {}
    params = render.build_render_params(daecore_version='test')
    assert Path(params.mcp_command).name == ('pythonw.exe' if os.name == 'nt' else 'python')


def test_a_volume_without_links_keeps_the_original_commands(layout, monkeypatch):
    target, python, base = layout

    def unavailable(*args, **kwargs):
        raise PermissionError('cannot create links')

    with monkeypatch.context() as patch:
        patch.setattr(os, 'link', unavailable)
        patch.setattr(os, 'symlink', unavailable)
        runtime_enrollment.prepare_process_names(target)
    assert startup.service_command(_serve(python), {}) == _serve(python)
    assert not base.with_name(processes.RELAY_IMAGE).exists()


def test_the_operating_system_sees_the_named_service_and_relay(layout, tmp_path):
    target, python, base = layout
    real = Path(getattr(sys, '_base_executable', sys.executable)).resolve()
    if os.name == 'nt':
        for file in [real, real.with_name('pythonw.exe'), *real.parent.glob('*.dll')]:
            shutil.copyfile(file, base.parent / file.name)
        # A small private interpreter layout, enough to start in isolation.
        lib = base.parent / 'Lib'
        original = Path(sys.base_prefix) / 'Lib'
        for package in ('encodings', 'collections', 're'):
            shutil.copytree(original / package, lib / package, ignore=shutil.ignore_patterns('__pycache__'))
        for source in original.glob('*.py'):
            shutil.copyfile(source, lib / source.name)
    else:
        python.unlink()
        python.symlink_to(sys.executable)
        # The relay is independent of the venv. An executable stand-in lets
        # the kernel exercise the actual hard link on macOS as well as Linux.
        shutil.copy2('/bin/cat', base)
    runtime_enrollment.prepare_process_names(target)
    env = dict(os.environ)
    env.pop('__PYVENV_LAUNCHER__', None)
    env.pop('PYTHONHOME', None)
    command = startup.service_command(_serve(python), env)
    host = Path(command[0])
    relay = Path(render.build_render_params(daecore_version='test').mcp_command)
    assert host.name == processes.HOST_IMAGE
    assert relay.name == processes.RELAY_IMAGE
    for program in (host, relay):
        if program == relay and os.name != 'nt':
            args = [str(program)]
        else:
            args = [str(program), '-I', '-c', 'import sys; print(sys.executable, flush=True); sys.stdin.read()']
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env=env if program == host else None, **no_window_kwargs()) as child:
            try:
                live = psutil.Process(child.pid)
                if os.name == 'nt' or sys.platform.startswith('linux'):
                    assert live.name() == program.name
                else:
                    assert Path(live.cmdline()[0]).name == program.name
                out, err = child.communicate(b'', timeout=20)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
        assert child.returncode == 0, err
        if program == host:
            assert Path(out.decode().strip()).resolve() == python.resolve()
