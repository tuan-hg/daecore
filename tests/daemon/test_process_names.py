"""A role label must preserve the selected interpreter and its runtime."""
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
from daecore.subprocesses import no_window_kwargs, runtime_check_command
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
    assert json.loads(params.mcp_json_args) == [str(relay_script_path())]
    assert not relay.with_name(processes.RELAY_IMAGE).exists()
    for _ in range(2):
        runtime_enrollment.prepare_process_names(target)
    params = render.build_render_params(daecore_version='test')
    assert Path(params.mcp_command).name == processes.RELAY_IMAGE
    assert Path(params.mcp_command).samefile(relay)
    loader = ['-I', '-c', "import runpy, sys; del sys.argv[0]; runpy.run_path(sys.argv[0], run_name='__main__')"]
    assert json.loads(params.mcp_json_args) == [*(loader if os.name == 'nt' else []), str(relay_script_path())]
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


def _copy_windows_python(base):
    real = Path(sys._base_executable).resolve()
    for file in [real, real.with_name('pythonw.exe'), *real.parent.glob('*.dll')]:
        shutil.copyfile(file, base.parent / file.name)
    # Enough of the private interpreter to start in isolation.
    lib = base.parent / 'Lib'
    original = Path(sys.base_prefix) / 'Lib'
    for package in ('encodings', 'collections', 're', 'importlib'):
        shutil.copytree(original / package, lib / package, ignore=shutil.ignore_patterns('__pycache__'))
    for source in original.glob('*.py'):
        shutil.copyfile(source, lib / source.name)


def _signed(path):
    # Official Python builds can be signed. A signed x64 executable has a
    # nonempty certificate directory, unlike the managed uv distribution.
    import struct

    data = path.read_bytes()
    pe = struct.unpack_from('<I', data, 60)[0]
    return struct.unpack_from('<I', data, pe + 168)[0] != 0


def _check_label(path, original, title):
    import win32api

    native = win32api.GetFileVersionInfo
    prefix = '\\StringFileInfo\\000004b0\\'
    if _signed(original):
        assert path.samefile(original)
        return
    assert native(str(path), prefix + 'FileDescription') == title
    assert native(str(path), prefix + 'ProductName') == 'Daecore'
    for key in ('LegalCopyright', 'OriginalFilename', 'FileVersion', 'ProductVersion'):
        assert native(str(path), prefix + key) == native(str(original), prefix + key)
    data = original.read_bytes()
    start = data.index('VS_VERSION_INFO'.encode('utf-16-le')) - 6
    end = start + int.from_bytes(data[start:start + 2], 'little')
    labeled = path.read_bytes()
    assert labeled[:start] == data[:start] and labeled[end:] == data[end:]


def test_the_operating_system_sees_the_named_service_and_relay(layout):
    target, python, base = layout
    if os.name == 'nt':
        _copy_windows_python(base)
    else:
        python.unlink()
        python.symlink_to(sys.executable)
        # Run the relay hard link as Python too. Keep the interpreter's
        # relative library layout and copy only the executable and its mode.
        shutil.copy(sys._base_executable, base)
        (base.parent.parent / 'lib').symlink_to(Path(sys.base_prefix) / 'lib')
    runtime_enrollment.prepare_process_names(target)
    env = dict(os.environ)
    env.pop('__PYVENV_LAUNCHER__', None)
    env.pop('PYTHONHOME', None)
    command = startup.service_command(_serve(python), env)
    host = Path(command[0])
    params = render.build_render_params(daecore_version='test')
    relay = Path(params.mcp_command)
    assert host.name == processes.HOST_IMAGE
    assert relay.name == processes.RELAY_IMAGE
    if os.name == 'nt':
        # Task Manager groups a background tree by executable name. It
        # reads each expanded label from the file's version resource.
        assert host.name == 'Daecore.exe'
        _check_label(host, base, 'Daecore')
        _check_label(relay, base.with_name('pythonw.exe'), 'Daecore Agent Connection')
    for program in (host, relay):
        probe = 'import sys; print(sys.executable, flush=True); sys.stdin.read()'
        if program == relay and os.name == 'nt':
            script = relay_script_path()
            script.parent.mkdir(parents=True, exist_ok=True)
            script.write_text(
                "import sys\nassert __name__ == '__main__' and sys.argv == [__file__] and sys.flags.isolated\n"
                + probe, encoding='utf-8',
            )
            args = [str(program), *json.loads(params.mcp_json_args)]
        else:
            args = [str(program), '-I', '-c', probe]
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
        elif os.name == 'nt':
            assert Path(out.decode().strip()) == relay
        else:
            assert Path(out.decode().strip()).samefile(base)


@pytest.mark.skipif(os.name != 'nt', reason='Windows process grouping')
def test_each_role_runs_as_daecore_in_the_selected_environment(layout):
    from daecore import windows_processes as images

    target, python, base = layout
    _copy_windows_python(base)
    before = base.read_bytes()
    runtime_enrollment.prepare_process_names(target)
    service = Path(startup.service_command(_serve(python), {})[0])
    script = 'import sys; print(sys.executable)'
    original, _ = runtime_check_command(script, python=str(python))
    assert Path(original[0]) == python
    check, env = runtime_check_command(script, python=str(python), require_base=True)
    assert env['__PYVENV_LAUNCHER__'] == str(python)
    assert Path(check[0]) == images.worker_image(base, images.RUNTIME_CHECK)
    for role, title in (
        (processes.CPU_WORKER, 'Daecore CPU Worker'), (processes.GPU_WORKER, 'Daecore GPU Worker'),
        (processes.FILE_CHECK, 'Daecore File Check'), (images.RUNTIME_CHECK, 'Daecore Runtime Check'),
        (images.DOCUMENT_READER, 'Daecore Document Reader'),
    ):
        worker = images.worker_image(service, role)
        assert worker.name == service.name == 'Daecore.exe'
        _check_label(worker, base, title)
        argv = [str(worker), *check[1:]]
        result = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=20, **no_window_kwargs())
        assert result.returncode == 0, result.stderr
        assert Path(result.stdout.strip()) == python
    assert base.read_bytes() == before


@pytest.mark.skipif(os.name != 'nt', reason='Windows loader identity')
def test_mismatched_executables_or_libraries_never_select_another_python(layout):
    from daecore import windows_processes as images

    target, python, base = layout
    _copy_windows_python(base)
    runtime_enrollment.prepare_process_names(target)
    service = Path(startup.service_command(_serve(python), {})[0])
    worker = images.worker_image(service, processes.CPU_WORKER)
    if not _signed(base):
        assert worker != service
        assert images.worker_image(service, '../other') == service
        other = images.worker_image(service, processes.GPU_WORKER)
        worker.write_bytes(other.read_bytes())
        assert images.worker_image(service, processes.CPU_WORKER) == service
        # A byte-identical DLL copy is still a different file.
        library = other.with_name('python314.dll')
        library.unlink()
        shutil.copyfile(base.with_name(library.name), library)
        assert images.worker_image(service, processes.GPU_WORKER) == service
        helper = images.worker_image(service, processes.FILE_CHECK)
        helper.with_name('Daecore._pth').touch()
        assert images.worker_image(service, processes.FILE_CHECK) == service
    original = base.read_bytes()
    for path in (service, base.with_name(processes.RELAY_IMAGE)):
        data = path.read_bytes()
        path.unlink()
        path.write_bytes(data[:80] + bytes([data[80] ^ 1]) + data[81:])
    runtime_enrollment.prepare_process_names(target)
    assert startup.service_command(_serve(python), {}) == _serve(python)
    assert images.worker_image(service, processes.CPU_WORKER) == base
    assert Path(render.build_render_params(daecore_version='test').mcp_command) == base.with_name('pythonw.exe')
    assert base.read_bytes() == original


@pytest.mark.skipif(os.name != 'nt', reason='Windows filesystem capabilities')
def test_missing_library_links_keep_workers_on_the_verified_service(layout, monkeypatch):
    from daecore import windows_processes as images

    target, python, base = layout
    _copy_windows_python(base)

    def unavailable(*args, **kwargs):
        raise OSError('links unavailable')

    with monkeypatch.context() as patch:
        patch.setattr(os, 'link', unavailable)
        runtime_enrollment.prepare_process_names(target)
    command = startup.service_command(_serve(python), {})
    if _signed(base):
        assert command == _serve(python)
    else:
        service = Path(command[0])
        assert service.name == 'Daecore.exe'
        assert images.worker_image(service, processes.GPU_WORKER) == service


@pytest.mark.skipif(os.name != 'nt', reason='Windows executable-specific Python paths')
@pytest.mark.parametrize('override', ['python._pth', 'python314._pth', 'Daecore._pth'])
def test_a_distinct_python_search_path_keeps_the_original_launcher(layout, override):
    target, python, base = layout
    runtime_enrollment.prepare_process_names(target)
    assert Path(startup.service_command(_serve(python), {})[0]).name == 'Daecore.exe'
    base.with_name(override).touch()
    assert startup.service_command(_serve(python), {}) == _serve(python)
