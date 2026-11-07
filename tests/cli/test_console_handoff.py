"""Console-aware handoffs preserve host pipes without allocating a window."""
from __future__ import annotations

import ctypes
import io
import json
import os
import shutil
import subprocess
import sys
import uuid
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryFile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import _daecore_entry as entry
from daecore import term
from daecore.cli.commands import update as update_commands
from daecore.relay_support import runtime_selection
from tests._helpers.runtime_targets import make_runtime_target

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Windows console inheritance')
SRC = Path(__file__).resolve().parents[2] / 'src'


@pytest.fixture
def target(tmp_path, monkeypatch):
    target = make_runtime_target(tmp_path / 'home')
    (target.parent / 'current').write_text(str(target), encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(sys, 'argv', ['daecore-mcp'])
    return target


def _invoke(route: str):
    if route == 'stub':
        with pytest.raises(SystemExit) as done:
            entry.main()
        assert done.value.code == 0
    else:
        assert update_commands._run([sys.executable, '-c', 'pass'], quiet=route == 'quiet-update') == 0


@pytest.mark.parametrize('route', ['stub', 'update'])
@pytest.mark.parametrize('has_console', [False, True])
@pytest.mark.parametrize('broken_stream,kind', [
    (None, 'valid'), ('stdin', 'none'), ('stdout', 'none'), ('stderr', 'none'),
    ('stdout', 'closed'), ('stdin', 'unsupported'), ('stderr', 'invalid'),
])
def test_mocked_handoff_chooses_flags_and_handles(target, monkeypatch, route, has_console, broken_stream, kind):
    run = Mock(return_value=SimpleNamespace(returncode=0))
    with TemporaryFile() as valid, TemporaryFile() as closed:
        closed.close()
        unusable = {
            'none': None, 'closed': closed, 'unsupported': io.StringIO(),
            'invalid': SimpleNamespace(fileno=lambda: -1),
        }
        streams = {name: valid for name in ('stdin', 'stdout', 'stderr')}
        if broken_stream is not None:
            streams[broken_stream] = unusable[kind]
        with monkeypatch.context() as child:
            child.setattr(ctypes.windll.kernel32, 'GetConsoleWindow', Mock(return_value=42 if has_console else 0))
            child.setattr(subprocess, 'run', run)
            child.setattr(term, 'suspend_live_output', lambda **_kw: nullcontext())
            for name, stream in streams.items():
                child.setattr(sys, name, stream)
            _invoke(route)
        kwargs = run.call_args.kwargs
        if has_console:
            assert not kwargs.get('creationflags', 0)
        else:
            assert kwargs['creationflags'] == subprocess.CREATE_NO_WINDOW
        if has_console and route == 'stub':
            assert not {'stdin', 'stdout', 'stderr'} & kwargs.keys()
        else:
            for name in streams:
                expected = subprocess.DEVNULL if name == broken_stream else valid
                assert kwargs[name] is expected


def test_quiet_update_keeps_its_transcript_and_passes_host_stdin(target, monkeypatch):
    run = Mock(return_value=SimpleNamespace(returncode=0))
    with TemporaryFile() as stdin, monkeypatch.context() as child:
        child.setattr(ctypes.windll.kernel32, 'GetConsoleWindow', Mock(return_value=0))
        child.setattr(sys, 'stdin', stdin)
        child.setattr(subprocess, 'run', run)
        _invoke('quiet-update')
        kwargs = run.call_args.kwargs
        assert kwargs['creationflags'] == subprocess.CREATE_NO_WINDOW
        assert kwargs['stdin'] is stdin
        assert kwargs['stdout'].closed  # the completed diagnostic transcript
        assert kwargs['stderr'] == subprocess.STDOUT


_PROBE = (
    "import ctypes, json, sys; "
    "print(json.dumps({'console': ctypes.windll.kernel32.GetConsoleWindow(), "
    "'line': sys.stdin.readline()}), flush=True)"
)


@pytest.mark.parametrize('route', ['stub', 'update'])
def test_consoleless_parent_preserves_a_real_stdio_round_trip(target, tmp_path, monkeypatch, route):
    # Safety preflight: old code fails here with Popen never called. Only a
    # verified no-window dispatch may enter the real-process portion below.
    run = Mock(return_value=SimpleNamespace(returncode=0))
    with TemporaryFile() as stream, monkeypatch.context() as child:
        child.setattr(ctypes.windll.kernel32, 'GetConsoleWindow', Mock(return_value=0))
        child.setattr(subprocess, 'run', run)
        child.setattr(term, 'suspend_live_output', lambda **_kw: nullcontext())
        for name in ('stdin', 'stdout', 'stderr'):
            child.setattr(sys, name, stream)
        _invoke(route)
        assert run.call_args.kwargs.get('creationflags', 0) & subprocess.CREATE_NO_WINDOW
        assert all(run.call_args.kwargs.get(name) is stream for name in ('stdin', 'stdout', 'stderr'))

    if route == 'stub':
        shutil.copy2(Path(sys.prefix) / 'pyvenv.cfg', target / 'pyvenv.cfg')
        shutil.copy2(sys.executable, target / 'Scripts/python.exe')
        package = runtime_selection.installed_package_root(target)
        assert package is not None
        scripts = package / 'scripts'
        scripts.mkdir()
        (scripts / '__init__.py').write_text('', encoding='utf-8')
        (scripts / 'mcp_launcher.py').write_text('def main():\n    ' + _PROBE + '\n', encoding='utf-8')
        dispatch = "import _daecore_entry; sys.argv = ['daecore-mcp']; _daecore_entry.main()"
    else:
        dispatch = (
            "from daecore.cli.commands import update as update_commands; "
            f"sys.exit(update_commands._run([sys.executable, '-I', '-c', {_PROBE!r}]))"
        )
    parent = "import ctypes, sys; assert ctypes.windll.kernel32.GetConsoleWindow() == 0; " + dispatch
    env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONHOME', None)
    env.pop('__PYVENV_LAUNCHER__', None)
    result = subprocess.run(
        [sys.executable, '-u', '-c', parent], input='stdio round trip\n',
        capture_output=True, text=True, encoding='utf-8', timeout=30,
        cwd=tmp_path, env=env, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {'console': 0, 'line': 'stdio round trip\n'}


def test_source_wheel_backend_and_its_child_inherit_no_window(tmp_path):
    """Exercise quiet source builds without putting a regression on the user's desktop."""
    from ctypes import wintypes

    source = tmp_path / 'source'
    source.mkdir()
    (source / 'pyproject.toml').write_text(
        '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n',
        encoding='utf-8',
    )
    observe = (
        "import ctypes, json; "
        "k = ctypes.WinDLL('kernel32'); u = ctypes.WinDLL('user32'); "
        "k.GetConsoleWindow.restype = ctypes.c_void_p; "
        "u.IsWindowVisible.argtypes = [ctypes.c_void_p]; "
        "w = k.GetConsoleWindow(); "
        "print(json.dumps({'console': bool(w), 'visible': bool(w and u.IsWindowVisible(w))}))"
    )
    observations = tmp_path / 'consoles.json'
    backend = '''import contextlib, io, json, subprocess, sys, zipfile
from pathlib import Path
def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    report = io.StringIO()
    with contextlib.redirect_stdout(report):
        exec(OBSERVE)
    child = subprocess.run([sys.executable, '-c', OBSERVE], capture_output=True, text=True, check=True)
    Path(OBSERVATIONS).write_text(json.dumps([json.loads(report.getvalue()), json.loads(child.stdout)]))
    name = 'daecore-0.0.0-py3-none-any.whl'
    with zipfile.ZipFile(Path(wheel_directory) / name, 'w') as wheel:
        wheel.writestr('daecore/__init__.py', '')
        wheel.writestr('daecore-0.0.0.dist-info/METADATA', 'Metadata-Version: 2.1\\nName: daecore\\nVersion: 0.0.0\\n')
        wheel.writestr('daecore-0.0.0.dist-info/WHEEL', 'Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n')
        wheel.writestr('daecore-0.0.0.dist-info/RECORD', '')
    return name
'''
    (source / 'backend.py').write_text(
        f'OBSERVE = {observe!r}\nOBSERVATIONS = {str(observations)!r}\n' + backend,
        encoding='utf-8',
    )
    driver = (
        observe + '\nimport sys\nfrom pathlib import Path\nfrom daecore.package_install import require_uv\n'
        'from daecore.source_build import build_wheels\n'
        f'wheels = Path({str(tmp_path / "wheels")!r})\nwheels.mkdir()\n'
        f'result = build_wheels(Path({str(source)!r}), wheels, uv=require_uv(sys.executable), '
        'python=sys.executable, say=print)\n'
        'assert len(result.wheels) == 1 and result.version == "0.0.0"\n'
    )
    user = ctypes.WinDLL('user32', use_last_error=True)
    user.CreateDesktopW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
    ]
    user.CreateDesktopW.restype = wintypes.HANDLE
    user.CloseDesktop.argtypes = [wintypes.HANDLE]
    name = 'DaecoreBuildTest-' + uuid.uuid4().hex
    desktop = user.CreateDesktopW(name, None, None, 0, 0xF01FF, None)
    if not desktop:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        startup = subprocess.STARTUPINFO()
        startup.lpDesktop = name  # Never switched onto the user's screen.
        env = dict(os.environ, PYTHONPATH=str(SRC), UV_OFFLINE='1')
        result = subprocess.run(
            [sys.executable, '-u', '-c', driver], cwd=tmp_path, env=env,
            startupinfo=startup, creationflags=subprocess.CREATE_NEW_CONSOLE,
            capture_output=True, text=True, encoding='utf-8', timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        # The parent has a visible console on the isolated desktop: without
        # quiet-update suppression, the build would inherit it and this test fails.
        assert json.loads(result.stdout.splitlines()[0]) == {'console': True, 'visible': True}
        assert json.loads(observations.read_text()) == [
            {'console': False, 'visible': False}, {'console': False, 'visible': False},
        ]
    finally:
        assert user.CloseDesktop(desktop), ctypes.get_last_error()
