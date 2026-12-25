"""Opt-in checks for a built native relay paired with an installation's launcher."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

import _daecore_entry
from daecore import relay_payload
from daecore.daemon import runtime
from daecore.paths import native_relay_folder
from daecore.relay_support import home_location
from tests._helpers.relay_install import bundled_runtime
from tests._helpers.runtime_targets import entry_python, make_runtime_target, site_packages
from tests.relay._support import RELAY_FILE
from tests.relay.contract._native import native_command
from tests.relay.contract._peer import serving
from tests.relay.contract._process import WAIT, Relay, result


@pytest.fixture
def installed(tmp_path, pytestconfig, relay_commands, monkeypatch, runtime_replacement_authority):
    if not (pytestconfig.getoption('--native-relay') or pytestconfig.getoption('--relay-wheel')):
        raise pytest.UsageError('The portable relay drill requires --native-relay or --relay-wheel')
    source = Path(relay_commands['reference'][0])
    private = tmp_path / 'private β'
    for key in ('LOCALAPPDATA', 'XDG_DATA_HOME', 'HOME'):
        monkeypatch.setenv(key, str(private))
    launcher = native_relay_folder().with_name('mcp_relay.py')
    assert launcher.is_relative_to(private)
    launcher.parent.mkdir(parents=True)
    shutil.copyfile(relay_commands['reference'][-1], launcher)
    binary = launcher.with_name(source.name)
    relay = Relay(native_command(binary, launcher), tmp_path)
    monkeypatch.setenv('DAECORE_HOME', str(relay.home))
    runtime.flip_to(_target(relay, 'daecore-first', Path(relay_commands['reference'][-1])))
    shutil.copy2(source, binary)
    return relay, launcher


def _target(relay, name, helper):
    target = make_runtime_target(relay.home, name)
    shutil.copyfile(helper, site_packages(target) / 'daecore' / 'relay.py')
    return target


def _refused(relay, command, url):
    child = subprocess.run(command, cwd=relay.workspace, env=relay.environment(url),
                           input=b'{"jsonrpc":"2.0","method":"tools/list","id":1}\n',
                           capture_output=True, timeout=WAIT)
    assert child.returncode == 2 and not child.stdout
    assert b'daecore doctor' in child.stderr and b'Traceback' not in child.stderr


def _private_interpreter(tmp_path):
    """Give the relay an actual Python without adding links to the test runner."""
    private = _daecore_entry.managed_python_root()
    assert private.is_relative_to(tmp_path)
    version = '.'.join(map(str, sys.version_info[:3]))
    base = private / f'cpython-{version}-test-x86_64-none'
    source = Path(sys._base_executable).resolve()
    if os.name == 'nt':
        base.mkdir(parents=True)
        for image in (source, source.with_name('pythonw.exe'), *source.parent.glob('*.dll')):
            shutil.copyfile(image, base / image.name)
        for folder in ('Lib', 'DLLs'):
            shutil.copytree(source.parent / folder, base / folder,
                            ignore=shutil.ignore_patterns('site-packages', '__pycache__', 'test'))
        return base / 'pythonw.exe'
    python = base / 'bin' / f'python{sys.version_info.major}.{sys.version_info.minor}'
    python.parent.mkdir(parents=True)
    shutil.copyfile(source, python)
    python.chmod(0o700)
    (base / 'lib').symlink_to(Path(sys.base_prefix) / 'lib', target_is_directory=True)
    return python


def test_only_the_managed_entry_accepts_the_exact_interpreter_pair(installed, tmp_path):
    relay, launcher = installed
    python = _private_interpreter(tmp_path)
    alias = python.with_name(relay_payload.PROGRAM)
    alias.hardlink_to(python)
    app = bundled_runtime(tmp_path / 'app', program=Path(relay.command[0]).read_bytes(),
                          helper=launcher.read_bytes(), notices=b'notices')
    (app / 'pyvenv.cfg').write_text(f'home = {python.parent}\nversion = {sys.version.split()[0]}\n', encoding='utf-8')
    runtime.publish_relay(app)
    managed = runtime.native_relay_command()
    with serving(relay) as peer:
        # A direct command cannot opt into the managed exception.
        direct = list(relay.command)
        direct[2] = str(python)
        _refused(relay, direct, peer.url)
        extra = tmp_path / 'third'
        extra.hardlink_to(python)
        _refused(relay, managed, peer.url)
        alias.unlink()
        shutil.copyfile(python, alias)
        _refused(relay, managed, peer.url)
        alias.unlink()
        if os.name != 'nt':
            alias.symlink_to(python.name)
            _refused(relay, managed, peer.url)
            alias.unlink()
        extra.rename(alias)
        assert not peer.requests
        with relay.connect(url=peer.url, command=managed) as host:
            assert host.call('tools/list', 1) == result(1, {'echo': 1})


def test_admission_requires_the_explicit_installation(installed):
    relay, launcher = installed
    binary, _, python, _, digest, _, _ = relay.command
    shutil.copyfile(launcher, relay.workspace / launcher.name)
    with serving(relay) as peer:
        for command in (
            [binary],
            [*relay.command, '--python', python],
            [*relay.command[:2], Path(python).name, *relay.command[3:]],
            [*relay.command[:4], '0' * len(digest), *relay.command[5:]],
            [*relay.command[:-1], launcher.name],
            [*relay.command[:-1], launcher.parent / '..' / launcher.parent.name / launcher.name],
        ):
            _refused(relay, command, peer.url)
        alias = launcher.with_suffix('.alias')
        alias.hardlink_to(launcher)
        _refused(relay, relay.command, peer.url)
        alias.unlink()
        launcher.unlink()
        _refused(relay, relay.command, peer.url)
        launcher.write_bytes(b'X' * RELAY_FILE.stat().st_size)
        _refused(relay, relay.command, peer.url)
        assert not peer.requests
        shutil.copyfile(RELAY_FILE, launcher)
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/list', 1) == result(1, {'echo': 1})


def test_repair_rechecks_the_installed_launcher_before_switching_homes(installed, tmp_path):
    relay, launcher = installed
    pointer = home_location.home_pointer_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_bytes(home_location.encode_home_pointer(relay.home))
    with serving(relay, ttl=4) as peer, relay.connect(url=peer.url, use_pointer=True) as host:
        assert host.call('tools/list', 1) == result(1, {'echo': 1})
        assert peer.current.acquired.wait(WAIT)
        moved = tmp_path / 'moved'
        moved.mkdir(mode=0o700)
        peer.home = moved
        peer.publish()
        (relay.home / 'daemon.pid').unlink()
        launcher.write_bytes(b'X' * RELAY_FILE.stat().st_size)
        replacement = pointer.with_suffix('.new')
        replacement.write_bytes(home_location.encode_home_pointer(moved))
        replacement.replace(pointer)
        assert host.call('tools/call', 2, name='remember')['error']['code'] == -32000
        assert not peer.matching('tools/call')
        shutil.copyfile(RELAY_FILE, launcher)
        assert host.call('tools/call', 3, name='recall') == result(3, {'echo': 3})
        assert [frame['id'] for frame in peer.matching('tools/call')] == [3]


def test_compatible_update_and_rollback_keep_open_pipes(installed, reference_command, relay_commands):
    relay, launcher = installed
    old = runtime.current_target()
    assert old is not None
    new = _target(relay, 'daecore-next', Path(relay_commands['reference'][-1]))
    original_command = [*reference_command[:-1], str(launcher)]
    with serving(relay) as peer, relay.connect(url=peer.url, command=original_command) as original:
        assert original.call('tools/list', 1) == result(1, {'echo': 1})
        with relay.connect(url=peer.url) as current:
            assert current.call('tools/list', 2) == result(2, {'echo': 2})
            shutil.copyfile(runtime.relay_source(new), launcher)
            runtime.flip_to(new)
            assert runtime.current_target() == new
            peer.replace()
            with relay.connect(url=peer.url) as fresh:
                for rid, host in enumerate((original, current, fresh), 3):
                    assert host.call('tools/call', rid, name='remember') == result(rid, {'echo': rid})
            launcher.write_bytes(b'broken update')
            _refused(relay, relay.command, peer.url)
            shutil.copyfile(runtime.relay_source(old), launcher)
            runtime.restore_current_target(old)
            assert runtime.current_target() == old
            with relay.connect(url=peer.url) as repaired:
                for rid, host in enumerate((current, repaired), 6):
                    assert host.call('tools/list', rid) == result(rid, {'echo': rid})
        assert [f['id'] for f in peer.matching('tools/call')] == [3, 4, 5]


def test_cold_start_reaches_only_the_selected_runtime(installed, monkeypatch):
    """Run the actual election and handoff, stopping at a recording service entry."""
    relay, _ = installed
    target = runtime.current_target()
    assert target is not None
    python = Path(entry_python(target))
    if os.name == 'nt':
        # Keep the venv redirector inside the disposable runtime. A host job
        # can also require PowerShell for the Windows broker.
        assert sys.prefix != sys.base_prefix
        shutil.copyfile(sys.executable, python)
    else:
        python.unlink()
        python.symlink_to(Path(sys._base_executable).resolve())
    cli = site_packages(target) / 'daecore' / 'cli.py'
    cli.write_text(
        'import json, sys\nfrom pathlib import Path\n'
        'out = Path(__file__).with_suffix(".json")\n'
        'tmp = out.with_suffix(".tmp")\n'
        'tmp.write_text(json.dumps(sys.argv[1:]))\ntmp.replace(out)\n',
        encoding='utf-8',
    )
    output = cli.with_suffix('.json')
    with socket.socket() as reserved:
        reserved.bind(('127.0.0.1', 0))
        port = str(reserved.getsockname()[1])
        monkeypatch.setenv('DAECORE_DAEMON_PORT', port)
        monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', str(WAIT))
        with relay.connect(broker=True) as host:
            deadline = time.monotonic() + WAIT
            while not output.exists() and host.process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert output.is_file(), list(relay.home.iterdir())
            assert json.loads(output.read_text()) == ['serve', '--host', '127.0.0.1', '--port', port]


def test_purge_during_use_leaves_a_clean_install_path(
    relay_commands, tmp_path, monkeypatch, runtime_replacement_authority,
):
    """A cached command cannot launch after purge. Reinstall only uses an intact set."""
    for key in ('LOCALAPPDATA', 'XDG_DATA_HOME', 'HOME'):
        monkeypatch.setenv(key, str(tmp_path))
    command = runtime.native_relay_command()
    folder = Path(command[-1]).parent
    assert folder.is_relative_to(tmp_path)
    relay = Relay(command, tmp_path)
    direct = relay_commands['reference']

    def install(name):
        python = _private_interpreter(tmp_path)
        app = bundled_runtime(tmp_path / name, program=Path(direct[0]).read_bytes(),
                              helper=Path(direct[-1]).read_bytes(), notices=name.encode())
        (app / 'pyvenv.cfg').write_text(f'home = {python.parent}\nversion = {sys.version.split()[0]}\n',
                                        encoding='utf-8')
        program = runtime.publish_relay(app)
        assert runtime.artifact_currency(app).relay.current
        return python, app, program.parent

    python, _, original = install('first')
    with serving(relay) as peer:
        with relay.connect(url=peer.url) as old:
            assert old.call('tools/call', 1, name='remember') == result(1, {'echo': 1})
            held = _daecore_entry.remove_managed_python(python)
            assert not python.exists()
            if folder.exists():
                # The Windows image or its manifest can block the entire
                # directory move. Refuse a launch and leave every file intact.
                assert os.name == 'nt' and held and str(folder) in held
                assert {p.name for p in original.iterdir()} == {
                    relay_payload.PROGRAM, relay_payload.NOTICES, 'mcp_relay.py', relay_payload.MANIFEST,
                }
                _refused(relay, command, peer.url)
            else:
                assert not Path(command[0]).exists()
            python, app, selected = install('second')
            assert selected != original
            with relay.connect(url=peer.url) as new:
                assert new.call('tools/call', 2, name='remember') == result(2, {'echo': 2})
        runtime.publish_relay(app)
        assert not original.exists() and runtime.artifact_currency(app).relay.current
        assert not _daecore_entry.sweep_retired_programs(_daecore_entry.managed_python_root())
        assert not list(folder.parent.glob('relay-removing-*'))
        assert _daecore_entry.remove_managed_python(python) is None
        assert not folder.exists()
        assert [frame['id'] for frame in peer.matching('tools/call')] == [1, 2]
