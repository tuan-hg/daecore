"""Opt-in checks with a genuine bundled app wheel, Core and private runtime directories."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import _daecore_entry
from daecore import package_install, relay_payload
from daecore.daemon import runtime
from daecore.daemon.runtime.packages import capture_packages
from daecore.status.process_memory import measure_process_memory
from tests._helpers.relay_install import bundled_runtime
from tests.relay.contract._native import native_command
from tests.relay.contract._peer import serving
from tests.relay.contract._process import WAIT, Relay, result


@pytest.fixture
def offline(released_trial, monkeypatch, tmp_path):
    """Never consult user settings or an index. A damaged test file must not touch the cache."""
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('UV_OFFLINE', '1')
    monkeypatch.setenv('UV_NO_INDEX', '1')
    monkeypatch.setenv('UV_PYTHON_DOWNLOADS', 'never')
    monkeypatch.setenv('UV_LINK_MODE', 'copy')
    monkeypatch.setenv('UV_FIND_LINKS', released_trial.tools.as_uri())
    return released_trial


@pytest.fixture
def staged(offline, tmp_path, monkeypatch):
    home = tmp_path / 'installation'
    home.mkdir(mode=0o700)
    for key in ('LOCALAPPDATA', 'XDG_DATA_HOME', 'HOME'):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv('DAECORE_HOME', str(home))
    packages = tmp_path / 'packages'
    packages.mkdir()
    for path in [*offline.tools.glob('*.whl'), offline.wheel.path]:
        assert path == offline.wheel.path or not path.name.startswith('daecore-')
        shutil.copyfile(path, packages / path.name)
    monkeypatch.setenv('UV_FIND_LINKS', packages.as_uri())
    staging = tmp_path / 'stage'
    staging.mkdir()
    # The real launcher requests a refresh. uv forbids that flag with
    # --offline, so keep --no-index and a single local source for this step.
    with monkeypatch.context() as stage:
        stage.delenv('UV_OFFLINE')
        stage.setenv('UV_FIND_LINKS', offline.wheel.path.parent.as_uri())
        problem = _daecore_entry.stage_release(offline.uv[0], None, staging)
    assert problem is None, problem
    return staging


def _install(staging, offline):
    # Run the actual staged release like the handover does. An inherited
    # PYTHONPATH would otherwise import this checkout during the drill.
    code = """
import sys
from pathlib import Path
stage = Path(sys.argv[1])
sys.path.insert(0, str(stage / 'release'))
from daecore import release_install
assert Path(release_install.__file__).is_relative_to(stage)
runtime = release_install.published_runtime({
    'home': str(stage.parent / 'installation'), 'python': sys.executable,
    'staging': str(stage), 'uv': sys.argv[2], 'mode': 'provision', 'argv': ['setup'],
})
(stage / 'selected').write_text(str(runtime), encoding='utf-8')
"""
    completed = subprocess.run([sys.executable, '-I', '-B', '-c', code, staging, offline.uv[0]],
                               cwd=staging, capture_output=True, timeout=240)
    assert completed.returncode == 0, completed.stderr.decode(errors='replace')
    return Path((staging / 'selected').read_text(encoding='utf-8'))


def test_install_reuses_only_a_working_relay_at_the_same_version(staged, offline):
    first = _install(staged, offline)
    program, helper = offline.wheel.installed(package_install.runtime_executable(first, 'python'))
    assert _install(staged, offline) == first
    # The installed app must pass its real first-run checks and publish the
    # command before any host settings have been written.
    python = package_install.runtime_executable(first, 'python')
    result = subprocess.run([python, '-I', '-B', '-m', 'daecore.entry', 'activate'],
                            cwd=staged, capture_output=True, timeout=300)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert runtime.current_target() == first
    command = runtime.native_relay_command()
    assert Path(command[0]).read_bytes() == program.read_bytes()
    program.write_bytes(b'x' * program.stat().st_size)
    repaired = _install(staged, offline)
    assert repaired != first and helper.is_file()
    assert program.read_bytes().startswith(b'x')
    offline.wheel.installed(package_install.runtime_executable(repaired, 'python'))
    assert _install(staged, offline) == repaired


def test_accelerator_reinstall_keeps_the_installed_relay_runnable(offline, tmp_path, monkeypatch):
    """Use the profile snapshot and actual uv installer before launching the resulting command."""
    offline.install()
    core, = offline.tools.glob('daecore_core-*.whl')
    _, launcher = offline.wheel.installed(offline.python)
    lock = (launcher.parent / '_release/core.lock').read_text(encoding='utf-8')
    assert '--hash=sha256:' + hashlib.sha256(core.read_bytes()).hexdigest() in lock.split()
    offline.run('pip', 'install', '--no-index', '--no-deps', '--link-mode', 'copy',
                '--python', offline.python, core)
    wheels = tmp_path / 'captured'
    wheels.mkdir()
    snapshot = capture_packages(offline.python.parent.parent, wheels)
    assert len(snapshot.wheels) == 2
    restored = tmp_path / 'restored'
    offline.run('venv', '--python', sys.executable, restored)
    python = package_install.runtime_executable(restored, 'python')
    # The reinstall must provide private relay files even with a shared cache.
    monkeypatch.setenv('UV_LINK_MODE', 'hardlink')
    package_install.install_wheels(str(python), snapshot.wheels, uv=offline.uv[0])
    snapshot.verify_and_restore_origins(restored)
    command = native_command(*offline.wheel.installed(python))
    relay = Relay(command, tmp_path)
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        assert host.call('tools/call', 1, name='remember') == result(1, {'echo': 1})
        assert len(peer.matching('tools/call')) == 1


def _exercise_switch(first, second, tmp_path):
    """Old pipes, new pipes and rollback all use one literal host command."""
    command = runtime.native_relay_command()
    root = Path(command[-1])
    assert root.is_relative_to(tmp_path)
    active = root / 'active'
    relay = Relay(command, tmp_path)
    runtime.publish_relay(first)
    a = active.resolve(strict=True)
    assert a.parent == root and runtime.artifact_currency(first).relay.current
    with serving(relay) as peer:
        with relay.connect(url=peer.url) as old:
            assert old.call('tools/call', 1, name='remember') == result(1, {'echo': 1})
            runtime.publish_relay(second)
            b = active.resolve(strict=True)
            assert b.parent == root and b != a
            assert runtime.artifact_currency(second).relay.current
            assert not runtime.artifact_currency(first).relay.current
            with relay.connect(url=peer.url) as new:
                assert new.call('tools/call', 2, name='remember') == result(2, {'echo': 2})
                assert measure_process_memory(None, relay.home)['connections']['processes'] == 2
                runtime.publish_relay(second)  # Collect idle copies. A is still open.
                assert (a / 'mcp_relay.py').is_file()
                runtime.publish_relay(first)
                assert active.resolve(strict=True) == a
                runtime.publish_relay(first)
                assert (b / 'mcp_relay.py').is_file()
                peer.replace()
                assert old.call('tools/call', 3, name='remember') == result(3, {'echo': 3})
                assert new.call('tools/call', 4, name='remember') == result(4, {'echo': 4})
                with relay.connect(url=peer.url) as restored:
                    assert restored.call('tools/call', 5, name='remember') == result(5, {'echo': 5})
            runtime.publish_relay(first)
            assert not b.exists() and a.is_dir()
            assert measure_process_memory(None, relay.home)['connections']['processes'] == 1
        assert [frame['id'] for frame in peer.matching('tools/call')] == [1, 2, 3, 4, 5]
    assert runtime.native_relay_command() == command
    assert not os.path.samefile(a / relay_payload.PROGRAM, runtime.relay_source(first).parent / '_relay'
                                / relay_payload.PROGRAM)


def _applications(offline, tmp_path, monkeypatch, pytestconfig):
    offline.install()
    program, helper = offline.wheel.installed(offline.python)
    # A changed notices file alone requires a new set. A second trusted
    # build with this same helper also exercises replacement of the program.
    previous = pytestconfig.getoption('--relay-previous')
    binary = program
    if previous:
        binary = Path(previous)
        assert binary.is_absolute() and binary.name == relay_payload.PROGRAM
        assert binary.read_bytes() != program.read_bytes()
    first = bundled_runtime(tmp_path / 'previous', program=binary.read_bytes(), helper=helper.read_bytes(),
                            notices=program.with_name(relay_payload.NOTICES).read_bytes() + b'\n')
    for key in ('LOCALAPPDATA', 'XDG_DATA_HOME', 'HOME'):
        monkeypatch.setenv(key, str(tmp_path))
    return first, offline.python.parent.parent


def test_command_survives_update_rollback_and_collection(
    offline, tmp_path, monkeypatch, runtime_replacement_authority, pytestconfig,
):
    _exercise_switch(*_applications(offline, tmp_path, monkeypatch, pytestconfig), tmp_path)


def test_new_launches_can_overlap_switches(offline, tmp_path, monkeypatch, runtime_replacement_authority, pytestconfig):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    a, b = _applications(offline, tmp_path, monkeypatch, pytestconfig)
    runtime.publish_relay(a)
    relay = Relay(runtime.native_relay_command(), tmp_path)
    rendezvous = Barrier(2, timeout=30)

    def call(url, rid):
        rendezvous.wait()
        with relay.connect(url=url) as host:
            return host.call('tools/call', rid, name='remember')

    with serving(relay) as peer, ThreadPoolExecutor(max_workers=1) as pool:
        for rid, target in enumerate([b, a] * 8):
            reply = pool.submit(call, peer.url, rid)
            rendezvous.wait()
            runtime.publish_relay(target)
            assert reply.result() == result(rid, {'echo': rid})
            assert runtime.artifact_currency(target).relay.current
        assert [frame['id'] for frame in peer.matching('tools/call')] == list(range(16))


def test_damaged_command_refuses_requests_before_contacting_a_service(
    offline, tmp_path, monkeypatch, runtime_replacement_authority, pytestconfig,
):
    _, target = _applications(offline, tmp_path, monkeypatch, pytestconfig)
    runtime.publish_relay(target)
    command = runtime.native_relay_command()
    relay = Relay(command, tmp_path)
    directory = Path(command[0]).resolve(strict=True).parent

    def refused(args):
        child = subprocess.run(args, env=relay.environment(peer.url), cwd=relay.workspace, capture_output=True,
                               input=b'{"jsonrpc":"2.0","method":"tools/call","id":1}\n', timeout=WAIT)
        assert child.returncode == 2 and not child.stdout
        assert b'daecore doctor' in child.stderr

    with serving(relay) as peer:
        refused([*command, '--extra'])
        refused([*command, '--console', '0' * 64])
        refused([*command[:-1], str(relay.workspace)])
        refused([*command[:-1], '.'])
        for name in ('install.json', 'mcp_relay.py', relay_payload.NOTICES):
            path = directory / name
            original = path.read_bytes()
            path.write_bytes(b'x' * len(original))
            refused(command)
            path.write_bytes(original)
            alias = tmp_path / 'alias'
            alias.hardlink_to(path)
            refused(command)
            alias.unlink()
        assert not peer.current.frames and not peer.current.leases
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 2, name='remember') == result(2, {'echo': 2})
        assert len(peer.matching('tools/call')) == 1
