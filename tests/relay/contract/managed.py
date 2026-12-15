"""Opt-in checks with a genuine bundled app wheel, Core and private runtime directories."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import _daecore_entry
from daecore import package_install
from daecore.daemon.runtime.packages import capture_packages
from tests.relay.contract._native import native_command
from tests.relay.contract._peer import serving
from tests.relay.contract._process import Relay, result


@pytest.fixture
def offline(wheel_trial, monkeypatch, tmp_path):
    """Never consult user settings or an index. A damaged test file must not touch the cache."""
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('UV_OFFLINE', '1')
    monkeypatch.setenv('UV_NO_INDEX', '1')
    monkeypatch.setenv('UV_PYTHON_DOWNLOADS', 'never')
    monkeypatch.setenv('UV_LINK_MODE', 'copy')
    monkeypatch.setenv('UV_FIND_LINKS', wheel_trial.tools.as_uri())
    return wheel_trial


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
    program.write_bytes(b'x' * program.stat().st_size)
    repaired = _install(staged, offline)
    assert repaired != first and helper.is_file()
    assert program.read_bytes().startswith(b'x')
    offline.wheel.installed(package_install.runtime_executable(repaired, 'python'))
    assert _install(staged, offline) == repaired


def test_accelerator_reinstall_keeps_the_installed_relay_runnable(offline, tmp_path):
    """Use the profile snapshot and actual uv installer before launching the resulting command."""
    offline.install()
    core, = offline.tools.glob('daecore_core-*.whl')
    lock = (package_install.RELEASE_LISTS / 'core.lock').read_text(encoding='utf-8')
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
    package_install.install_wheels(str(python), snapshot.wheels, uv=offline.uv[0])
    snapshot.verify_and_restore_origins(restored)
    command = native_command(*offline.wheel.installed(python))
    relay = Relay(command, tmp_path)
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        assert host.call('tools/call', 1, name='remember') == result(1, {'echo': 1})
        assert len(peer.matching('tools/call')) == 1
