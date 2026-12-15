"""Opt-in checks with a genuine bundled app wheel, Core and private runtime directories."""
from __future__ import annotations

import hashlib
import sys

import pytest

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
