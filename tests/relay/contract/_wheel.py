"""Supply a verified, offline installation as the native arm of the pipe comparison."""
from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from tests.relay._support import ROOT
from tests.relay.contract._native import native_command

CORE_LOCK = 'daecore/_release/core.lock'


def released_app(wheel, tools, directory):
    """The app as a release ships it. Until its Core is published, use a copy that lists the Core under test.

    A published installation refuses a Core without a hash, and core.lock has none before that release.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / 'scripts'))
        import lock_runtime

    with zipfile.ZipFile(wheel.path) as app:
        pin = app.read(CORE_LOCK).decode('utf-8').strip()
        if '--hash=' in pin:
            return wheel
        cores = list(tools.glob('daecore_core-*.whl'))
        lock = lock_runtime.core_lock_text(cores, pin, require_all_platforms=False).encode('utf-8')
        directory.mkdir()
        released = directory / wheel.path.name
        with zipfile.ZipFile(released, 'w') as copy:
            for item in app.infolist():
                copy.writestr(item, _with_lock(item.filename, app.read(item), lock))
    return replace(wheel, path=released, sha256=hashlib.sha256(released.read_bytes()).hexdigest(),
                   members={**wheel.members, CORE_LOCK: hashlib.sha256(lock).hexdigest()})


def _with_lock(name, data, lock):
    if name == CORE_LOCK:
        return lock
    if not name.endswith('.dist-info/RECORD'):
        return data
    digest = base64.urlsafe_b64encode(hashlib.sha256(lock).digest()).rstrip(b'=').decode('ascii')
    row = f'{CORE_LOCK},sha256={digest},{len(lock)}'
    rows = [row if line.startswith(f'{CORE_LOCK},') else line for line in data.decode('utf-8').splitlines()]
    return '\n'.join([*rows, '']).encode('utf-8')


class WheelInstall:
    def __init__(self, config, directory, *, released=False):
        # Use the same verifier as the packaging tests, without leaving scripts
        # on the import path for the connection or its children.
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(str(ROOT / 'scripts'))
            from installation_verifier.relay_install import RelayWheel

        wheel = RelayWheel.read(Path(config.getoption('--relay-wheel')), config.getoption('--relay-wheel-sha256'))
        uv = shutil.which('uv')
        if not uv:
            raise pytest.UsageError('the Relay wheel drill requires uv on PATH')
        self.tools = Path(config.getoption('--relay-tools')).resolve(strict=True)
        if not self.tools.is_dir():
            raise pytest.UsageError('--relay-tools must name a local wheel directory')
        self.wheel = released_app(wheel, self.tools, directory / 'released') if released else wheel
        self.root = directory
        self.uv = [uv, '--no-config', '--offline', '--no-cache', '--no-python-downloads']
        venv = directory / 'private β'
        self.python = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        self.requirements = directory / 'wheel.txt'
        self.requirements.write_text(
            f'daecore @ {self.wheel.path.as_uri()} --hash=sha256:{self.wheel.sha256}\n', encoding='utf-8',
        )
        self.run('venv', '--python', sys.executable, venv)

    def run(self, *args):
        subprocess.run([*self.uv, *args], cwd=self.root, check=True, timeout=90)

    def install(self, *, repair=False):
        self.run('pip', 'install', '--python', self.python, '--no-index', '--find-links', self.tools,
                 '--only-binary', ':all:', '--link-mode', 'copy', '--require-hashes',
                 *(('--reinstall-package', 'daecore') if repair else ()), '-r', self.requirements,
                 '-r', ROOT / 'src/daecore/_release/tools.lock')
        self.run('pip', 'check', '--python', self.python)

    def command(self):
        return native_command(*self.wheel.installed(self.python))


def comparison_install(config, tmp_path_factory):
    """Test both native programs in the same recorded installation, in either collection order."""
    evidence = config.pluginmanager.get_plugin('relay-results')
    if evidence is not None and evidence.installation is not None:
        return evidence.installation
    install = WheelInstall(config, tmp_path_factory.mktemp('wheel'))
    install.install()
    if evidence is not None:
        evidence.installation = install
    return install
