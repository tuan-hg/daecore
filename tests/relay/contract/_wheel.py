"""Supply a verified, offline installation as the native arm of the pipe comparison."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.relay._support import ROOT
from tests.relay.contract._native import native_command


class WheelInstall:
    def __init__(self, config, directory):
        # Use the same verifier as the packaging tests, without leaving scripts
        # on the import path for the connection or its children.
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(str(ROOT / 'scripts'))
            from installation_verifier.relay_install import RelayWheel

        self.wheel = RelayWheel.read(Path(config.getoption('--relay-wheel')), config.getoption('--relay-wheel-sha256'))
        uv = shutil.which('uv')
        if not uv:
            raise pytest.UsageError('the Relay wheel drill requires uv on PATH')
        self.tools = Path(config.getoption('--relay-tools')).resolve(strict=True)
        if not self.tools.is_dir():
            raise pytest.UsageError('--relay-tools must name a local wheel directory')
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
