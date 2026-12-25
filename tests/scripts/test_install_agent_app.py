"""The agent check installs unpinned third-party apps, so it runs only on a disposable machine."""
from __future__ import annotations

import json

import install_agent_app
import pytest
from install_agent_app import APPS

from tests.relay.contract import _readers

ELF = b'\x7fELF' + b'\0' * 12


def test_every_app_the_check_can_drive_can_be_installed():
    assert set(APPS) == set(_readers._COMMANDS)


@pytest.mark.parametrize(('runner', 'platform'), [('', 'linux'), ('self-hosted', 'linux'), ('github-hosted', 'win32')])
def test_nothing_is_installed_outside_a_hosted_linux_runner(monkeypatch, tmp_path, runner, platform):
    monkeypatch.setenv('RUNNER_ENVIRONMENT', runner)
    monkeypatch.setattr(install_agent_app.sys, 'platform', platform)
    monkeypatch.setattr(install_agent_app, 'install', lambda *_: pytest.fail('it installed an app'))
    with pytest.raises(SystemExit):
        install_agent_app.main(['codex', str(tmp_path / 'app'), str(tmp_path / 'readers.json')])


def test_the_program_is_found_wherever_the_package_keeps_it(tmp_path):
    deep = tmp_path / 'vendor' / 'x86_64-unknown-linux-musl' / 'codex'
    deep.mkdir(parents=True)
    (tmp_path / 'codex').write_text('#!/bin/sh\n')  # a script that only starts the program
    with pytest.raises(SystemExit, match='found 0'):
        install_agent_app.program(tmp_path, 'codex')
    (deep / 'codex').write_bytes(ELF)
    assert install_agent_app.program(tmp_path, 'codex') == (deep / 'codex').resolve()
    (tmp_path / 'other').mkdir()
    (tmp_path / 'other' / 'codex').write_bytes(ELF)
    with pytest.raises(SystemExit, match='found 2'):
        install_agent_app.program(tmp_path, 'codex')


@pytest.mark.parametrize('app', APPS)
def test_each_app_is_handed_over_in_the_form_the_check_reads(monkeypatch, tmp_path, app):
    monkeypatch.setenv('RUNNER_ENVIRONMENT', 'github-hosted')
    monkeypatch.setattr(install_agent_app.sys, 'platform', 'linux')
    home = tmp_path / 'app' / 'home'

    def installer(command, _home, *, check=True):
        """Leave the files each maker's installer leaves."""
        if command[0] == 'npm':
            _, platform, name = install_agent_app.NPM[app]
            target = tmp_path / 'app' / 'node_modules' / platform / 'bin' / name
        elif command[0] == 'bash':
            target = home / install_agent_app.INSTALLERS[app][1].replace('*', '2026.1.2-abc')
        else:
            target = tmp_path / 'app' / 'venv' / 'bin' / 'hermes'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(ELF)
        if app == 'cursor':
            target.with_name('node').write_bytes(ELF)

    class Answer:
        url = 'https://github.com/NousResearch/hermes-agent/releases/tag/v9.9.9'

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return b'#!/bin/sh\n'

    monkeypatch.setattr(install_agent_app, '_run', installer)
    monkeypatch.setattr(install_agent_app.urllib.request, 'urlopen', lambda *_args, **_kwargs: Answer())
    readers = tmp_path / 'readers.json'
    assert install_agent_app.main([app, str(tmp_path / 'app'), str(readers)]) == 0
    (name, paths), = json.loads(readers.read_text(encoding='utf-8')).items()
    assert name == app and len(paths) == (2 if app == 'cursor' else 1)
    if app == 'cursor':
        assert paths[0].endswith('node') and paths[1].endswith('index.js')
