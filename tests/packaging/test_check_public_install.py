"""The public install check: where it may run, which release it expects and what a new person must get."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import check_public_install as public_install
import pytest

WORKING = {
    '--version': 'daecore 0.4.8\n',
    'setup': 'Ready on this device\n',
    'remember': 'Saved\n',
    'search': f'loading\n{json.dumps({"ok": True, "items": [{"excerpt": f"The {public_install.TOKEN} note"}]})}\ndone\n',
    'update': 'Daecore is already up to date (0.4.8)\n',
}


@pytest.fixture
def hosted(monkeypatch, tmp_path):
    """A fresh account on a GitHub-hosted runner."""
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    monkeypatch.setenv('RUNNER_ENVIRONMENT', 'github-hosted')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    return tmp_path


@pytest.fixture
def account(hosted, monkeypatch):
    """Answer every command as a working installation does; a test changes the answer it is about."""
    answers, steps = dict(WORKING), []

    def respond(command, *, env, input, **options):
        installer = 'daecore' not in Path(command[0]).name
        step = 'installer' if installer else command[1]
        steps.append((step, command, env, input))
        answer = answers.get(step, '')
        code, text = answer if isinstance(answer, tuple) else (0, answer)
        return subprocess.CompletedProcess(command, code, text if 'stdout' in options else None)

    monkeypatch.setattr(public_install.subprocess, 'run', respond)
    monkeypatch.setattr(public_install.time, 'sleep', lambda seconds: None)
    monkeypatch.setattr(public_install, 'newest_published', lambda: '0.4.8')
    monkeypatch.setattr(public_install, 'with_desktop_keyring', lambda environment: environment)
    return answers, steps


@pytest.mark.parametrize('runner', [{}, {'GITHUB_ACTIONS': 'true', 'RUNNER_ENVIRONMENT': 'self-hosted'}])
def test_it_never_starts_on_a_persons_computer(monkeypatch, runner):
    """It would install Daecore in the real home folder and leave it there."""
    for name in ('GITHUB_ACTIONS', 'RUNNER_ENVIRONMENT'):
        monkeypatch.delenv(name, raising=False)
    for name, value in runner.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(public_install.subprocess, 'run', lambda *args, **options: pytest.fail('started a program'))
    monkeypatch.setattr(public_install, 'newest_published', lambda: pytest.fail('asked PyPI'))
    with pytest.raises(SystemExit, match='your real home folder'):
        public_install.main([])


def test_an_account_that_holds_daecore_is_refused(account, hosted):
    (hosted / '.daecore').mkdir()
    with pytest.raises(SystemExit, match='already holds a Daecore home'):
        public_install.main([])
    assert account[1] == []


def test_a_new_person_gets_the_release_a_working_setup_and_their_memory(account, capsys):
    _, steps = account
    assert public_install.main(['--version', '0.4.8']) == 0
    assert [step for step, *_ in steps] == [
        'installer', '--version', 'setup', '--version', 'remember', 'search', 'update']
    assert 'first setup work with Daecore 0.4.8' in capsys.readouterr().out


@pytest.mark.parametrize(('step', 'answer', 'problem'), [
    ('installer', (1, ''), 'exited with 1'),
    ('--version', 'daecore 0.4.7\n', "installed command answers 'daecore 0.4.7', not daecore 0.4.8"),
    ('setup', (4, 'Set up in part'), 'exited with 4'),
    ('remember', (1, ''), 'exited with 1'),
    # An empty answer still repeats the searched word.
    ('search', json.dumps({'ok': True, 'query': public_install.TOKEN, 'items': []}), 'never returned the saved memory'),
    ('search', (1, json.dumps({'ok': False, 'code': 'models_warming'})), 'never returned the saved memory'),
    ('update', 'Daecore 0.4.9 is installed\n', 'found something to update'),
])
def test_any_step_that_fails_a_new_person_fails_the_check(account, step, answer, problem):
    account[0][step] = answer
    with pytest.raises(SystemExit, match=problem):
        public_install.main([])


def test_a_failed_setup_shows_the_services_own_log(account, monkeypatch, hosted, capsys):
    def fail(command, environment, **_options):
        if command[1:2] == ['setup']:
            (hosted / '.daecore').mkdir()
            (hosted / '.daecore' / 'daemon-boot.log').write_text('the port is taken', encoding='utf-8')
            raise SystemExit('daecore exited with 1.')
        return 'daecore 0.4.8'

    monkeypatch.setattr(public_install, 'run', fail)
    with pytest.raises(SystemExit, match='exited with 1'):
        public_install.main([])
    assert 'the port is taken' in capsys.readouterr().out


def test_the_log_can_hold_every_character_daecore_prints(account, monkeypatch):
    """Windows gives a piped log an encoding without the check mark, and printing it would stop the check."""
    account[0]['update'] = '\u2713 Daecore is already up to date\n'
    log = io.BytesIO()
    monkeypatch.setattr(sys, 'stdout', io.TextIOWrapper(log, encoding='cp1252'))
    assert public_install.main([]) == 0
    assert '\u2713 Daecore is already up to date' in log.getvalue().decode('utf-8')


def test_the_installer_runs_as_a_new_account_would_run_it(account, monkeypatch, hosted):
    """The runner's own Python, uv or settings could hide what a new person is missing."""
    tools = str(hosted / 'workflow-tools')
    monkeypatch.setenv('PATH', tools + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('DAECORE_HOME', str(hosted / 'elsewhere'))
    monkeypatch.setenv('PYTHONPATH', str(hosted / 'src'))
    public_install.main([])
    (_, command, environment, script), *later = account[1]
    for _, _, seen, _ in account[1]:
        assert tools not in seen['PATH'] and 'DAECORE_HOME' not in seen and 'PYTHONPATH' not in seen
    commands = str(hosted / '.local' / 'bin')
    assert commands not in environment['PATH'], 'only a new terminal knows the folder the installer adds'
    assert all(seen['PATH'].endswith(os.pathsep + commands) for _, _, seen, _ in later)
    if os.name == 'nt':
        assert command[1:4] == ['-NoProfile', '-ExecutionPolicy', 'Restricted']
        assert command[-1] == 'Get-Content -Raw install.ps1 | Invoke-Expression'
    else:
        assert command == ['/bin/sh'] and script == (public_install.ROOT / 'install.sh').read_text(encoding='utf-8')


def _serve(monkeypatch, *listings):
    """Answer the index with each listing in turn, then repeat the last."""
    answers = [json.dumps({'files': files}).encode() for files in listings]

    def urlopen(request, timeout):
        assert request.full_url == public_install.INDEX and 'simple.v1+json' in request.get_header('Accept')
        return io.BytesIO(answers.pop(0) if len(answers) > 1 else answers[0])

    monkeypatch.setattr(public_install.urllib.request, 'urlopen', urlopen)


def _wheel(version, **state):
    return {'filename': f'daecore-{version}-py3-none-win_amd64.whl', **state}


def test_the_newest_release_is_the_highest_final_version_uv_can_use(monkeypatch):
    _serve(monkeypatch, [_wheel('0.4.9'), _wheel('0.4.10', yanked=False), _wheel('0.4.11', yanked='broken'),
                         _wheel('0.5.0rc1'), {'filename': 'daecore-0.4.12.tar.gz'}])
    assert public_install.newest_published() == '0.4.10'


def test_a_release_is_awaited_until_every_look_at_the_index_names_it(monkeypatch):
    waits = []
    monkeypatch.setattr(public_install.time, 'sleep', waits.append)
    before, after = [_wheel('0.4.8')], [_wheel('0.4.8'), _wheel('0.4.9')]
    # The second round meets one server that is still behind.
    _serve(monkeypatch, *[before] * public_install.LOOKS, after, before, after)
    assert public_install.expected_version('0.4.9') == '0.4.9' and waits == [30, 30]
    assert public_install.expected_version('') == '0.4.9'
    with pytest.raises(SystemExit, match='never named 0.4.10'):
        public_install.expected_version('0.4.10', attempts=2)


@pytest.mark.parametrize(('system', 'started'), [('linux', True), ('darwin', False), ('win32', False)])
def test_only_linux_needs_a_keyring_unlocked_for_it(monkeypatch, tmp_path, system, started):
    seen = []
    monkeypatch.setattr(public_install.sys, 'platform', system)
    monkeypatch.setenv('DBUS_SESSION_BUS_ADDRESS', 'unix:path=/tmp/bus')
    monkeypatch.setattr(public_install.tempfile, 'mkdtemp', lambda prefix: str(tmp_path))
    monkeypatch.setattr(public_install, 'LinuxKeyring', lambda environment, session: seen.append(environment) or session)
    environment = public_install.with_desktop_keyring({'HOME': 'home'})
    assert bool(seen) is started
    assert environment == {'HOME': 'home', **({'DBUS_SESSION_BUS_ADDRESS': 'unix:path=/tmp/bus',
                                               'XDG_RUNTIME_DIR': str(tmp_path)} if started else {})}
