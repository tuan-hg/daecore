"""Install the published Daecore as a new person does, then finish its first setup.

The public one-line installer fetches the release from PyPI. Setup then uses the account's real home and the
system's own key storage, which a sandboxed installation never touches. CI runs this after each release and
every night.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from installation_verifier.linux_keyring import LinuxKeyring
from release_run import STABLE_TAG

ROOT = Path(__file__).resolve().parents[1]
# uv installs from this index. PyPI's JSON pages can show a new release before this index does.
INDEX = 'https://pypi.org/simple/daecore/'
# Each look can reach another of PyPI's servers, and they disagree for a while after a release.
LOOKS = 5
TOKEN = 'zarvintel'


def require_new_hosted_account() -> None:
    """Refuse a person's computer: this check installs Daecore in the real home folder and keeps it."""
    if os.environ.get('GITHUB_ACTIONS') != 'true' or os.environ.get('RUNNER_ENVIRONMENT') != 'github-hosted':
        raise SystemExit('This check installs Daecore in your real home folder. It runs only on a GitHub-hosted runner.')
    if os.path.lexists(Path.home() / '.daecore'):
        raise SystemExit('This account already holds a Daecore home, so it cannot stand for a new person.')


def newest_published() -> str:
    """The newest final version with a usable wheel in the index."""
    request = urllib.request.Request(INDEX, headers={
        'Accept': 'application/vnd.pypi.simple.v1+json', 'User-Agent': 'daecore-release'})
    with urllib.request.urlopen(request, timeout=60) as response:
        files = json.load(response)['files']
    versions = {file['filename'].split('-')[1] for file in files
                if file['filename'].endswith('.whl') and not file.get('yanked')}
    return max((version for version in versions if STABLE_TAG.fullmatch(f'v{version}')),
               key=lambda version: tuple(map(int, version.split('.'))))


def expected_version(released: str, *, attempts: int = 20, wait: float = 30) -> str:
    """What the installer must install: the version just released once every look names it, or the newest one."""
    if not released:
        return newest_published()
    for attempt in range(1, attempts + 1):
        others = {newest_published() for _ in range(LOOKS)} - {released}
        if not others:
            return released
        print(f'PyPI still names {" and ".join(sorted(others))} as the newest Daecore, not {released}', flush=True)
        if attempt < attempts:
            time.sleep(wait)
    raise SystemExit(f'PyPI never named {released} as the newest Daecore.')


def account_environment() -> dict[str, str]:
    """What a new account's terminal holds: none of the workflow's Python, tools or settings."""
    if os.name == 'nt':
        system = os.environ['SystemRoot']
        folders = [rf'{system}\System32', system, rf'{system}\System32\Wbem',
                   rf'{system}\System32\WindowsPowerShell\v1.0']
        kept = {name: value for name, value in os.environ.items() if name not in ('DAECORE_HOME', 'PYTHONPATH')}
        return {**kept, 'PATH': ';'.join(folders)}
    kept = {name: os.environ[name] for name in ('USER', 'LOGNAME', 'LANG', 'TMPDIR') if name in os.environ}
    return {**kept, 'HOME': str(Path.home()), 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin',
            'SHELL': '/bin/zsh' if sys.platform == 'darwin' else '/bin/bash'}


def with_desktop_keyring(environment: dict[str, str]) -> dict[str, str]:
    """A Linux desktop unlocks its keyring at login; dbus-run-session gives this process a private one."""
    if sys.platform != 'linux':
        return environment
    session = {'DBUS_SESSION_BUS_ADDRESS': os.environ['DBUS_SESSION_BUS_ADDRESS'],
               'XDG_RUNTIME_DIR': tempfile.mkdtemp(prefix='daecore-session-')}
    return {**environment, **LinuxKeyring(environment, session)}


def run(command: list[str], environment: dict[str, str], *, timeout: float = 300, script: str = '',
        read: bool = False, required: bool = True) -> str:
    """Run one step in the log's view; with ``read``, return what it printed."""
    print('>', *command, flush=True)
    # A step that is not read prints straight to the log, so one that hangs still shows how far it got.
    output = {'stdout': subprocess.PIPE, 'stderr': subprocess.STDOUT} if read else {}
    done = subprocess.run(command, env=environment, cwd=ROOT, input=script, text=True, encoding='utf-8',
                          errors='replace', timeout=timeout, check=False, **output)
    printed = done.stdout or ''
    print(printed, end='', flush=True)
    if required and done.returncode:
        raise SystemExit(f'{Path(command[0]).name} exited with {done.returncode}.')
    return printed


def run_public_installer(environment: dict[str, str]) -> None:
    """Run the installer's text as the README's one-line command does."""
    if os.name != 'nt':
        run(['/bin/sh'], environment, timeout=900, script=(ROOT / 'install.sh').read_text(encoding='utf-8'))
        return
    powershell = rf"{os.environ['SystemRoot']}\System32\WindowsPowerShell\v1.0\powershell.exe"
    run([powershell, '-NoProfile', '-ExecutionPolicy', 'Restricted', '-Command',
         'Get-Content -Raw install.ps1 | Invoke-Expression'], environment, timeout=900)


def finish_first_setup(daecore: str, environment: dict[str, str]) -> None:
    with tempfile.TemporaryDirectory() as folder:
        plan = Path(folder) / 'plan.yaml'
        plan.write_text('version: 1\nhosts: {}\n', encoding='utf-8')
        try:
            run([daecore, 'setup', '--plan', str(plan), '--yes'], environment, timeout=2400)
        except (SystemExit, subprocess.TimeoutExpired):
            # Setup names no cause itself when the service did not start: the service's own log holds it.
            log = Path.home() / '.daecore' / 'daemon-boot.log'
            if log.is_file():
                print(log.read_text(encoding='utf-8', errors='replace')[-20000:], flush=True)
            raise


def _holds_the_memory(answer: str) -> bool:
    """Whether a search answer returns the saved note, not only the word that was searched."""
    try:
        # Progress lines can stand on either side of the JSON answer.
        items = json.JSONDecoder().raw_decode(answer, answer.index('{'))[0]['items']
    except (ValueError, KeyError):
        return False
    return any(TOKEN in str(item.get('excerpt')) for item in items)


def remember_and_find(daecore: str, environment: dict[str, str], *, attempts: int = 18, wait: float = 10) -> None:
    """A saved memory comes back through search, once the service has taken it in."""
    run([daecore, 'remember', f'The {TOKEN} note came from the public installer check.'], environment)
    for _ in range(attempts):
        # The service may still be loading its models, which fails a search without breaking anything.
        if _holds_the_memory(run([daecore, 'search', TOKEN, '--type', 'memory', '--json'], environment,
                                 read=True, required=False)):
            return
        time.sleep(wait)
    raise SystemExit('Search never returned the saved memory.')


def check(released: str) -> str:
    require_new_hosted_account()
    version = expected_version(released)
    environment = account_environment()
    run_public_installer(environment)
    # A new terminal also finds the folder the installer puts on PATH.
    commands = Path.home() / '.local' / 'bin'
    environment = with_desktop_keyring({**environment, 'PATH': f'{environment["PATH"]}{os.pathsep}{commands}'})
    daecore = str(commands / ('daecore.exe' if os.name == 'nt' else 'daecore'))

    def answers_as(owner):
        if (answer := run([daecore, '--version'], environment, read=True).strip()) != f'daecore {version}':
            raise SystemExit(f'The {owner} answers {answer!r}, not daecore {version}.')

    answers_as('installed command')
    finish_first_setup(daecore, environment)
    answers_as('runtime that setup selected')
    remember_and_find(daecore, environment)
    if 'already up to date' not in run([daecore, 'update'], environment, timeout=900, read=True).casefold():
        raise SystemExit('A fresh installation of the newest release found something to update.')
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--version', default='',
                        help='The release PyPI must serve as its newest; without one, the newest it serves.')
    args = parser.parse_args(argv)
    # Windows gives a piped log an encoding that lacks some characters Daecore prints.
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print(f'The public installer and first setup work with Daecore {check(args.version)}.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
