"""Install one agent app's newest release on a disposable runner, for the check of installed clients.

    python scripts/install_agent_app.py APP DIRECTORY READERS

Writes to READERS the JSON that ``tests/relay/contract/host_readers.py`` reads. Each app comes from its
maker, always the newest one, because the check asks whether that one still reads Daecore's settings.
Nothing is pinned, so this refuses to run anywhere but on a GitHub-hosted runner.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

#: An npm package, the package inside it that holds the Linux program, and the program's name.
NPM = {
    'codex': ('@openai/codex', '@openai/codex-linux-x64', 'codex'),
    'claude': ('@anthropic-ai/claude-code', '@anthropic-ai/claude-code-linux-x64', 'claude'),
    'copilot': ('@github/copilot', '@github/copilot-linux-x64', 'copilot'),
    'opencode': ('opencode-ai', 'opencode-linux-x64', 'opencode'),
}
#: An installer, and where it puts the app below its home folder.
INSTALLERS = {
    'cursor': ('https://cursor.com/install', '.local/share/cursor-agent/versions/*/index.js'),
    'devin': ('https://cli.devin.ai/install.sh', '.local/bin/devin'),
    'antigravity': ('https://antigravity.google/cli/install.sh', '.local/bin/agy'),
}
HERMES = 'https://github.com/NousResearch/hermes-agent'
APPS = (*NPM, *INSTALLERS, 'hermes')


def _run(command: list[str], home: Path, *, check: bool = True) -> None:
    """Run an installer with an empty home folder and none of the runner's own settings."""
    home.mkdir(parents=True, exist_ok=True)
    env = {'PATH': os.environ['PATH'], 'HOME': str(home), 'LANG': 'C.UTF-8', 'CI': '1', 'NO_COLOR': '1'}
    subprocess.run(command, env=env, cwd=home, check=check, timeout=600, stdin=subprocess.DEVNULL)


def _only(found: list[Path], what: str) -> Path:
    if len(found) != 1:
        raise SystemExit(f'expected one {what}, found {len(found)}: {", ".join(map(str, found)) or "none"}')
    return found[0].resolve()


def program(package: Path, name: str) -> Path:
    """The Linux program in an npm package, whichever folder this release keeps it in."""
    found = []
    for path in package.rglob(name):
        if path.is_file():
            with path.open('rb') as handle:
                if handle.read(4) == b'\x7fELF':
                    found.append(path)
    return _only(found, f'program called {name} in {package.name}')


def _from_npm(app: str, directory: Path) -> list[Path]:
    package, platform, name = NPM[app]
    # The program is complete in its package. An install script would only link to it.
    _run(['npm', 'install', '--prefix', str(directory), '--ignore-scripts', '--no-audit', '--no-fund', f'{package}@latest'],
         directory / 'home')
    return [program(directory / 'node_modules' / platform, name)]


def _from_installer(app: str, directory: Path) -> list[Path]:
    url, place = INSTALLERS[app]
    home, script = directory / 'home', directory / 'install.sh'
    request = urllib.request.Request(url, headers={'User-Agent': 'curl/8'})
    with urllib.request.urlopen(request, timeout=60) as response:
        script.write_bytes(response.read())
    # An installer can end by asking for a sign-in and fail there. The program it left decides.
    _run(['bash', str(script)], home, check=False)
    found = _only(sorted(home.glob(place)), f'{app} at {place}')
    return [found.with_name('node'), found] if app == 'cursor' else [found]


def _hermes(directory: Path) -> list[Path]:
    # The latest release redirects to its tag. Its package on PyPI is older.
    with urllib.request.urlopen(f'{HERMES}/releases/latest', timeout=60) as response:
        tag = response.url.rsplit('/', 1)[-1]
    venv, home = directory / 'venv', directory / 'home'
    _run(['uv', 'venv', '--python', '3.13', str(venv)], home)
    _run(['uv', 'pip', 'install', '--python', str(venv / 'bin/python'), f'hermes-agent[mcp] @ git+{HERMES}@{tag}'], home)
    return [venv / 'bin/hermes']


def install(app: str, directory: Path) -> list[Path]:
    directory.mkdir(parents=True)
    source = _from_npm if app in NPM else _from_installer if app in INSTALLERS else lambda _app, where: _hermes(where)
    found = source(app, directory)
    if missing := [path for path in found if not path.is_file()]:
        raise SystemExit(f'{app} was installed without {", ".join(map(str, missing))}')
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('app', choices=APPS)
    parser.add_argument('directory', type=Path)
    parser.add_argument('readers', type=Path)
    args = parser.parse_args(argv)
    if os.environ.get('RUNNER_ENVIRONMENT') != 'github-hosted' or sys.platform != 'linux':
        parser.error('this installs unpinned apps, so it runs only on a GitHub-hosted Linux runner')
    found = install(args.app, args.directory.resolve())
    args.readers.write_text(json.dumps({args.app: [str(path) for path in found]}), encoding='utf-8')
    print(f'{args.app}: {" ".join(map(str, found))}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
