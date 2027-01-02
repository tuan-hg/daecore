"""Check a commit before pushing it to ``main``, as the hosted ``tests`` run will.

Runs the preflight job's checks and then the whole suite, through the entry points
the hosted jobs use:

1. ``ruff``, ``actionlint``, the secret scan, the runtime lock check and the
   policy and release-structure tests (the preflight job);
2. the whole suite (``scripts/run_full_suite.py``), about half an hour.

It refuses a working tree that differs from the commit, since a changed or
untracked file could pass here and be absent from the push. The suite starts
only when every preflight check passed. A test that fails and then passes alone is
flaky: a hosted run stays green and warns about it, so this check stops and
names it instead.

What only a hosted runner shows stays there: Linux and macOS, a slower machine,
and the install checks of the built wheel.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAKY_EXIT = 3
PREFLIGHT_LISTING = 'preflight-tests.txt'
# Commits origin's branches and tags hold, and the ones this push adds.
_SECRET_SCAN_COMMITS = '--full-history --remotes=origin --tags --diff-merges=first-parent --diff-filter=ACMRT HEAD'
# Without shellcheck, actionlint skips the shell steps that the hosted runner's actionlint checks.
_ALSO_NEEDS = {'The workflow files pass actionlint': ('shellcheck',)}


def preflight_steps(basetemp: Path) -> list[tuple[str, list[str], dict[str, str]]]:
    """Each check of the preflight job that a developer machine can run: its name there, the command, added settings."""
    python = sys.executable
    return [
        ('The source passes Ruff', [python, '-m', 'ruff', 'check', 'src', 'tests', 'tools', 'scripts', 'core', 'sdk'], {}),
        ('The workflow files pass actionlint', ['actionlint'], {}),
        ('No secrets in any commit',
         ['gitleaks', 'git', '--redact', '--no-banner', f'--log-opts={_SECRET_SCAN_COMMITS}', '.'], {}),
        ('Runtime locks follow the declared dependencies', [python, 'scripts/lock_runtime.py', '--check'], {}),
        ('The policy and release-structure tests pass',
         [python, 'scripts/ci_pytest.py', str(basetemp / 'reports' / 'preflight'), '--confcutdir=tests/packaging',
          '--basetemp', str(basetemp / 'preflight'), f'@{basetemp / PREFLIGHT_LISTING}'],
         {'PYTHONPATH': str(ROOT / 'src'), 'DAECORE_HOME': str(basetemp / 'dependency-policy-home')}),
    ]


def flaky_tests(reports: Path) -> list[str]:
    found = []
    for path in sorted(reports.glob('*.flaky.json')):
        found += [f'{item["nodeid"]} ({path.name.removesuffix(".flaky.json")})'
                  for item in json.loads(path.read_text(encoding='utf-8'))]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--basetemp', type=Path, required=True, help='a short directory no other run uses')
    parser.add_argument('--workers', type=int, default=8, help='processes for the suite (default 8)')
    args = parser.parse_args(argv)
    changed = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout
    if changed.strip():
        print('The working tree differs from the commit. Commit these, or run this from a clean clone:\n'
              + changed.rstrip())
        return 1
    basetemp = args.basetemp.resolve()
    reports = basetemp / 'reports'
    shutil.rmtree(reports, ignore_errors=True)
    basetemp.mkdir(parents=True, exist_ok=True)
    # The preflight job's own list of policy and release-structure tests.
    listing = subprocess.run([sys.executable, '-S', 'scripts/ci_policy.py', 'preflight-tests'], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    (basetemp / PREFLIGHT_LISTING).write_text(listing, encoding='utf-8')
    failed = []
    for name, command, settings in preflight_steps(basetemp):
        print(f'\n== {name}', flush=True)
        missing = [tool for tool in (command[0], *_ALSO_NEEDS.get(name, ())) if shutil.which(tool) is None]
        if missing:
            print('\n'.join(f'{tool} is not installed; docs/development/tests.md lists what this check needs.'
                            for tool in missing))
            failed.append(name)
        elif subprocess.run(command, cwd=ROOT, env={**os.environ, **settings}, check=False).returncode:
            failed.append(name)
    if failed:
        print('\nFailed: ' + '; '.join(failed) + '. The suite was not started.')
        return 1
    print('\n== The whole suite', flush=True)
    code = subprocess.run(
        [sys.executable, 'scripts/run_full_suite.py', '--basetemp', str(basetemp / 'suite'),
         '--report-dir', str(reports), '--workers', str(args.workers)],
        cwd=ROOT, check=False,
    ).returncode
    flaky = flaky_tests(reports)
    if flaky:
        print('\nFlaky: failed in the suite and passed alone. Fix each before the push, or open an issue for it:')
        print('\n'.join(f'  {item}' for item in flaky))
    if code:
        print('\nThe suite failed. Its reports are in ' + str(reports))
        return 1
    if flaky:
        return FLAKY_EXIT
    print('\nEvery check passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
