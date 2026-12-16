"""Run the whole test suite in parallel phases sized for a developer machine.

Each pytest-xdist worker imports every module it collects, so the suite runs in
two phases:

1. everything except the ``perf`` tests, on ``--workers`` processes;
2. the timing-sensitive ``perf`` tests, in one process.

The defaults suit a machine with 16 GB of memory: a worker starts at about
330 MB. Every phase runs even after one fails, each in its own directory under
``--basetemp``, and the exit status is nonzero when any phase failed.
``NO_COLOR``, ``FORCE_COLOR`` and ``PY_COLORS`` are removed for the tests, as on
a hosted runner, so a test neither passes only because a shell disables color
nor receives forced ANSI codes from a shell's ``FORCE_COLOR=0``.

With ``--report-dir`` each phase keeps its output and JUnit report there, and a
test that fails is run once more alone (``scripts/ci_pytest.py``). One that then
passes is listed as flaky and does not fail the phase.

Continuous integration spreads the suite over several machines: ``--phases``
picks the phases one machine runs, and ``--shard K/N`` gives it shard K of N of
the main phase, split by test file so that the shards take about equally long.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASES = ('main', 'perf')
# Seconds the slow test files took on CI's Windows runner, the slowest system.
# An old or missing entry only leaves the shards less even.
TIMINGS = ROOT / 'scripts/suite_timings.json'
# What a file without an entry took on average.
UNLISTED_SECONDS = 4


def phases(workers: int) -> list[tuple[str, list[str]]]:
    """Each phase's name and its pytest arguments."""
    return [
        ('main', ['-n', str(workers), '--dist', 'worksteal', '-m', 'not perf', 'tests']),
        ('perf', ['-p', 'no:xdist', '-m', 'perf', 'tests']),
    ]


def main_phase_files(shard: int, shards: int) -> list[str]:
    """The main phase's test files in shard ``shard`` of ``shards``.

    The slowest files are placed first, each in the shard with the least work
    so far. Every machine works out the same split, so the shards together run
    the whole phase once. Like pytest here, it skips hidden directories.
    """
    tests = ROOT / 'tests'
    files = [
        path.relative_to(ROOT).as_posix() for path in tests.rglob('test_*.py')
        if not any(part.startswith('.') for part in path.relative_to(tests).parts)
    ]
    timings = json.loads(TIMINGS.read_text(encoding='utf-8'))
    seconds = {name: timings.get(name, UNLISTED_SECONDS) for name in files}
    loads = [0] * shards
    chosen = []
    for name in sorted(files, key=lambda name: (-seconds[name], name)):
        target = loads.index(min(loads))
        loads[target] += seconds[name]
        if target == shard - 1:
            chosen.append(name)
    return sorted(chosen)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--basetemp', type=Path, required=True,
                        help='a short directory no other run uses; each phase gets a subdirectory')
    parser.add_argument('--workers', type=int, default=8, help='processes for the main phase (default 8)')
    parser.add_argument('--phases', default=','.join(PHASES),
                        help='comma-separated phases to run, in this order (default both)')
    parser.add_argument('--shard', help='K/N: run only shard K of N of the main phase, split by test file')
    parser.add_argument('--report-dir', type=Path, help='run each phase with the hosted time limit and reports')
    args = parser.parse_args(argv)
    selected = args.phases.split(',')
    if not set(selected) <= set(PHASES):
        parser.error(f'--phases takes {", ".join(PHASES)}')
    shard = None
    if args.shard is not None:
        index, _, count = args.shard.partition('/')
        if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
            parser.error('--shard takes K/N with 1 <= K <= N')
        shard = int(index), int(count)
    args.basetemp = args.basetemp.resolve()
    # pytest creates its base directory but not missing parents.
    args.basetemp.mkdir(parents=True, exist_ok=True)
    source = str(ROOT / 'src')
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, (source, os.environ.get('PYTHONPATH'))))}
    for variable in ('NO_COLOR', 'FORCE_COLOR', 'PY_COLORS'):
        env.pop(variable, None)
    results = []
    for name, arguments in phases(args.workers):
        if name not in selected:
            continue
        if name == 'main' and shard is not None:
            # Too many paths for a Windows command line: pytest reads them from a file.
            assert arguments[-1] == 'tests'
            listing = args.basetemp / 'main-files.txt'
            listing.write_text('\n'.join(main_phase_files(*shard)) + '\n', encoding='utf-8')
            arguments = [*arguments[:-1], f'@{listing}']
        started = time.monotonic()
        flaky = None
        if args.report_dir is None:
            command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider']
        else:
            # The hosted entry point keeps pytest's record of failed tests, to run each once more alone.
            report = args.report_dir.resolve() / name
            flaky = report.with_suffix('.flaky.json')
            command = [sys.executable, str(ROOT / 'scripts/ci_pytest.py'), str(report)]
            if name == 'main':
                arguments = ['--max-worker-restart=0', *arguments]
        code = subprocess.run(
            [*command, '-rfE', '--basetemp', str(args.basetemp / name), *arguments],
            cwd=ROOT, env=env, check=False,
        ).returncode
        found = len(json.loads(flaky.read_text(encoding='utf-8'))) if flaky is not None and flaky.is_file() else 0
        results.append((name, code, time.monotonic() - started, found))
    print()
    for name, code, seconds, found in results:
        verdict = 'passed' if code == 0 else f'failed (exit {code})'
        print(f'{name:>5}: {verdict}{f", {found} flaky" if found else ""} in {seconds / 60:.1f} min')
    return 1 if any(code for _, code, _, _ in results) else 0


if __name__ == '__main__':
    raise SystemExit(main())
