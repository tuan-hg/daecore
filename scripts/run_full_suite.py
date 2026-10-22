"""Run the whole test suite in parallel phases sized for a developer machine.

Each pytest-xdist worker imports every module it collects. The evaluation tests
import PyTorch and transformers, which add about 700 MB to each worker that
collects them, so the suite runs in three phases:

1. everything outside ``tests/eval``, on ``--workers`` processes;
2. ``tests/eval``, on ``--eval-workers`` processes;
3. the timing-sensitive ``perf`` tests, in one process.

The defaults suit a machine with 16 GB of memory: a main-phase worker starts at
about 330 MB and an evaluation worker at about 1 GB. Every phase runs even after
one fails, each in its own directory under ``--basetemp``, and the exit status
is nonzero when any phase failed.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def phases(workers: int, eval_workers: int) -> list[tuple[str, list[str]]]:
    """Each phase's name and its pytest arguments."""
    parallel = ['--dist', 'worksteal', '-m', 'not perf']
    return [
        ('main', ['-n', str(workers), *parallel, '--ignore=tests/eval', 'tests']),
        ('eval', ['-n', str(eval_workers), *parallel, 'tests/eval']),
        ('perf', ['-p', 'no:xdist', '-m', 'perf', 'tests']),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--basetemp', type=Path, required=True,
                        help='a short directory no other run uses; each phase gets a subdirectory')
    parser.add_argument('--workers', type=int, default=8, help='processes for the main phase (default 8)')
    parser.add_argument('--eval-workers', type=int, default=2,
                        help='processes for the evaluation phase (default 2)')
    args = parser.parse_args(argv)
    args.basetemp = args.basetemp.resolve()
    # pytest creates its base directory but not missing parents.
    args.basetemp.mkdir(parents=True, exist_ok=True)
    source = str(ROOT / 'src')
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, (source, os.environ.get('PYTHONPATH'))))}
    results = []
    for name, arguments in phases(args.workers, args.eval_workers):
        started = time.monotonic()
        code = subprocess.run(
            [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-rfE',
             '--basetemp', str(args.basetemp / name), *arguments],
            cwd=ROOT, env=env, check=False,
        ).returncode
        results.append((name, code, time.monotonic() - started))
    print()
    for name, code, seconds in results:
        print(f'{name:>5}: {"passed" if code == 0 else f"failed (exit {code})"} in {seconds / 60:.1f} min')
    return 1 if any(code for _, code, _ in results) else 0


if __name__ == '__main__':
    raise SystemExit(main())
