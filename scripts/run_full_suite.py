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

Continuous integration spreads the suite over several machines: ``--phases``
picks the phases one machine runs, and ``--shard K/N`` gives it shard K of N of
the main phase, split by test file.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASES = ('main', 'eval', 'perf')


def phases(workers: int, eval_workers: int) -> list[tuple[str, list[str]]]:
    """Each phase's name and its pytest arguments."""
    parallel = ['--dist', 'worksteal', '-m', 'not perf']
    return [
        ('main', ['-n', str(workers), *parallel, '--ignore=tests/eval', 'tests']),
        ('eval', ['-n', str(eval_workers), *parallel, 'tests/eval']),
        ('perf', ['-p', 'no:xdist', '-m', 'perf', 'tests']),
    ]


def main_phase_files(shard: int, shards: int) -> list[str]:
    """The main phase's test files in shard ``shard`` of ``shards``.

    Each path hashes to one shard, the same on every machine, so the shards
    together run the whole phase once. Like pytest here, it skips hidden
    directories.
    """
    tests = ROOT / 'tests'
    files = sorted(
        path.relative_to(ROOT).as_posix() for path in tests.rglob('test_*.py')
        if path.relative_to(tests).parts[0] != 'eval'
        and not any(part.startswith('.') for part in path.relative_to(tests).parts)
    )
    return [name for name in files if zlib.crc32(name.encode('utf-8')) % shards == shard - 1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--basetemp', type=Path, required=True,
                        help='a short directory no other run uses; each phase gets a subdirectory')
    parser.add_argument('--workers', type=int, default=8, help='processes for the main phase (default 8)')
    parser.add_argument('--eval-workers', type=int, default=2,
                        help='processes for the evaluation phase (default 2)')
    parser.add_argument('--phases', default=','.join(PHASES),
                        help='comma-separated phases to run, in this order (default all three)')
    parser.add_argument('--shard', help='K/N: run only shard K of N of the main phase, split by test file')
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
    results = []
    for name, arguments in phases(args.workers, args.eval_workers):
        if name not in selected:
            continue
        if name == 'main' and shard is not None:
            # Too many paths for a Windows command line: pytest reads them from a file.
            assert arguments[-1] == 'tests'
            listing = args.basetemp / 'main-files.txt'
            listing.write_text('\n'.join(main_phase_files(*shard)) + '\n', encoding='utf-8')
            arguments = [*arguments[:-1], f'@{listing}']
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
