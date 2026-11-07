#!/usr/bin/env python3
"""Build the two releases the published-update profile moves between.

One committed revision is cloned twice, each clone takes a stable version, its
``core.lock`` takes the hashes of the core wheels supplied, and the release builder
runs in each, so the pair differs only in its version. Nothing is published. Each
clone keeps its own ``dist/release-custody.json``.

Usage:
    python scripts/build_update_pair.py --output C:/tmp/pair --core-wheels <folder>
    python scripts/verify_installation.py --profile published-update \\
        --baseline-manifest C:/tmp/pair/floor/dist/release-custody.json \\
        --manifest C:/tmp/pair/candidate/dist/release-custody.json \\
        --dependency-wheel <the compiled core wheel>
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_VERSION = re.compile(r'^__version__ = ".*"$', re.MULTILINE)


def _git(*args: str, cwd: Path = ROOT) -> str:
    done = subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def build(revision: str, target: Path, version: str, core_wheels: Path) -> Path:
    """Build ``revision`` at ``version`` in ``target``; returns its custody manifest."""
    _git('clone', '--quiet', '--no-hardlinks', str(ROOT), str(target))
    _git('checkout', '--quiet', '--detach', revision, cwd=target)
    version_file = target / 'src' / 'daecore' / '_version.py'
    text = version_file.read_bytes().decode('utf-8')
    updated, replaced = _VERSION.subn(f'__version__ = "{version}"', text)
    if replaced != 1:
        raise RuntimeError(f'expected one version assignment in {version_file}')
    version_file.write_bytes(updated.encode('utf-8'))
    env = {**os.environ, 'PYTHONPATH': str(target / 'src')}
    subprocess.run(
        [sys.executable, 'scripts/lock_runtime.py', '--core-wheels', str(core_wheels)],
        cwd=target, check=True, env=env,
    )
    subprocess.run([sys.executable, 'scripts/build_release.py'], cwd=target, check=True, env=env)
    return target / 'dist' / 'release-custody.json'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True, help='A new folder for both clones.')
    parser.add_argument('--floor', default='0.3.0', help='Version of the release installed first.')
    parser.add_argument('--candidate', default='0.3.1', help='Version plain update must reach.')
    parser.add_argument('--core-wheels', type=Path, required=True, help='Folder holding the compiled core wheels.')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f'{args.output} already exists; choose a new folder')
    revision = _git('rev-parse', 'HEAD')
    floor = build(revision, args.output / 'floor', args.floor, args.core_wheels)
    candidate = build(revision, args.output / 'candidate', args.candidate, args.core_wheels)
    print(f'revision {revision}\nfloor {floor}\ncandidate {candidate}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
