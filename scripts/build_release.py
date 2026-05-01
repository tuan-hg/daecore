#!/usr/bin/env python3
"""Build a release wheel + sdist for daecore, including the Cortex SPA.

The wheel ships `src/daecore/ui/static/dist/**` (the Vite output) via Hatch's
`artifacts` directive in `pyproject.toml`. That directive bypasses VCS
exclusion BUT silently skips files that don't exist. So a wheel built
without first running `pnpm build` produces a UI-less distribution that
will hit the 503 SPA_BUNDLE_MISSING fallback at runtime.

This script enforces the right ordering:
    1. pnpm install (frozen) in src/daecore/ui-source/
    2. pnpm build → outputs to src/daecore/ui/static/dist/
    3. assert dist/index.html exists (fail loud if Vite produced nothing)
    4. python -m build → wheel + sdist with bundle included

Usage:  python scripts/build_release.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UI_SOURCE = ROOT / 'src' / 'daecore' / 'ui-source'
DIST_DIR = ROOT / 'src' / 'daecore' / 'ui' / 'static' / 'dist'
DIST_INDEX = DIST_DIR / 'index.html'
PYTHON_DIST = ROOT / 'dist'


def _section(title: str) -> None:
    print(f'\n=== {title} ===', flush=True)


def _run(cmd: list[str], *, cwd: Path) -> None:
    print(f'  $ {" ".join(cmd)}  (cwd={cwd.relative_to(ROOT)})', flush=True)
    subprocess.check_call(cmd, cwd=cwd)


def _require_pnpm() -> str:
    pnpm = shutil.which('pnpm')
    if pnpm is None:
        sys.exit(
            'ERROR: pnpm not found on PATH. Install Node.js + pnpm first:\n'
            '  https://pnpm.io/installation'
        )
    return pnpm


def main() -> int:
    pnpm = _require_pnpm()

    if not UI_SOURCE.is_dir():
        sys.exit(f'ERROR: ui-source/ tree missing at {UI_SOURCE}')

    _section('Frontend: pnpm install (frozen)')
    _run([pnpm, 'install', '--frozen-lockfile'], cwd=UI_SOURCE)

    _section('Frontend: pnpm build (Vite)')
    _run([pnpm, 'build'], cwd=UI_SOURCE)

    if not DIST_INDEX.is_file():
        sys.exit(
            f'ERROR: Vite build did not produce {DIST_INDEX}.\n'
            f'  Inspect {DIST_DIR} contents and the pnpm build log.'
        )

    file_count = sum(1 for _ in DIST_DIR.rglob('*') if _.is_file())
    print(f'  Bundle ready: {file_count} files at {DIST_DIR.relative_to(ROOT)}')

    _section('Backend: clean dist/')
    if PYTHON_DIST.is_dir():
        shutil.rmtree(PYTHON_DIST)

    _section('Backend: python -m build')
    _run([sys.executable, '-m', 'build'], cwd=ROOT)

    _section('Verification')
    wheels = sorted(PYTHON_DIST.glob('*.whl'))
    if not wheels:
        sys.exit(f'ERROR: no wheel produced in {PYTHON_DIST}')
    wheel = wheels[-1]
    print(f'  Wheel: {wheel.name}')
    inspect = subprocess.run(
        [sys.executable, '-m', 'zipfile', '-l', str(wheel)],
        check=True,
        capture_output=True,
        text=True,
    )
    spa_files = [
        line for line in inspect.stdout.splitlines()
        if 'daecore/ui/static/dist/' in line
    ]
    if not spa_files:
        sys.exit(
            f'ERROR: wheel {wheel.name} contains no SPA assets. Check '
            f'[tool.hatch.build.*].artifacts in pyproject.toml.'
        )
    print(f'  Wheel includes {len(spa_files)} SPA assets — release-ready.')

    _section('Done')
    print('  Upload via:  twine upload dist/*')
    return 0


if __name__ == '__main__':
    sys.exit(main())
