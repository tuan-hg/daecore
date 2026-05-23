#!/usr/bin/env python3
"""Build a release wheel + sdist for daecore, including the Console SPA.

The wheel ships `src/daecore/ui/static/dist/**` (the Vite output) via Hatch's
`artifacts` directive in `pyproject.toml`. That directive bypasses VCS
exclusion BUT silently skips files that don't exist. So a wheel built
without first running `pnpm build` produces a UI-less distribution that
will hit the 503 SPA_BUNDLE_MISSING fallback at runtime.

This script enforces the right ordering:
    1. pnpm install (frozen) in ui/console/
    2. pnpm build → outputs to src/daecore/ui/static/dist/
    3. assert dist/index.html exists (fail loud if Vite produced nothing)
    4. python -m build → wheel + sdist with bundle included
    5. verify required wheel payloads + artifact-residue scan

Usage:  python scripts/build_release.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UI_SOURCE = ROOT / 'ui' / 'console'
DIST_DIR = ROOT / 'src' / 'daecore' / 'ui' / 'static' / 'dist'
DIST_INDEX = DIST_DIR / 'index.html'
PYTHON_DIST = ROOT / 'dist'

REQUIRED_WHEEL_FILES = (
    'daecore/setup/canonical_source_paths.json',
    'daecore/scripts/mcp_launcher.py',
)
REQUIRED_WHEEL_PREFIXES = (
    'daecore/setup/templates/',
    'daecore/ui/static/dist/',
)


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


def _wheel_file_names(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as zf:
        return {info.filename for info in zf.infolist() if not info.is_dir()}


def _require_wheel_payload(wheel: Path) -> int:
    names = _wheel_file_names(wheel)
    missing_files = [name for name in REQUIRED_WHEEL_FILES if name not in names]
    missing_prefixes = [
        prefix for prefix in REQUIRED_WHEEL_PREFIXES
        if not any(name.startswith(prefix) for name in names)
    ]
    if missing_files or missing_prefixes:
        missing = [*missing_files, *missing_prefixes]
        sys.exit(
            f'ERROR: wheel {wheel.name} is missing required release payload: '
            f'{", ".join(missing)}. Check [tool.hatch.build.targets.wheel].artifacts.'
        )
    return sum(
        1 for name in names
        if name.startswith('daecore/ui/static/dist/')
    )


def _run_artifact_residue_scan(wheel: Path) -> None:
    _run(
        [
            sys.executable,
            str(ROOT / 'scripts' / 'check_artifact_residue.py'),
            '--wheel',
            str(wheel),
        ],
        cwd=ROOT,
    )


def main() -> int:
    pnpm = _require_pnpm()

    if not UI_SOURCE.is_dir():
        sys.exit(f'ERROR: ui/console tree missing at {UI_SOURCE}')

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
    spa_count = _require_wheel_payload(wheel)
    print(f'  Wheel includes {spa_count} SPA assets and required setup payloads.')

    _section('Artifact residue scan')
    _run_artifact_residue_scan(wheel)

    _section('Done')
    print('  Upload via:  twine upload dist/*')
    return 0


if __name__ == '__main__':
    sys.exit(main())
