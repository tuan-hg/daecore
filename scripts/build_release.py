#!/usr/bin/env python3
"""Build and verify the Daecore release wheel and source distribution.

This script enforces the release boundary:
    1. clean the Python distribution directory;
    2. build the wheel and source distribution;
    3. verify required wheel payloads and scan for artifact residue.

Usage:  python scripts/build_release.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIST = ROOT / 'dist'

REQUIRED_WHEEL_FILES = (
    'daecore/setup/canonical_source_paths.json',
    'daecore/scripts/mcp_launcher.py',
)
REQUIRED_WHEEL_PREFIXES = (
    'daecore/setup/templates/',
)


def _section(title: str) -> None:
    print(f'\n=== {title} ===', flush=True)


def _run(cmd: list[str], *, cwd: Path) -> None:
    print(f'  $ {" ".join(cmd)}  (cwd={cwd.relative_to(ROOT)})', flush=True)
    subprocess.check_call(cmd, cwd=cwd)


def _wheel_file_names(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as zf:
        return {info.filename for info in zf.infolist() if not info.is_dir()}


def _require_wheel_payload(wheel: Path) -> None:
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
    _section('Clean dist/')
    if PYTHON_DIST.is_dir():
        shutil.rmtree(PYTHON_DIST)

    _section('Build wheel and sdist')
    _run([sys.executable, '-m', 'build'], cwd=ROOT)

    _section('Verification')
    wheels = sorted(PYTHON_DIST.glob('*.whl'))
    if not wheels:
        sys.exit(f'ERROR: no wheel produced in {PYTHON_DIST}')
    wheel = wheels[-1]
    print(f'  Wheel: {wheel.name}')
    _require_wheel_payload(wheel)
    print('  Wheel includes the required setup and launcher payloads.')

    _section('Artifact residue scan')
    _run_artifact_residue_scan(wheel)

    _section('Done')
    print('  Upload via:  twine upload dist/*')
    return 0


if __name__ == '__main__':
    sys.exit(main())
