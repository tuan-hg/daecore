"""Build the standalone checker from a checkout for tests."""
from __future__ import annotations

import os
import subprocess
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@cache
def checker_program() -> Path:
    from daecore import relay_payload

    crate = ROOT / 'filesystem'
    target = Path(os.environ.get('CARGO_TARGET_DIR') or crate / 'target').resolve()
    subprocess.run(['cargo', 'build', '--locked', '--release', '--target-dir', target], cwd=crate, check=True)
    return target / 'release' / relay_payload.CHECKER
