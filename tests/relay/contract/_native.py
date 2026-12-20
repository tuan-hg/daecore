"""Direct invocation for source and installed connection tests."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

from tests.relay._support import RELAY_FILE, ROOT


@cache
def checker_program() -> Path:
    from daecore import relay_payload

    crate = ROOT / 'filesystem'
    target = Path(os.environ.get('CARGO_TARGET_DIR') or crate / 'target').resolve()
    subprocess.run(['cargo', 'build', '--locked', '--release', '--target-dir', target], cwd=crate, check=True)
    return target / 'release' / relay_payload.CHECKER


@cache
def source_command() -> list[str]:
    """Use Cargo's dependency checks before launching a checkout build."""
    target = Path(os.environ.get('CARGO_TARGET_DIR') or ROOT / 'relay' / 'target').resolve()
    subprocess.run(
        ['cargo', 'build', '--release', '--locked', '--target-dir', target],
        cwd=ROOT / 'relay', env={**os.environ, 'PYTHON_SYS_EXECUTABLE': sys.executable}, check=True,
    )
    binary = target / 'release' / ('daecore-relay.exe' if os.name == 'nt' else 'daecore-relay')
    return native_command(binary, RELAY_FILE)


def native_command(binary: Path, launcher: Path) -> list[str]:
    python = Path(sys._base_executable)
    if os.name == 'nt':
        python = python.with_name('pythonw.exe')
    python = python.resolve(strict=True)
    with python.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return [str(binary), '--python', str(python), '--python-sha256', digest, '--launcher', str(launcher)]
