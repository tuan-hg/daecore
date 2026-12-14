"""Model the trusted host entry for a staged native pilot, outside any live installation."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path


def native_command(binary: Path, launcher: Path) -> list[str]:
    python = Path(sys._base_executable)
    if os.name == 'nt':
        python = python.with_name('pythonw.exe')
    python = python.resolve(strict=True)
    with python.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return [str(binary), '--python', str(python), '--python-sha256', digest, '--launcher', str(launcher)]
