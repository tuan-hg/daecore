"""Minimal second app for testing an update that changes the bundled relay files."""
from __future__ import annotations

import base64
import hashlib
import sys
from pathlib import Path

from daecore import relay_payload
from tests._helpers.runtime_targets import site_packages


def bundled_runtime(target: Path, *, program: bytes, helper: bytes, notices: bytes) -> Path:
    site = site_packages(target)
    files = {
        relay_payload.PROGRAM_PATH: program, 'daecore/_relay/THIRD-PARTY.txt': notices,
        'daecore/relay.py': helper, 'daecore/__init__.py': b'',
    }
    lines = []
    for name, data in files.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        key = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        lines.append(f'{name},sha256={key},{len(data)}\n')
    (site / relay_payload.PROGRAM_PATH).chmod(0o700)
    info = site / 'daecore-1.0.0.dist-info'
    info.mkdir(exist_ok=True)
    (info / 'WHEEL').write_text('Root-Is-Purelib: false\n', encoding='utf-8')
    (info / 'METADATA').write_text('Version: 1.0.0\n', encoding='utf-8')
    (info / 'RECORD').write_text(''.join(lines), encoding='utf-8')
    base = Path(sys._base_executable).resolve().parent
    (target / 'pyvenv.cfg').write_text(f'home = {base}\nversion = {sys.version.split()[0]}\n', encoding='utf-8')
    return target
