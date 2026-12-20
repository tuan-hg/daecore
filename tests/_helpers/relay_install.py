"""Minimal second app for testing an update that changes the bundled relay files."""
from __future__ import annotations

import base64
import hashlib
import os
import sys
from pathlib import Path

from daecore import __version__, relay_payload
from tests._helpers.runtime_targets import site_packages


def relay_interpreters(root: Path, active: Path | None = None) -> tuple[Path, Path]:
    """Stand-in executable files with the same base mapping the installed verifier reads."""
    active = active or root / 'runtime' / 'bin' / 'python'
    active.parent.mkdir(parents=True, exist_ok=True)
    active.touch()
    base = root / 'base'
    base.mkdir()
    (active.parent.parent / 'pyvenv.cfg').write_text(f'home = {base}\n', encoding='utf-8')
    image = base / ('python.exe' if os.name == 'nt' else 'python')
    image.touch()
    if os.name == 'nt':
        image = base / 'pythonw.exe'
        image.touch()
    return active, image


def bundled_runtime(target: Path, *, program: bytes, helper: bytes, notices: bytes,
                    checker: bytes | None = None) -> Path:
    site = site_packages(target)
    files = {
        relay_payload.PROGRAM_PATH: program, 'daecore/_relay/THIRD-PARTY.txt': notices,
        'daecore/relay.py': helper, 'daecore/__init__.py': b'',
    }
    if checker is not None:
        files[relay_payload.CHECKER_PATH] = checker
    lines = []
    for name, data in files.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        key = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        lines.append(f'{name},sha256={key},{len(data)}\n')
    (site / relay_payload.PROGRAM_PATH).chmod(0o700)
    version = '1.0.0'
    if checker is not None:
        (site / relay_payload.CHECKER_PATH).chmod(0o700)
        version = __version__
    info = site / f'daecore-{version}.dist-info'
    info.mkdir(exist_ok=True)
    (info / 'WHEEL').write_text('Root-Is-Purelib: false\n', encoding='utf-8')
    (info / 'METADATA').write_text(f'Version: {version}\n', encoding='utf-8')
    (info / 'RECORD').write_text(''.join(lines), encoding='utf-8')
    base = Path(sys._base_executable).resolve().parent
    (target / 'pyvenv.cfg').write_text(f'home = {base}\nversion = {sys.version.split()[0]}\n', encoding='utf-8')
    return target


def select_bundled_runtime() -> Path:
    """Publish the files a read-only guide must verify without touching any host."""
    from daecore.daemon import runtime
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.paths import home
    from tests._helpers.runtime_targets import make_runtime_target

    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        target = make_runtime_target(home())
        bundled_runtime(target, program=b'program', helper=b'launcher', notices=b'notices')
        runtime.publish_relay(target)
        runtime.flip_to(target)
    return target
