"""Minimal second app for testing an update that changes the bundled relay files."""
from __future__ import annotations

import base64
import hashlib
import shutil
import sys
from pathlib import Path

from daecore import __version__, relay_payload
from tests._helpers.runtime_targets import site_packages


class ExpectedRelay:
    """The connection program a verifier drive expects, with the check of its files stood in for by ``current``."""

    def __init__(self, *, current: bool = True) -> None:
        self.current = current

    @staticmethod
    def command(box) -> tuple[str, str, str]:
        from installation_verifier.managed_relay import ManagedRelay

        return ManagedRelay.command(box)

    def verify(self, _box, _active_python) -> dict:
        if not self.current:
            raise ValueError('the private relay does not match the promoted app')
        return {'transport': 'managed', 'matches_promoted_runtime': True}


def bundled_runtime(target: Path, *, program: bytes = b'program', helper: bytes = b'helper',
                    notices: bytes = b'notices', checker: bytes = b'checker') -> Path:
    site = site_packages(target)
    files = {
        relay_payload.PROGRAM_PATH: program, 'daecore/_relay/THIRD-PARTY.txt': notices,
        'daecore/relay.py': helper, 'daecore/__init__.py': b'', relay_payload.CHECKER_PATH: checker,
    }
    lines = []
    for name, data in files.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        key = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        lines.append(f'{name},sha256={key},{len(data)}\n')
    (site / relay_payload.PROGRAM_PATH).chmod(0o700)
    (site / relay_payload.CHECKER_PATH).chmod(0o700)
    for earlier in site.glob('daecore-*.dist-info'):
        shutil.rmtree(earlier)
    info = site / f'daecore-{__version__}.dist-info'
    info.mkdir()
    (info / 'WHEEL').write_text('Root-Is-Purelib: false\n', encoding='utf-8')
    (info / 'METADATA').write_text(f'Version: {__version__}\n', encoding='utf-8')
    (info / 'RECORD').write_text(''.join(lines), encoding='utf-8')
    base = Path(sys._base_executable).resolve().parent
    (target / 'pyvenv.cfg').write_text(f'home = {base}\nversion = {sys.version.split()[0]}\n', encoding='utf-8')
    return target


def publish_bundled(target: Path) -> Path:
    """Publish a complete runtime's connection program as an update does, and return its real file."""
    from daecore.daemon import runtime
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        return runtime.publish_relay(target)


def select_bundled_runtime() -> Path:
    """Publish the files a read-only guide must verify without touching any host."""
    from daecore.daemon import runtime
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.paths import home
    from tests._helpers.runtime_targets import make_runtime_target

    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        target = make_runtime_target(home())
        bundled_runtime(target, helper=b'launcher')
        runtime.publish_relay(target)
        runtime.flip_to(target)
    return target
