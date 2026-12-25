"""Independent readback for the native installation rehearsal.

The build, sandbox and installer supply the three expected identities.
Never infer the desired transport from the registration being checked.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from installation_verifier import sandbox

if TYPE_CHECKING:
    from installation_verifier.relay_install import RelayWheel

_PROGRAM = 'daecore-relay.exe' if os.name == 'nt' else 'daecore-relay'
_FILES = {_PROGRAM: 'program', 'mcp_relay.py': 'helper', 'THIRD-PARTY.txt': 'notices'}


def _hash(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _selected(directory: Path) -> Path:
    """Require exactly one private hop, including its lexical form."""
    from daecore import private_files

    active = directory / 'active'
    info = active.lstat()
    if os.name == 'nt':
        if info.st_reparse_tag != stat.IO_REPARSE_TAG_MOUNT_POINT:
            raise ValueError('the permanent command does not use a junction')
        with private_files.private_windows_link_handle(active, writable=False):
            link = os.readlink(active)
            name = Path(link).name
            if link != '\\\\?\\' + str(directory / name):
                raise ValueError('the junction is outside the private relay directory')
    else:
        if not stat.S_ISLNK(info.st_mode) or info.st_uid != os.getuid():
            raise ValueError('unowned relay selection')
        name = os.readlink(active)
    if not re.fullmatch('[0-9a-f]{64}', name):
        raise ValueError('unexpected relay selection')
    return directory / name


@dataclass(frozen=True)
class ManagedRelay:
    """Expected release bytes and trusted interpreter, supplied before the host config is read."""

    wheel: RelayWheel
    python: Path
    python_sha256: str

    @classmethod
    def for_install(cls, wheel: RelayWheel, interpreter: Path) -> ManagedRelay:
        python = interpreter.resolve(strict=True)
        if os.name == 'nt':
            python = python.with_name('pythonw.exe')
        return cls(wheel, python, _hash(python))

    @staticmethod
    def command(box: sandbox.Sandbox) -> tuple[str, str, str]:
        root = sandbox.managed_python_root(box).parent / 'relay' / 'native'
        return (root / 'active' / _PROGRAM).as_posix(), '--managed', str(root)

    @staticmethod
    def check_process(box: sandbox.Sandbox, selection: str, pid: int) -> None:
        """A relay already running from an older folder can also answer health."""
        import psutil

        _, flag, root = ManagedRelay.command(box)
        process = psutil.Process(pid)
        expected = Path(root) / selection / _PROGRAM
        if (not Path(process.exe()).samefile(expected) or process.cmdline()[1:] != [flag, root]
                or not process.is_running()):
            raise ValueError('the running relay differs from the selected installation')

    def verify(self, box: sandbox.Sandbox, active_python: Path) -> dict:
        """Check both copies against the wheel even if the local records agree with each other."""
        import relay_wheel

        from daecore import private_files
        from daecore.relay_support.runtime_selection import venv_base_python

        runtime = active_python.parent.parent
        if runtime.parent != box.home / 'runtime':
            raise ValueError('unexpected managed runtime')
        base = venv_base_python(runtime)
        if base and os.name == 'nt':
            base = base.with_name('pythonw.exe')
        if (base != self.python or base.resolve(strict=True) != self.python
                or _hash(base) != self.python_sha256):
            raise ValueError('the interpreter differs from the installation')
        info = base.lstat()
        if info.st_nlink != 1:
            folder = base.parent if os.name == 'nt' else base.parent.parent
            alias = base.with_name(_PROGRAM)
            if (info.st_nlink != 2 or folder.parent != sandbox.managed_python_root(box)
                    or not re.fullmatch(r'cpython-\d+\.\d+\.\d+[^-]*(?:-[^-]+){3}', folder.name)
                    or (os.name != 'nt' and base.parent.name != 'bin')
                    or alias == base or not os.path.samestat(info, alias.lstat())):
                raise ValueError('unexpected interpreter links')
        self.wheel.installed(active_python)
        expected = {
            'program': self.wheel.members[f'{relay_wheel.DIRECTORY}/{_PROGRAM}'],
            'notices': self.wheel.members[f'{relay_wheel.DIRECTORY}/{relay_wheel.NOTICES}'],
            'helper': self.wheel.members['daecore/relay.py'],
            'python': str(base), 'python_sha256': self.python_sha256,
        }
        root = Path(self.command(box)[-1])
        if root.resolve().is_relative_to(box.home.resolve()):
            raise ValueError('the public command would move with the data folder')
        with private_files.control_directory(root.parent, trusted=True), (
            private_files.control_directory(root, private=True)
        ):
            selected = _selected(root)
            with private_files.control_directory(selected, private=True):
                if {path.name for path in selected.iterdir()} != {*_FILES, 'install.json'}:
                    raise ValueError('unexpected private relay files')
                record = private_files.read_control_bytes(selected / 'install.json', max_bytes=65536, private=True)
                values = json.loads(record)
                if (hashlib.sha256(record).hexdigest() != selected.name or not isinstance(values, dict)
                        or record != json.dumps(values, sort_keys=True).encode()):
                    raise ValueError('the selection does not identify this manifest')
                if 'instance' in values:
                    instance = values.pop('instance')
                    if not isinstance(instance, str) or not re.fullmatch('[0-9a-f]{32}', instance):
                        raise ValueError('invalid repair identity')
                if values != expected:
                    raise ValueError('the private relay does not match the promoted app')
                for name, key in _FILES.items():
                    data = private_files.read_control_bytes(selected / name, max_bytes=128 * 1024 * 1024, private=True)
                    if hashlib.sha256(data).hexdigest() != expected[key]:
                        raise ValueError(f'wrong installed {key}')
                if not os.access(selected / _PROGRAM, os.X_OK) or _selected(root) != selected:
                    raise ValueError('the selected program changed or is not executable')
        return {'transport': 'managed', 'wheel_sha256': self.wheel.sha256, 'program_sha256': expected['program'],
                'helper_sha256': expected['helper'], 'interpreter_sha256': self.python_sha256,
                'selection': selected.name, 'matches_promoted_runtime': True, 'outside_runtime_dir': True}
