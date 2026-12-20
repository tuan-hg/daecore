"""Verify the installed native programs against their package records."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import re
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe, private_files

PROGRAM = 'daecore-relay.exe' if os.name == 'nt' else 'daecore-relay'
CHECKER = 'daecore-file-check.exe' if os.name == 'nt' else 'daecore-file-check'
CHECKER_PATH = f'daecore/_relay/{CHECKER}'
PROGRAM_PATH = f'daecore/_relay/{PROGRAM}'
EXECUTABLES = {CHECKER_PATH, PROGRAM_PATH}
NOTICES = 'THIRD-PARTY.txt'
HELPER = 'daecore/relay.py'
MANIFEST = 'install.json'
_MEMBERS = {PROGRAM_PATH, f'daecore/_relay/{NOTICES}', HELPER}
_MAX_FILE = 128 * 1024 * 1024


@dataclass(frozen=True)
class RelayCommand:
    """The verified host command and the installation it referred to at review."""

    runtime: Path
    slot: Path
    command: tuple[str, str, str]

    @property
    def directory(self) -> str:
        return self.command[-1]


def slot_name(value: str) -> bool:
    return bool(re.fullmatch('[0-9a-f]{64}', value))


def read_manifest(slot: Path) -> dict:
    """The private directory name binds the connection to one startup interpreter."""
    raw = private_files.read_control_bytes(slot / MANIFEST, max_bytes=65536, private=True)
    if hashlib.sha256(raw).hexdigest() != slot.name:
        raise OSError('the relay manifest changed')
    record = json.loads(raw)
    python = record.get('python') if isinstance(record, dict) else None
    if not isinstance(python, str) or not Path(python).is_absolute():
        raise OSError('invalid relay manifest')
    return record


def retained_interpreters(python_root: Path) -> list[Path]:
    """An idle connection can still need its interpreter until its lock is released."""
    native = python_root.with_name('relay') / 'native'
    if not file_probe.path_exists(native, follow_symlinks=False):
        return []
    keep = []
    with private_files.control_directory(native, private=True):
        for slot in native.iterdir():
            if slot_name(slot.name):
                python = Path(read_manifest(slot)['python'])
                if python.is_relative_to(python_root):
                    keep.append(python)
    return keep


def _regular(path: Path, *, directory=False) -> os.stat_result:
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or getattr(info, 'st_reparse_tag', 0):
        raise RuntimeError(f'unexpected link or file type in the installed relay: {path.name}')
    return info


def require_executable(path: Path) -> None:
    mode = _regular(path).st_mode
    if os.name == 'nt':
        return
    if not mode & stat.S_IXUSR or not os.access(path, os.X_OK):
        raise RuntimeError('the installed Daecore relay is not executable')


@dataclass(frozen=True)
class RelayPayload:
    """A verified app can publish the relay while keeping the checker local."""

    program: tuple[str, int]
    notices: tuple[str, int]
    helper: tuple[str, int]
    checker: tuple[str, int] | None = None

    def require_checker(self) -> tuple[str, int]:
        if self.checker is None:
            raise RuntimeError('missing bundled file checker')
        return self.checker

    def checker_bytes(self, package) -> bytes:
        record = self.require_checker()
        path = package / '_relay' / CHECKER
        require_executable(path)
        return _checked(path, record)

    def read(self, package: Path) -> tuple[bytes, bytes, bytes]:
        """Return the very bytes that were checked, including for private copies."""
        folder = package / '_relay'
        _regular(package, directory=True)
        _regular(folder, directory=True)
        expected = {PROGRAM, NOTICES, CHECKER} if self.checker else {PROGRAM, NOTICES}
        if {p.name for p in folder.iterdir()} != expected:
            raise RuntimeError('unexpected or missing bundled relay files')
        require_executable(folder / PROGRAM)
        # Rollback can restore a relay from a release that predates the checker.
        if self.checker or file_probe.path_exists(package / 'workspace/_checker.py'):
            self.checker_bytes(package)

        return (_checked(folder / PROGRAM, self.program), _checked(folder / NOTICES, self.notices),
                _checked(package / 'relay.py', self.helper))


def _checked(path: Path, expected) -> bytes:
    digest, size = expected
    if _regular(path).st_size != size:
        raise RuntimeError(f'wrong size for the installed relay file {path.name}')
    with path.open('rb') as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f'the installed relay file {path.name} differs from the release')
    return data


def _member(row):
    if len(row) != 3 or row[0] not in _MEMBERS | {CHECKER_PATH}:
        raise RuntimeError('invalid bundled relay file record')
    _, value, size = row
    if not re.fullmatch(r'sha256=[\w-]{43}', value, flags=re.ASCII):
        raise RuntimeError('invalid bundled relay file record')
    if not re.fullmatch('[1-9][0-9]{0,8}', size) or int(size) > _MAX_FILE:
        raise RuntimeError('invalid bundled relay file record')
    return base64.urlsafe_b64decode(value[7:] + '=').hex(), int(size)


def _relevant(name: str) -> bool:
    return name.startswith('daecore/_relay/') or name == HELPER


def from_record(record: str, *, required: bool = False) -> RelayPayload | None:
    """An older Python-only app has no native entries. A partial set is never valid."""
    if not required and 'daecore/_relay/' not in record.casefold():
        return None
    files = {}
    try:
        for row in csv.reader(io.StringIO(record), strict=True):
            if not row or not _relevant(row[0].casefold()):
                continue
            if row[0] in files:
                raise RuntimeError('invalid bundled relay file record')
            files[row[0]] = _member(row)
    except csv.Error as exc:
        raise RuntimeError('invalid bundled relay file record') from exc
    checker = files.pop(CHECKER_PATH, None)
    if set(files) != _MEMBERS:
        raise RuntimeError('incomplete bundled relay file record')
    if not checker and 'daecore/workspace/_checker.py' in record:
        raise RuntimeError('missing bundled file checker')
    return RelayPayload(files[PROGRAM_PATH], files[f'daecore/_relay/{NOTICES}'], files[HELPER], checker)


def file_checker(package: Path) -> Path | None:
    """Only a wheel with a matching file record can supply a worker."""
    from daecore import __version__

    folder = package / '_relay'
    if not file_probe.path_exists(folder, follow_symlinks=False):
        if _platform_wheel(package, __version__):
            raise RuntimeError('missing bundled file checker')
        return None
    _regular(folder, directory=True)
    record = package.parent / f'daecore-{__version__}.dist-info' / 'RECORD'
    _regular(record)
    payload = from_record(record.read_text(encoding='utf-8'), required=True)
    payload.checker_bytes(package)
    return folder / CHECKER


def requires_program(package: Path) -> bool:
    """A startup-only helper cannot serve an agent, even after losing its wheel metadata."""
    return any(file_probe.path_exists(package / name, follow_symlinks=False)
               for name in ('_relay', 'relay_support/broker_entry.py'))


def _platform_wheel(package, version):
    wheel = package.parent / f'daecore-{version}.dist-info' / 'WHEEL'
    if not file_probe.path_exists(wheel, follow_symlinks=False):
        return False
    _regular(wheel)
    return 'root-is-purelib: false' in wheel.read_text(encoding='utf-8').lower()


def installed(package: Path, version: str, record: str, *, expected: RelayPayload | None = None) -> RelayPayload | None:
    """Check against the independent build when available, then measure the actual files."""
    if not re.fullmatch(r'[A-Za-z0-9_.+!]+', version):
        raise RuntimeError('invalid version in the installed Daecore package')
    required = expected is not None or requires_program(package)
    payload = from_record(record, required=required or _platform_wheel(package, version))
    if expected is not None and expected != payload:
        raise RuntimeError('the relay record differs from the staged release')
    if payload is not None:
        payload.read(package)
    return payload


def from_wheel(path: Path) -> RelayPayload:
    """A local native build must supply the expected hashes before the installer runs."""
    try:
        with zipfile.ZipFile(path) as archive:
            records = [entry for entry in archive.infolist() if entry.filename.endswith('.dist-info/RECORD')]
            if len(records) != 1 or records[0].file_size > 8 * 1024 * 1024:
                raise RuntimeError('invalid local relay wheel record')
            payload = from_record(archive.read(records[0]).decode('utf-8'), required=True)
            assert payload is not None
            payload.require_checker()
            return payload
    except (zipfile.BadZipFile, UnicodeError) as exc:
        raise RuntimeError('invalid local relay wheel') from exc
