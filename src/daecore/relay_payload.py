"""Verify a bundled relay before a managed install can use or publish it.

The handover can read the staged release or a recovery kit without executing
a candidate. An installer's RECORD by itself never proves the files on disk.
"""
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
PROGRAM_PATH = f'daecore/_relay/{PROGRAM}'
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
    """Keep the startup interpreter until the publisher can retire the relay folder.

    Only the publisher knows when a connection has released its lock. A
    process listing misses the Python needed by an idle Rust connection.
    """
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
    if os.name != 'nt' and (not mode & stat.S_IXUSR or not os.access(path, os.X_OK)):
        raise RuntimeError('the installed Daecore relay is not executable')


@dataclass(frozen=True)
class RelayPayload:
    """The app's expected program, notices and Python helper, in that order."""

    program: tuple[str, int]
    notices: tuple[str, int]
    helper: tuple[str, int]

    def read(self, package: Path) -> tuple[bytes, bytes, bytes]:
        """Return the very bytes that were checked, including for private copies."""
        folder = package / '_relay'
        _regular(package, directory=True)
        _regular(folder, directory=True)
        if {p.name for p in folder.iterdir()} != {PROGRAM, NOTICES}:
            raise RuntimeError('unexpected or missing bundled relay files')
        require_executable(folder / PROGRAM)

        def checked(path, expected):
            digest, size = expected
            if _regular(path).st_size != size:
                raise RuntimeError(f'wrong size for the installed relay file {path.name}')
            with path.open('rb') as stream:
                data = stream.read(size + 1)
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f'the installed relay file {path.name} differs from the release')
            return data

        return (checked(folder / PROGRAM, self.program), checked(folder / NOTICES, self.notices),
                checked(package / 'relay.py', self.helper))


def from_record(record: str, *, required: bool = False) -> RelayPayload | None:
    """An older, Python-only app has no native entries. A partial set is never valid."""
    if not required and 'daecore/_relay/' not in record.casefold():
        return None
    files = {}
    try:
        for row in csv.reader(io.StringIO(record), strict=True):
            if not row or not (row[0].casefold().startswith('daecore/_relay/') or row[0].casefold() == HELPER):
                continue
            name = row[0]
            if (name not in _MEMBERS or name in files or len(row) != 3
                    or not re.fullmatch(r'sha256=[\w-]{43}', row[1], flags=re.ASCII)
                    or not re.fullmatch('[1-9][0-9]{0,8}', row[2]) or int(row[2]) > _MAX_FILE):
                raise RuntimeError('invalid bundled relay file record')
            digest = base64.urlsafe_b64decode(row[1][7:] + '=')
            files[name] = (digest.hex(), int(row[2]))
    except csv.Error as exc:
        raise RuntimeError('invalid bundled relay file record') from exc
    if set(files) != _MEMBERS:
        raise RuntimeError('incomplete bundled relay file record')
    return RelayPayload(files[PROGRAM_PATH], files[f'daecore/_relay/{NOTICES}'], files[HELPER])


def requires_program(package: Path) -> bool:
    """A startup-only helper cannot serve an agent, even after losing its wheel metadata."""
    return any(file_probe.path_exists(package / name, follow_symlinks=False)
               for name in ('_relay', 'relay_support/broker_entry.py'))


def installed(package: Path, version: str, record: str, *, expected: RelayPayload | None = None) -> RelayPayload | None:
    """Check against the independent build when available, then measure the actual files."""
    if not re.fullmatch(r'[A-Za-z0-9_.+!]+', version):
        raise RuntimeError('invalid version in the installed Daecore package')
    required = expected is not None or requires_program(package)
    wheel = package.parent / f'daecore-{version}.dist-info' / 'WHEEL'
    if not required and file_probe.path_exists(wheel, follow_symlinks=False):
        _regular(wheel)
        required = 'root-is-purelib: false' in wheel.read_text(encoding='utf-8').lower()
    payload = from_record(record, required=required)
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
            return payload
    except (zipfile.BadZipFile, UnicodeError) as exc:
        raise RuntimeError('invalid local relay wheel') from exc
