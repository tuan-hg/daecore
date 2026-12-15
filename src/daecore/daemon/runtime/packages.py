"""Reuse verified installed distributions for a same-release profile change.

The installed RECORD is checked while its bytes enter a private wheel. Nothing
is built from a checkout or resolved from a package index. Installers regenerate
entry-point launchers for the new interpreter; code, resources and distribution
metadata must retain their exact content. Temporary wheels belong to the caller.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import re
import stat
import zipfile
from dataclasses import dataclass
from email.parser import Parser
from importlib import metadata
from pathlib import Path, PurePosixPath

from daecore import file_probe
from daecore.relay_support.runtime_selection import installed_package_root

_GENERATED = frozenset({'RECORD', 'INSTALLER', 'REQUESTED', 'direct_url.json', 'uv_cache.json'})
_RELAY_PROGRAM = 'daecore/_relay/daecore-relay'


def _hash(data: bytes) -> str:
    return 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')


def _file_hash(path: Path) -> str:
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256')
    return 'sha256=' + base64.urlsafe_b64encode(digest.digest()).decode().rstrip('=')


def _distributions(runtime: Path):
    package = installed_package_root(runtime)
    if package is None:
        raise RuntimeError('the installed Daecore package could not be located')
    found = {}
    for dist in metadata.distributions(path=[str(package.parent)]):
        name = re.sub(r'[-_.]+', '-', dist.metadata['Name'] or '').lower()
        if name in {'daecore', 'daecore-core'}:
            if name in found:
                raise RuntimeError(f'multiple installed distributions named {name}')
            found[name] = dist
    if set(found) != {'daecore', 'daecore-core'}:
        raise RuntimeError('both installed Daecore distributions are required')
    return found


def _record(dist):
    record = dist.read_text('RECORD')
    if not record:
        raise RuntimeError('installed package has no file record; reinstall from a wheel')
    rows = list(csv.reader(io.StringIO(record)))
    if any(len(row) != 3 for row in rows):
        raise RuntimeError('installed package has a malformed file record')
    info = next((p.parent for p in (PurePosixPath(row[0]) for row in rows)
                 if p.name == 'METADATA' and p.parent.name.endswith('.dist-info')), None)
    if info is None:
        raise RuntimeError('installed package metadata is incomplete')
    return info, rows


def _members(dist):
    # Distribution.files filters missing files on some Python versions. Read
    # RECORD itself so a damaged installation cannot become a smaller package.
    info, rows = _record(dist)
    launchers = {entry.name for entry in dist.entry_points if entry.group in {'console_scripts', 'gui_scripts'}}
    base = Path(dist.locate_file('')).resolve()
    seen = set()
    for name, recorded_hash, recorded_size in rows:
        if '\\' in name or ':' in name:
            raise RuntimeError(f'installed package contains an invalid path: {name}')
        item = PurePosixPath(name)
        if name in seen:
            raise RuntimeError(f'duplicate installed file: {name}')
        seen.add(name)
        if '__pycache__' in item.parts or item.suffix == '.pyc':
            continue
        if item.parent == info and item.name in _GENERATED:
            continue
        path = Path(dist.locate_file(item))
        if '..' in item.parts or item.is_absolute():
            scripts = base.parent.parent / 'Scripts' if base.parent.name.casefold() == 'lib' else base.parent.parent.parent / 'bin'
            if path.resolve().parent == scripts.resolve() and item.name in {
                spelling for entry in launchers for spelling in (entry, f'{entry}.exe', f'{entry}-script.py')
            }:
                continue
            raise RuntimeError(f'installed package contains an unsupported external file: {name}')
        if file_probe.path_is_symlink(path) or not path.resolve().is_relative_to(base):
            raise RuntimeError(f'installed file escapes its package: {name}')
        if os.name != 'nt' and name == _RELAY_PROGRAM:
            mode = path.stat().st_mode
            if not stat.S_ISREG(mode) or not mode & stat.S_IXUSR or not os.access(path, os.X_OK):
                raise RuntimeError('the installed Daecore relay is not executable')
        algorithm, _, expected = recorded_hash.partition('=')
        if algorithm not in {'sha256', 'sha384', 'sha512'} or not expected or not recorded_size.isdigit():
            raise RuntimeError(f'installed file has no strong integrity record: {name}')
        yield name, path, (algorithm, expected), int(recorded_size)


def _verify_namespace(name, dist, members):
    namespace = name.replace('-', '_')
    package = Path(dist.locate_file(namespace))
    actual = {f'{namespace}/{path.relative_to(package).as_posix()}' for path in file_probe.path_rglob(package, '*')
              if file_probe.path_is_file(path) and '__pycache__' not in path.parts and path.suffix != '.pyc'}
    if actual != {member for member in members if member.startswith(f'{namespace}/')}:
        raise RuntimeError(f'the installed {name} tree and its file record disagree')


@dataclass(frozen=True)
class PackageSnapshot:
    version: str
    wheels: tuple[Path, ...]
    files: dict[str, dict[str, str]]
    origins: dict[str, bytes | None]

    def verify_and_restore_origins(self, runtime: Path) -> None:
        """Verify candidate code before restoring its original package provenance."""
        for name, dist in _distributions(runtime).items():
            actual = {key: _file_hash(path) for key, path, _, _ in _members(dist)}
            _verify_namespace(name, dist, actual)
            if actual != self.files[name]:
                raise RuntimeError(f'candidate {name} differs from the installed package')
            info, _ = _record(dist)
            origin_name = (info / 'direct_url.json').as_posix()
            origin_path = Path(dist.locate_file(origin_name))
            origin = self.origins[name]
            if origin is None:
                origin_path.unlink(missing_ok=True)
            else:
                origin_path.write_bytes(origin)
            record_path = Path(dist.locate_file(info / 'RECORD'))
            rows = [row for row in csv.reader(io.StringIO(record_path.read_text(encoding='utf-8')))
                    if row[0] != origin_name]
            if origin is not None:
                rows.append([origin_name, _hash(origin), str(len(origin))])
            with record_path.open('w', encoding='utf-8', newline='') as output:
                csv.writer(output, lineterminator='\n').writerows(rows)


def capture_packages(runtime: Path, directory: Path) -> PackageSnapshot:
    """Capture both installed distributions, refusing missing or changed bytes."""
    distributions = _distributions(runtime)
    wheels, manifests, origins = [], {}, {}
    for name, dist in distributions.items():
        wheel_text = dist.read_text('WHEEL')
        if wheel_text is None:
            raise RuntimeError(f'{name} has no wheel metadata; editable installs cannot change profiles')
        wheel_meta = Parser().parsestr(wheel_text)
        tags = wheel_meta.get_all('Tag', [])
        if wheel_meta['Wheel-Version'] != '1.0' or not tags or any(not re.fullmatch(r'[\w.]+-[\w.]+-[\w.]+', tag) for tag in tags):
            raise RuntimeError(f'{name} has unsupported wheel metadata')
        normalized = name.replace('-', '_')
        version = dist.version
        if not re.fullmatch(r'[A-Za-z0-9_.+!]+', version):
            raise RuntimeError(f'{name} has an invalid installed version')
        parts = [sorted({tag.split('-')[i] for tag in tags}) for i in range(3)]
        tag = '-'.join('.'.join(part) for part in parts)
        target = directory / f'{normalized}-{version}-{tag}.whl'
        manifest, rows = {}, []
        info = None
        with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for member, path, expected, size in _members(dist):
                if member.endswith('.dist-info/METADATA'):
                    info = PurePosixPath(member).parent
                verifier = hashlib.new(expected[0])
                digest = hashlib.sha256()
                count = 0
                # A plain ZipFile.open(name, 'w') strips execution permission.
                # Only the verified program needs it, never the helper or other data.
                entry = zipfile.ZipInfo(member)
                entry.compress_type = archive.compression
                if os.name != 'nt' and member == _RELAY_PROGRAM:
                    entry.external_attr = (stat.S_IFREG | 0o755) << 16
                with path.open('rb') as source, archive.open(entry, 'w') as destination:
                    while block := source.read(1024 * 1024):
                        verifier.update(block)
                        digest.update(block)
                        count += len(block)
                        destination.write(block)
                encoded = base64.urlsafe_b64encode(verifier.digest()).decode().rstrip('=')
                if count != size or encoded != expected[1]:
                    raise RuntimeError(f'installed {name} file changed: {member}')
                content_hash = 'sha256=' + base64.urlsafe_b64encode(digest.digest()).decode().rstrip('=')
                manifest[member] = content_hash
                rows.append([member, content_hash, str(count)])
            if info is None:
                raise RuntimeError(f'{name} metadata was not recorded')
            record = (info / 'RECORD').as_posix()
            rows.append([record, '', ''])
            buffer = io.StringIO(newline='')
            csv.writer(buffer, lineterminator='\n').writerows(rows)
            archive.writestr(record, buffer.getvalue())
        origin_path = Path(dist.locate_file(info / 'direct_url.json'))
        try:
            origins[name] = origin_path.read_bytes()
        except FileNotFoundError:
            origins[name] = None
        manifests[name] = manifest
        _verify_namespace(name, dist, manifest)
        wheels.append(target)
    return PackageSnapshot(distributions['daecore'].version, tuple(wheels), manifests, origins)
