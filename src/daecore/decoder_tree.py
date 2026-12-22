"""The Windows decoder's private copy of its program and reader packages."""
from __future__ import annotations

import hashlib
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
from pathlib import Path

from daecore.document_formats import READER_PACKAGES
from daecore.file_read import open_checked_regular
from daecore.operation_files import WorkArea
from daecore.private_files import control_directory, create_private_directory

# Supporting modules in the reader closure. Python's own modules come from the versioned base.
_SUPPORT = {'PIL', 'linkify_it', 'markdown_it', 'mdurl', 'yaml'}
_OPEN_TOGETHER = 8


def _contents(path, output=None):
    """Hash the opened source bytes, optionally writing them to a newly created file."""
    digest = hashlib.sha256()
    # The inventory holds this file's physical parent chain. An installed input may have other NTFS names.
    with open_checked_regular(path) as fd:
        remaining = os.fstat(fd).st_size
        while remaining:
            part = os.read(fd, min(remaining, 1024 * 1024))
            if not part:
                raise OSError(f'decoder file changed during read: {path}')
            digest.update(part)
            if output is not None:
                output.write(part)
            remaining -= len(part)
    return digest.digest()


def _linked(info):
    return getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


def _required_packages():
    return {'daecore'} | {name for packages in READER_PACKAGES.values() for roots in packages.values() for name in roots}


def _installed(site):
    """The reader's own packages among everything installed there."""
    packages = _required_packages() | _SUPPORT
    for path in site.iterdir():
        directory = path.name in packages
        if not directory and path.name != 'typing_extensions.py':
            continue
        if directory != path.is_dir():
            raise OSError(f'unexpected reader package layout: {path}')
        yield path


def _walk(root, *, source):
    """Yield each name with its details while its parent folders are held. Only installed files may share an NTFS object."""
    def visit(path):
        info = path.lstat()
        if _linked(info):
            raise OSError(f'linked decoder path: {path}')
        if stat.S_ISDIR(info.st_mode):
            yield path.relative_to(root), path, info
            with control_directory(path):
                for child in path.iterdir():
                    if source and (child.name == '__pycache__' or child.suffix == '.pyc'):
                        continue
                    yield from visit(child)
        elif stat.S_ISREG(info.st_mode) and (source or info.st_nlink == 1):
            yield path.relative_to(root), path, info
        else:
            raise OSError(f'linked or irregular decoder file: {path}')

    with control_directory(root):
        for path in _installed(root) if source else root.iterdir():
            yield from visit(path)


def _inventory(root, describe, *, source=False):
    """What ``describe`` says of every name. A folder has no contents."""
    with closing(_walk(root, source=source)) as entries:
        return {relative: describe(relative, path, info) for relative, path, info in entries}


def _hashed(_relative, path, info):
    return None if stat.S_ISDIR(info.st_mode) else _contents(path)


def _stamped(_relative, _path, info):
    return info.st_dev, info.st_ino, info.st_mtime_ns, None if stat.S_ISDIR(info.st_mode) else info.st_size


def _copied_to(destination):
    def copy(relative, path, info):
        if stat.S_ISDIR(info.st_mode):
            (destination / relative).mkdir()
            return None
        # Descendants inherit from the private root, including its later reader grant.
        with (destination / relative).open('xb') as output:
            return _contents(path, output)
    return copy


def _installed_inventory(site, describe=_hashed):
    inventory = _inventory(site, describe, source=True)
    if (not all(Path(name) in inventory for name in _required_packages())
            or inventory.get(DecoderTree.ENTRY) is None):
        raise OSError('decoder entry or required reader package is missing')
    return inventory


def _open_ahead(root, *, source=False):
    """Open new files several at a time. Antivirus scans each one on its first open, which is most of a copy's time.

    Nothing seen here is trusted: the checked read that follows judges every file.
    """
    def opened(path):
        with suppress(OSError), open_checked_regular(path):
            pass

    with closing(_walk(root, source=source)) as entries:
        files = [path for _, path, info in entries if stat.S_ISREG(info.st_mode)]
    with ThreadPoolExecutor(_OPEN_TOGETHER, thread_name_prefix='daecore-reader-copy') as pool:
        for _ in pool.map(opened, files):
            pass


class DecoderTree:
    ENTRY = Path('daecore/document_extraction/entry.py')

    def __init__(self, runtime):
        self.runtime = runtime
        self.root = runtime / 'decoder'
        self.entry = self.root / self.ENTRY

    def present(self, expected, *, path=None):
        """A missing copy is repairable. An unknown object at this name is never ours to replace."""
        path = self.root if path is None else path
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(info.st_mode) or _linked(info) or [info.st_dev, info.st_ino] != expected:
            raise OSError(f'decoder tree was rebound or not enrolled: {path}')
        return True

    @contextmanager
    def work(self):
        area = WorkArea.for_publication(self.runtime.parent.parent, self.root)
        with area.allocate('decoder-tree', reason='private reader copy publication') as group:
            group.payload.mkdir()
            yield group.payload

    @contextmanager
    def replacement(self, runtime_id, expected, *, manifest=None):
        """Yield a fully verified same-volume replacement, or None if the enrolled copy is current."""
        site = self.runtime / 'Lib' / 'site-packages'
        with control_directory(self.runtime):
            info = self.runtime.lstat()
            if [info.st_dev, info.st_ino] != runtime_id:
                raise OSError('decoder runtime was rebound during private copy')
            if self.present(expected):
                current = (self.manifest() == manifest if manifest is not None else
                           _inventory(self.root, _hashed) == _installed_inventory(site))
                if current:
                    yield None
                    return
            with self.work() as payload:
                staged = payload / 'new'
                create_private_directory(staged)
                _open_ahead(site, source=True)
                source = _installed_inventory(site, _copied_to(staged))
                _open_ahead(staged)
                if _inventory(staged, _hashed) != source:
                    raise OSError('private decoder copy differs from the installed reader')
                yield staged

    def manifest(self):
        """Metadata for every private directory and file, bound to the root that was published."""
        entries = _inventory(self.root, _stamped)
        info = self.root.lstat()
        entries = {key.as_posix(): value for key, value in entries.items()}
        return json.dumps(([info.st_dev, info.st_ino], entries), sort_keys=True, separators=(',', ':')).encode()
