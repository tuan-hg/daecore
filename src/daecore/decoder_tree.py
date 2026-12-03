"""The Windows decoder's private copy of its program and reader packages."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

from daecore.document_formats import READER_PACKAGES
from daecore.file_read import open_checked_regular
from daecore.operation_files import WorkArea
from daecore.private_files import control_directory, create_private_directory

# Supporting modules in the reader closure. Python's own modules come from the versioned base.
_SUPPORT = {'PIL', 'cryptography', 'linkify_it', 'markdown_it', 'mdurl', 'yaml'}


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


def _inventory(root, *, source, copy_to=None, metadata=False):
    """Directory names and file hashes. Only installed source files may share an NTFS object."""
    inventory = {}
    required = {'daecore'} | {name for packages in READER_PACKAGES.values()
                             for roots in packages.values() for name in roots}

    def visit(path):
        relative = path.relative_to(root)
        info = path.lstat()
        if getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise OSError(f'linked decoder path: {path}')
        if stat.S_ISDIR(info.st_mode):
            inventory[relative] = (info.st_dev, info.st_ino, info.st_mtime_ns, None) if metadata else None
            if copy_to is not None:
                (copy_to / relative).mkdir()
            with control_directory(path):
                for child in path.iterdir():
                    if source and (child.name == '__pycache__' or child.suffix == '.pyc'):
                        continue
                    visit(child)
        elif stat.S_ISREG(info.st_mode) and (source or info.st_nlink == 1):
            if metadata:
                inventory[relative] = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
            elif copy_to is None:
                inventory[relative] = _contents(path)
            else:
                # Descendants inherit from the private root, including its later reader grant.
                with (copy_to / relative).open('xb') as output:
                    inventory[relative] = _contents(path, output)
        else:
            raise OSError(f'linked or irregular decoder file: {path}')

    with control_directory(root):
        for path in root.iterdir():
            if source:
                directory = path.name in required or path.name in _SUPPORT
                module = path.name == 'typing_extensions.py' or re.fullmatch(r'_cffi_backend\.cp\d{2,3}t?-win_amd64\.pyd', path.name)
                if not directory and not module:
                    continue
                if directory != path.is_dir():
                    raise OSError(f'unexpected reader package layout: {path}')
            visit(path)
    if source and (not all(Path(name) in inventory for name in required)
                   or inventory.get(DecoderTree.ENTRY) is None):
        raise OSError('decoder entry or required reader package is missing')
    return inventory


class DecoderTree:
    ENTRY = Path('daecore/document_extraction/entry.py')

    def __init__(self, runtime):
        self.runtime = runtime
        self.root = runtime / 'decoder'
        self.entry = self.root / self.ENTRY

    def present(self, expected):
        """A missing copy is repairable. An unknown object at this name is never ours to replace."""
        try:
            info = self.root.lstat()
        except FileNotFoundError:
            return False
        if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or [info.st_dev, info.st_ino] != expected):
            raise OSError(f'decoder tree was rebound or not enrolled: {self.root}')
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
                           _inventory(self.root, source=False) == _inventory(site, source=True))
                if current:
                    yield None
                    return
            with self.work() as payload:
                staged = payload / 'new'
                create_private_directory(staged)
                source = _inventory(site, source=True, copy_to=staged)
                if _inventory(staged, source=False) != source:
                    raise OSError('private decoder copy differs from the installed reader')
                yield staged

    def manifest(self):
        """Metadata for every private directory and file, bound to the root that was published."""
        entries = _inventory(self.root, source=False, metadata=True)
        info = self.root.lstat()
        entries = {key.as_posix(): value for key, value in entries.items()}
        return json.dumps(([info.st_dev, info.st_ino], entries), sort_keys=True, separators=(',', ':')).encode()
