"""The record of what Daecore gave its document reader on Windows, kept outside the home, which a person can delete.

It tells what has to be taken back later. What is really there, the disk and Windows tell.
"""
from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore._atomic_file import publish_bytes
from daecore.exception_text import diagnostic_text
from daecore.held_lock import acquire_held_lock
from daecore.managed_pythons import versioned_python_folder
from daecore.private_files import control_directory, read_control_bytes
from daecore.reader_sandbox.access import READ_EXECUTE
from daecore.reader_sandbox.profile import ReaderProfile

ACTIVE, REMOVING, RELOCATING = 'active', 'removing', 'relocating'
_RECORD = 'decoder-access.json'
_RECORD_BYTES = 1 << 20


@dataclass
class RuntimeNote:
    """One runtime's reader: the runtime's folder, the Python it runs on and the private copy made for it."""

    enrollment: str
    identity: list[int]
    base: str
    tree: list[int] | None = None
    # The copy that a new one replaces, until that swap is finished.
    previous_tree: list[int] | None = None
    # Where retirement moves the runtime.
    retiring: str | None = None

    def payload(self):
        optional = {'previous_tree', 'retiring'}
        return {name: value for name, value in asdict(self).items() if value is not None or name not in optional}


@dataclass
class SandboxRecord:
    """What one installation's reader holds. ``storage`` identifies the profile's folder that was closed to it."""

    home: Path
    installation: str
    sid: str
    phase: str = ACTIVE
    storage: dict | None = None
    runtimes: dict[str, RuntimeNote] = field(default_factory=dict)
    bases: dict[str, list[int]] = field(default_factory=dict)

    def payload(self):
        return {'home': str(self.home), 'installation': self.installation, 'sid': self.sid, 'phase': self.phase,
                'access_mask': READ_EXECUTE, 'storage': self.storage, 'bases': self.bases,
                'runtimes': {name: note.payload() for name, note in self.runtimes.items()}}


class RecordFile:
    """The record in the account's control folder. Every change holds one lock."""

    def __init__(self, home, profile_prefix):
        self.home = home
        self._prefix = profile_prefix
        self.pool = runtime_use.runtime_control_directory(home)
        self.path = self.pool / _RECORD
        self._stored = None

    def profile(self, installation):
        return ReaderProfile(self._prefix + installation)

    def manifest(self, note):
        """Where the published copy's file details are kept, so that a start can check it without reading it."""
        return self.pool / f'decoder-tree-{note.enrollment}.json'

    def exists(self):
        return file_probe.path_exists(self.path, follow_symlinks=False)

    @contextmanager
    def held(self):
        runtime_use.ensure_runtime_control_pool(self.pool, self.home)
        with control_directory(self.pool, private=True):
            lock = acquire_held_lock(self.pool / 'decoder-access.lock', purpose='decoder-provision')
            if lock is None:
                raise OSError('another Daecore process is setting up the document reader')
            with lock:
                yield

    def read(self):
        """The record, or None when there is none or its content is damaged. A file that cannot be read is an error."""
        try:
            raw = read_control_bytes(self.path, max_bytes=_RECORD_BYTES)
        except FileNotFoundError:
            return None
        self._stored = raw
        try:
            return _parsed(json.loads(raw), self.profile)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            logging.getLogger(__name__).warning('The document reader\'s record is damaged: %s', diagnostic_text(error))
            return None

    def write(self, record):
        """Store the record, unless the file already says the same."""
        body = json.dumps(record.payload(), sort_keys=True).encode()
        if body == self._stored:
            return
        if len(body) > _RECORD_BYTES:
            raise OSError('the document reader\'s record is too large')
        publish_bytes(self.path, body)
        self._stored = body

    def remove(self):
        self.path.unlink(missing_ok=True)
        self._stored = None


def _parsed(value, profile_of):
    """Check a stored record whole: its paths are where access is taken back and folders are deleted."""
    home, installation = Path(value['home']), _identifier(value['installation'])
    profile = profile_of(installation)
    if (not home.is_absolute() or (value['sid'], value['access_mask']) != (profile.sid, READ_EXECUTE)
            or value['phase'] not in (ACTIVE, REMOVING, RELOCATING)):
        raise ValueError('record of another installation or version')
    record = SandboxRecord(home, installation, profile.sid, value['phase'], _storage(value['storage'], profile))
    record.bases = {_base(path): _identity(known) for path, known in value['bases'].items()}
    record.runtimes = {name: _note(home, name, note) for name, note in value['runtimes'].items()}
    if not {note.base for note in record.runtimes.values()} <= record.bases.keys():
        raise ValueError('a runtime without its base interpreter')
    return record


def _note(home, name, value):
    root = home / 'runtime' / name
    if root.name != name or not runtime_use.is_managed_runtime_location(root):
        raise ValueError('a runtime outside its folder')
    tree, previous, retiring = value['tree'], value.get('previous_tree'), value.get('retiring')
    return RuntimeNote(_identifier(value['enrollment']), _identity(value['identity']), value['base'],
                       None if tree is None else _identity(tree),
                       None if previous is None else _identity(previous),
                       None if retiring is None else _destination(retiring, name))


def _identifier(value):
    if not re.fullmatch(r'[0-9a-f]{32}', value):
        raise ValueError('an identifier')
    return value


def _identity(value):
    """A folder's volume and file number."""
    if not isinstance(value, list) or [type(part) for part in value] != [int, int]:
        raise ValueError('a folder identity')
    return value


def _destination(value, name):
    """A retired runtime waits for its deletion in the payload of its own work folder."""
    path = Path(value)
    if (not path.is_absolute() or '..' in path.parts or (path.name, path.parent.name) != (name, 'payload')
            or not re.fullmatch(r'runtime-prune-[0-9a-f]{32}', path.parent.parent.name)):
        raise ValueError('a retirement destination')
    return value


def _base(value):
    from _daecore_entry import managed_python_root

    path = Path(value)
    if path.parent != managed_python_root() or not versioned_python_folder(path):
        raise ValueError('a base interpreter outside its folder')
    return value


def _storage(value, profile):
    if value is None:
        return None
    if not profile.owns(Path(value['path'])):
        raise ValueError('storage of another profile')
    return {'path': value['path'], 'identity': _identity(value['identity']),
            'profile_folder': _identity(value['profile_folder'])}
