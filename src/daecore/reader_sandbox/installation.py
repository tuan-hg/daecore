"""What this installation gives its document reader on Windows: a checked private copy, a profile to run under, and
access to that copy and to the Python it runs on.

A record outside the home names all of it, so that it can be taken back. The disk and Windows say what is really there.
What a person deleted, copied or moved by hand is set up again, and needs no removal.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore._atomic_file import publish_bytes
from daecore.document_extraction.level import RuntimeLevel
from daecore.document_extraction.level_probe import ProbeProgram
from daecore.file_replace import held_by_another_program
from daecore.managed_pythons import versioned_python_folder
from daecore.private_files import control_directory, read_control_bytes
from daecore.reader_sandbox import access
from daecore.reader_sandbox.copy_swap import CopySwap
from daecore.reader_sandbox.private_copy import PrivateCopy
from daecore.reader_sandbox.record import (
    ACTIVE,
    RELOCATING,
    REMOVING,
    RecordFile,
    RuntimeNote,
    SandboxRecord,
)
from daecore.relay_support.runtime_selection import installed_package_root, venv_base_python
from daecore.tree_copy import remove_control_tree

_MANIFEST_BYTES = 8 << 20


@dataclass(frozen=True)
class _Runtime:
    """A runtime this installation made, as it is on disk now."""

    path: Path
    enrollment: str
    identity: list[int]
    python: Path

    @classmethod
    def read(cls, home, path):
        from _daecore_entry import managed_python_root

        if path.parent != home / 'runtime' or not runtime_use.is_managed_runtime_location(path):
            raise OSError('the document reader needs a runtime in Daecore\'s own folder')
        with control_directory(path):
            enrollment = runtime_use.runtime_use_record(path)
            if enrollment is None or Path(enrollment['control']) != runtime_use.runtime_control_directory(home):
                raise OSError('this runtime was not set up by this installation of Daecore')
            if installed_package_root(path) != path / 'Lib' / 'site-packages' / 'daecore':
                raise OSError('Daecore is not installed in its runtime\'s own folder')
            python = venv_base_python(path)
            if (python is None or python.parent.parent != managed_python_root()
                    or not versioned_python_folder(python.parent)):
                raise OSError('the Python that Daecore installs for itself is missing, or this runtime uses another one')
            return cls(path, enrollment['id'], access.identity(path), python)

    @property
    def base(self):
        return self.python.parent

    def noted(self, note):
        """Whether a note is of this runtime on this Python, and not of an earlier one in the same place."""
        return (note.enrollment, note.identity, note.base) == (self.enrollment, self.identity, str(self.base))


class Installation:
    """The document reader's setup for every runtime that this installation keeps."""

    def __init__(self, home, *, profile_prefix='Daecore.Decoder.'):
        self.home = Path(home).absolute()
        self.file = RecordFile(self.home, profile_prefix)

    def program(self, runtime):
        """Open a published enrollment for a command without repairing or granting access."""
        with self._own_record() as record:
            now = _Runtime.read(self.home, runtime)
            if record is None or not _ready(record, now):
                raise OSError('the document reader is not set up for this runtime')
            return self._program(record, now)

    def select(self, runtime, *, full=True):
        """Give a runtime its reader and return the launcher. ``full`` compares the private copy with the installed
        files, and a start only with the details kept of it."""
        from daecore.security.key_material import home_identity

        now, installation = _Runtime.read(self.home, Path(runtime).absolute()), home_identity(home=self.home)
        if installation is None:
            raise OSError('Daecore\'s folder has no identity yet')
        with self.file.held():
            record = self._current_record(installation)
            note = self._enroll(record, now)
            self._publish_copy(record, note, now, full=full)
            self._confine(record)
            access.grant(access.Target(now.base, record.bases[note.base], interpreter=True), record.sid)
            access.grant(access.Target(PrivateCopy(now.path).root, note.tree), record.sid)
            return self._program(record, now)

    def retiring(self, runtime, destination):
        """Record where retirement moves a runtime with its private copy, before it does."""
        with self._own_record() as record:
            if record is None or runtime.name not in record.runtimes:
                return
            note = record.runtimes[runtime.name]
            if _place(record, runtime.name) is None:
                self._drop(record, runtime.name)
            else:
                self._swap(record, note, runtime).finish()
                note.retiring = str(destination)
            self.file.write(record)

    def retire(self, runtime, destination):
        """Take back a retired runtime's copy, on either side of a restart after it was moved."""
        with self._own_record() as record:
            note = None if record is None else record.runtimes.get(runtime.name)
            if note is None:
                return
            if note.retiring != str(destination):
                raise OSError('the record does not name where this runtime was moved')
            self._release(record, runtime.name)
            self._drop(record, runtime.name)
            self.file.write(record)

    def uninstall(self, *, relocating=False):
        """Take back everything this home's reader holds, even when deleting its runtime is left for later."""
        installation = self._identity()
        if not (self.file.exists() or self._listed(installation)):
            return
        with self.file.held():
            record = self._recorded(installation)
            if record is None:
                self.file.remove()
            elif record.home == self.home or record.installation == installation:
                record.phase = RELOCATING if relocating else REMOVING
                self.file.write(record)
                self._remove(record)

    @contextmanager
    def _own_record(self):
        """This home's record while nothing else changes it, or None."""
        if not self.file.exists():
            yield None
            return
        with self.file.held():
            record = self.file.read()
            yield record if record is not None and record.home == self.home else None

    def _identity(self):
        from daecore.security.key_material import HomeIdentityError, home_identity

        try:
            return home_identity(home=self.home)
        except HomeIdentityError:
            return None

    def _listed(self, installation):
        """Whether Windows still has this home's profile, as when only the record was lost."""
        with suppress(OSError):  # Without a record, nothing says that there is something to take back.
            return installation is not None and self.file.profile(installation).registered()
        return False

    def _program(self, record, now):
        copy = PrivateCopy(now.path)
        return ProbeProgram(now.python, copy.entry, (copy.root,), self.file.profile(record.installation).name,
                            Path(record.storage['path']), now.enrollment)

    def _current_record(self, installation):
        """The record to go on with, once what another installation or a stopped removal left is taken back."""
        record = self._recorded(installation)
        if (record.home, record.installation, record.phase) == (self.home, installation, ACTIVE):
            return record
        with ExitStack() as held:
            if record.home != self.home:
                _hold_unused(record, held)
            self._remove(record)
        return self._found_record(installation)

    def _recorded(self, installation):
        """The record, or what the disk still shows of a lost one. None when the home that could tell is gone as well."""
        record = self.file.read()
        if record is None and installation is not None:
            record = self._found_record(installation)
        return record

    def _found_record(self, installation):
        """A new record. It names each runtime that already has a private copy, as after the last record was lost."""
        record = SandboxRecord(self.home, installation, self.file.profile(installation).sid)
        for copy in file_probe.path_glob(self.home / 'runtime', 'daecore-*/decoder'):
            with suppress(OSError):  # A runtime that cannot be identified takes no part.
                self._name(record, _Runtime.read(self.home, copy.parent))
        return record

    def _enroll(self, record, now):
        """Bring the record in line with the disk, and name this runtime in it before anything is given to it."""
        for name in [name for name in record.runtimes if _place(record, name) is None]:
            self._drop(record, name)
        note = record.runtimes.get(now.path.name)
        if note is not None and not (now.noted(note) and record.bases[note.base] == access.identity(now.base)):
            self._drop(record, now.path.name)
            note = None
        if note is None:
            note = self._name(record, now)
        note.retiring = None
        self.file.write(record)
        return note

    @staticmethod
    def _name(record, now):
        """Note a runtime with whatever copy stands in it, which is checked before it is used. A Python that the reader
        may not open is refused before the record names it."""
        base, copy = access.identity(now.base), PrivateCopy(now.path)
        if record.bases.get(str(now.base)) != base:
            access.check(access.Target(now.base, base, interpreter=True), record.sid)
            record.bases[str(now.base)] = base
        _forget_level(record.home, now.path)
        note = RuntimeNote(now.enrollment, now.identity, str(now.base), access.standing(copy.root),
                           access.standing(copy.previous))
        record.runtimes[now.path.name] = note
        return note

    def _drop(self, record, name):
        """Take a runtime out of the record, and its Python as well when no other runtime uses that one."""
        note = record.runtimes.pop(name)
        self.file.manifest(note).unlink(missing_ok=True)
        if all(other.base != note.base for other in record.runtimes.values()):
            _revoke_base(note.base, record.bases.pop(note.base), record.sid)

    def _swap(self, record, note, runtime):
        return CopySwap(PrivateCopy(runtime), note, record.sid, lambda: self.file.write(record))

    def _publish_copy(self, record, note, now, *, full):
        """Put a checked copy in place, unless the one there still matches."""
        copy, swap, kept = PrivateCopy(now.path), self._swap(record, note, now.path), self.file.manifest(note)
        swap.finish()
        manifest = None if full else _read_if_there(kept)
        with copy.replacement(now.identity, note.tree, manifest=manifest) as staged:
            if staged is not None:
                swap.publish(staged)
            if staged is not None or manifest is None:
                details = copy.manifest()
                if len(details) > _MANIFEST_BYTES:
                    raise OSError('the document reader\'s copy has too many files')
                publish_bytes(kept, details)

    def _confine(self, record):
        """Have Windows hold the profile, and close to it the storage that Windows gives every profile."""
        profile = self.file.profile(record.installation)
        profile.ensure()
        with profile.storage() as storage:
            if storage != record.storage:
                if record.storage is not None and storage['path'] != record.storage['path']:
                    raise OSError('Windows names another storage folder for the document reader than before')
                # A Windows feature update gives every profile new folders at the same path. What was measured with
                # the old ones no longer counts.
                for name in record.runtimes:
                    _forget_level(record.home, record.home / 'runtime' / name)
                record.storage = storage
                self.file.write(record)
            profile.close_storage(storage)

    def _release(self, record, name):
        """Take back one runtime's private copy, if that runtime is still there."""
        note, place = record.runtimes[name], _place(record, name)
        if place is None:
            return
        _forget_level(record.home, place)
        self._swap(record, note, place).finish()
        copy = PrivateCopy(place)
        if copy.present(note.tree):
            access.revoke(access.Target(copy.root, note.tree), record.sid)
            if record.phase == RELOCATING:  # A copied folder gets another identity. The moved home makes its own.
                with control_directory(place):
                    remove_control_tree(copy.root)

    def _remove(self, record):
        """Take everything back, then delete the profile and the record. A stop in between is resumed from the record."""
        for name, note in record.runtimes.items():
            self._release(record, name)
            self.file.manifest(note).unlink(missing_ok=True)
        for base, identity in record.bases.items():
            _revoke_base(base, identity, record.sid)
        self.file.profile(record.installation).remove(record.storage)
        self.file.remove()


def _ready(record, now):
    """Whether all that the record names for a runtime is what stands there now."""
    note = record.runtimes.get(now.path.name)
    if note is None or note.retiring is not None or not now.noted(note):
        return False
    return (record.phase == ACTIVE and record.storage is not None
            and PrivateCopy(now.path).present(note.tree) and access.identity(now.base) == record.bases[note.base])


def _place(record, name):
    """Where a recorded runtime is now: in its folder, or where retirement moved it. None once it is gone or remade."""
    note = record.runtimes[name]
    places = [record.home / 'runtime' / name, *([Path(note.retiring)] if note.retiring else [])]
    return next((place for place in places if access.Target(place, note.identity).stands()), None)


def _revoke_base(base, identity, sid):
    target = access.Target(Path(base), identity, interpreter=True)
    if target.stands():
        access.revoke(target, sid)


def _forget_level(home, runtime):
    with suppress(OSError, RuntimeError):  # Nothing can read the level of a runtime that cannot be identified.
        RuntimeLevel(home, runtime).discard()


def _read_if_there(path):
    try:
        return read_control_bytes(path, max_bytes=_MANIFEST_BYTES)
    except FileNotFoundError:
        return None


def _hold_unused(record, held):
    """Hold another folder's runtimes while their reader is taken back. Daecore supports one installation per account,
    so the folder used last gets the reader. A folder in use now keeps it."""
    for place in filter(None, [_place(record, name) for name in record.runtimes]):
        try:
            held.enter_context(runtime_use.RuntimeUsePin(place, exclusive=True, home=record.home))
        except OSError as error:  # One that cannot be held for another reason is not known to be in use.
            if held_by_another_program(error):
                raise OSError(f'Daecore in {record.home} is running and has the document reader; stop it first') from error
