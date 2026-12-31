"""The read/execute entry that lets the sandboxed document reader open a folder Daecore prepared for it."""
from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore.private_files import control_directory

# FILE_GENERIC_READ | FILE_GENERIC_EXECUTE, recorded verbatim in the receipt.
READ_EXECUTE = 0x1200A9


@dataclass(frozen=True)
class Target:
    """A folder the reader may open: its private copy, or the versioned base interpreter."""

    path: Path
    identity: list[int]
    interpreter: bool = False

    def stands(self):
        """Whether the folder is still there, and not another one or a link in its place."""
        try:
            info = self.path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return False
        return _real(info) and [info.st_dev, info.st_ino] == self.identity


def _real(info):
    """A folder or a file itself, and not a link to one."""
    if not info.st_ino or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    return stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)


def _details(path, *, linked=None):
    info = path.lstat()
    if not _real(info):
        raise OSError(f'the document reader needs a real file or folder here, not a link: {path}')
    if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
        if linked is None:
            raise OSError(f'Daecore does not change the permissions of a file with a second name, a hard link: {path}')
        linked.setdefault((info.st_dev, info.st_ino), set()).add(path)
    return info


def identity(path):
    info = _details(path)
    return [info.st_dev, info.st_ino]


def standing(path):
    """The identity of what is at a path, or None when nothing is. A link there is refused."""
    try:
        return identity(path)
    except FileNotFoundError:
        return None


def descendants(path, *, interpreter=False):
    """Account for every name before changing an inheritable permission on Windows."""
    linked = {} if interpreter else None

    def walk(folder):
        with os.scandir(folder) as entries:
            for entry in entries:
                child = Path(entry.path)
                info = _details(child, linked=linked)
                yield child
                if stat.S_ISDIR(info.st_mode):
                    yield from walk(child)

    if stat.S_ISDIR(_details(path).st_mode):
        yield from walk(path)
    if linked:
        _account_for_links(path, linked)


def _account_for_links(path, linked):
    """A worker can be only partly installed. Every existing link must have its original here, and the file's link
    count must leave no other name."""
    from daecore.windows_processes import interpreter_aliases

    aliases = interpreter_aliases(path)
    for file_id, names in linked.items():
        originals = {aliases.get(name, name) for name in names}
        if len(originals) != 1 or not originals <= names:
            raise OSError(f'Daecore does not change the permissions of a file with a second name, a hard link: {min(names)}')
        for name in names:
            info = name.lstat()
            if not _real(info) or (info.st_dev, info.st_ino, info.st_nlink) != (*file_id, len(names)):
                raise OSError(f'Daecore does not change the permissions of a file with a second name, a hard link: {name}')


@contextmanager
def permissions(path, expected):
    """Hold one file or folder, still the expected one, and yield its handle and list of access entries."""
    import ntsecuritycon as nt
    import pywintypes
    import win32con
    import win32file
    import win32security as security

    with control_directory(path.parent):
        try:
            handle = win32file.CreateFile(
                str(path), nt.FILE_GENERIC_READ | nt.WRITE_DAC,
                win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE, None, win32con.OPEN_EXISTING,
                win32file.FILE_FLAG_OPEN_REPARSE_POINT | win32file.FILE_FLAG_BACKUP_SEMANTICS, None)
            try:
                if identity(path) != expected:
                    raise OSError(f'this was replaced while Daecore set up the document reader: {path}')
                descriptor = security.GetSecurityInfo(handle, security.SE_FILE_OBJECT, security.DACL_SECURITY_INFORMATION)
                acl = descriptor.GetSecurityDescriptorDacl()
                if acl is None:
                    raise OSError(f'every account may change this, so the document reader may not open it: {path}')
                yield handle, acl
            finally:
                handle.Close()
        except pywintypes.error as exc:
            raise OSError(f'Windows refused to change the document reader\'s access to {path}: {exc}') from exc


def entries_of(acl, sid):
    """Each access entry for one account: its position, its type and flags, and its rights."""
    listed = (acl.GetAce(index) for index in range(acl.GetAceCount()))
    return [(index, header, rights) for index, (header, rights, *rest) in enumerate(listed) if rest[-1] == sid]


def grant(target, sid_text):
    """Let the profile read and run everything in a folder. An entry that is already there stays."""
    _reconcile(target, sid_text, granted=True)


def revoke(target, sid_text):
    """Take the profile's entry off a folder, if it has one."""
    _reconcile(target, sid_text, granted=False)


def check(target, sid_text):
    """Refuse a folder that cannot take the entry, before anything names or changes it."""
    import win32security as security

    sid = security.ConvertStringSidToSid(sid_text)
    with permissions(target.path, target.identity) as (_, acl):
        _own_entry(target.path, acl, sid)
        _follows(target, sid, True)


def _reconcile(target, sid_text, *, granted):
    import win32security as security

    sid = security.ConvertStringSidToSid(sid_text)
    with permissions(target.path, target.identity) as (handle, acl):
        index = _own_entry(target.path, acl, sid)
        # Look below before any change, so a name that cannot follow is refused first.
        complete, held = _follows(target, sid, granted), index is not None
        if held != granted:
            _add_entry(acl, sid) if granted else acl.DeleteAce(index)
        elif complete:
            return
        security.SetSecurityInfo(handle, security.SE_FILE_OBJECT, security.DACL_SECURITY_INFORMATION,
                                 None, None, acl, None)
        if not _follows(target, sid, granted):
            raise OSError(f'Windows did not pass the document reader\'s access on below {target.path}')


def _add_entry(acl, sid):
    import win32security as security

    acl.SetEntriesInAcl([dict(AccessPermissions=READ_EXECUTE, AccessMode=security.GRANT_ACCESS,
                              Inheritance=_inheritable(),
                              Trustee=dict(TrusteeForm=security.TRUSTEE_IS_SID,
                                           TrusteeType=security.TRUSTEE_IS_UNKNOWN, Identifier=sid))])


def _inheritable():
    import ntsecuritycon as nt

    return nt.OBJECT_INHERIT_ACE | nt.CONTAINER_INHERIT_ACE


def _own_entry(path, acl, sid):
    """The position of the one entry Daecore makes on a folder, or None. Any other entry for the profile is refused."""
    import win32security as security

    entries = entries_of(acl, sid)
    made = (security.ACCESS_ALLOWED_ACE_TYPE, _inheritable()), READ_EXECUTE
    if any(entry[1:] != made for entry in entries):
        raise OSError(f'the document reader has another access entry here than Daecore gives it: {path}')
    if len(entries) > 1:
        raise OSError(f'the document reader has two access entries here: {path}')
    return entries[0][0] if entries else None


def _follows(target, sid, granted):
    """Whether everything below the folder has the entry, or has none, as the folder is to be."""
    complete = True
    for child in descendants(target.path, interpreter=target.interpreter):
        held, protected = _inherited(child, sid)
        if held != granted:
            if protected:
                raise OSError(f'this does not take the permissions of its folder, so the document reader cannot open it: {child}')
            complete = False
    return complete


def _inherited(child, sid):
    """Whether a name takes the profile's entry from above, and whether it refuses entries from above."""
    import win32security as security

    descriptor = security.GetNamedSecurityInfo(str(child), security.SE_FILE_OBJECT, security.DACL_SECURITY_INFORMATION)
    acl = descriptor.GetSecurityDescriptorDacl()
    if acl is None:
        raise OSError(f'every account may change this, so the document reader may not open it: {child}')
    entries = entries_of(acl, sid)
    taken = security.ACCESS_ALLOWED_ACE_TYPE, True, READ_EXECUTE
    if any((kind, bool(flags & security.INHERITED_ACE), rights) != taken for _, (kind, flags), rights in entries):
        raise OSError(f'the document reader has another access entry here than Daecore gives it: {child}')
    return bool(entries), bool(descriptor.GetSecurityDescriptorControl()[0] & security.SE_DACL_PROTECTED)
