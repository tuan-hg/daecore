"""The decoder profile's Windows objects and exact read/execute access entries."""
from __future__ import annotations

import ctypes
import os
import stat
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

from daecore.private_files import control_directory

# FILE_GENERIC_READ | FILE_GENERIC_EXECUTE, recorded verbatim in the receipt.
READ_EXECUTE = 0x1200A9


def profile_exists(name, sid):
    import winreg

    key = r'Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppContainer\Mappings'
    try:
        handle = winreg.OpenKey(winreg.HKEY_CURRENT_USER, key + '\\' + sid)
    except FileNotFoundError:
        return False
    with handle:
        try:
            actual = winreg.QueryValueEx(handle, 'Moniker')[0]
        except FileNotFoundError as error:
            raise OSError('decoder profile registration has no owner name') from error
    if not isinstance(actual, str) or actual.casefold() != name.casefold():
        raise OSError('decoder profile SID belongs to another profile')
    return True


def storage_folder(sid):
    get_path = ctypes.windll.userenv.GetAppContainerFolderPath
    get_path.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.LPWSTR)]
    get_path.restype = ctypes.c_long
    path = wintypes.LPWSTR()
    status = get_path(sid, ctypes.byref(path))
    if status:
        raise OSError(f'GetAppContainerFolderPath returned {status:#x}')
    try:
        return Path(path.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(ctypes.cast(path, ctypes.c_void_p))


def _target(path, *, linked=None):
    info = path.lstat()
    if (not info.st_ino or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or
            not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode) and info.st_nlink >= 1)):
        raise OSError(f'decoder access target is linked or not a regular file or directory: {path}')
    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        if linked is None:
            raise OSError(f'decoder access target is linked: {path}')
        linked.setdefault((info.st_dev, info.st_ino), set()).add(path)
    return info


def identity(path):
    info = _target(path)
    return [info.st_dev, info.st_ino]


def descendants(path, *, interpreter=False):
    """Account for every name before changing an inheritable permission on Windows."""
    linked = {} if interpreter else None

    def walk(folder):
        with os.scandir(folder) as entries:
            for entry in entries:
                child = Path(entry.path)
                info = _target(child, linked=linked)
                yield child
                if stat.S_ISDIR(info.st_mode):
                    yield from walk(child)

    if stat.S_ISDIR(_target(path).st_mode):
        yield from walk(path)
    if linked:
        from daecore.windows_processes import interpreter_aliases

        # A worker can be only partly installed. Every existing link must have
        # its original here, and the file's link count must leave no other name.
        aliases = interpreter_aliases(path)
        for file_id, names in linked.items():
            originals = {aliases.get(name, name) for name in names}
            if len(originals) != 1 or not originals <= names:
                raise OSError(f'unexpected decoder access link: {min(names)}')
            for name in names:
                info = name.lstat()
                if ((info.st_dev, info.st_ino) != file_id or info.st_nlink != len(names)
                        or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    raise OSError(f'unaccounted decoder access link: {name}')


@contextmanager
def _descriptor(path, expected):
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
                    raise OSError(f'decoder access target was replaced: {path}')
                descriptor = security.GetSecurityInfo(handle, security.SE_FILE_OBJECT, security.DACL_SECURITY_INFORMATION)
                acl = descriptor.GetSecurityDescriptorDacl()
                if acl is None:
                    raise OSError(f'decoder access target has an unrestricted DACL: {path}')
                yield handle, descriptor, acl
            finally:
                handle.Close()
        except pywintypes.error as exc:
            raise OSError(f'Windows refused decoder access on {path}: {exc}') from exc


def apply_entry(path, expected, sid_text, *, remove=False, fresh=False, interpreter=False):
    """Reconcile an inheritable read/execute entry on a private decoder or versioned base tree."""
    import ntsecuritycon as nt
    import win32security as security

    sid = security.ConvertStringSidToSid(sid_text)
    mask = READ_EXECUTE
    flags = nt.OBJECT_INHERIT_ACE | nt.CONTAINER_INHERIT_ACE
    with _descriptor(path, expected) as (handle, _, acl):
        matching = []
        for i in range(acl.GetAceCount()):
            header, rights, *rest = acl.GetAce(i)
            if rest[-1] != sid:
                continue
            if header != (security.ACCESS_ALLOWED_ACE_TYPE, flags) or rights != mask or fresh:
                raise OSError(f'decoder profile has an unexpected or pre-existing access entry on {path}')
            matching.append(i)
        if len(matching) > 1:
            raise OSError(f'duplicate decoder access entries on {path}')
        def propagated():
            complete = True
            for child in descendants(path, interpreter=interpreter):
                child_sd = security.GetNamedSecurityInfo(str(child), security.SE_FILE_OBJECT,
                                                         security.DACL_SECURITY_INFORMATION)
                child_acl = child_sd.GetSecurityDescriptorDacl()
                if child_acl is None:
                    raise OSError(f'unrestricted reader target: {child}')
                owned = [ace for i in range(child_acl.GetAceCount()) if (ace := child_acl.GetAce(i))[-1] == sid]
                if any(ace[0][0] != security.ACCESS_ALLOWED_ACE_TYPE
                       or not ace[0][1] & security.INHERITED_ACE or ace[1] != mask for ace in owned):
                    raise OSError(f'unexpected decoder access below grant: {child}')
                if fresh and owned:
                    raise OSError(f'pre-existing decoder access below grant: {child}')
                if bool(owned) != (not remove):
                    if not fresh and child_sd.GetSecurityDescriptorControl()[0] & security.SE_DACL_PROTECTED:
                        raise OSError(f'reader target has independent access permissions: {child}')
                    complete = False
            return complete

        complete = propagated()
        if fresh or (bool(matching) == (not remove) and complete):
            return
        if remove and matching:
            acl.DeleteAce(matching[0])
        elif not remove and not matching:
            acl.SetEntriesInAcl([dict(AccessPermissions=mask, AccessMode=security.GRANT_ACCESS, Inheritance=flags,
                                      Trustee=dict(TrusteeForm=security.TRUSTEE_IS_SID,
                                                   TrusteeType=security.TRUSTEE_IS_UNKNOWN, Identifier=sid))])
        security.SetSecurityInfo(handle, security.SE_FILE_OBJECT, security.DACL_SECURITY_INFORMATION,
                                 None, None, acl, None)
        if not propagated():
            raise OSError(f'Windows did not propagate decoder access on {path}')


def restrict_storage(path, expected, sid_text):
    """The profile owns AC. Remove its grant there and any explicit grants below it."""
    import win32security as security

    sid = security.ConvertStringSidToSid(sid_text)
    for _ in descendants(path):
        pass

    def restrict(item, item_id):
        with _descriptor(item, item_id) as (handle, _, acl):
            indices = []
            for i in range(acl.GetAceCount()):
                header, _, *trustee = acl.GetAce(i)
                if trustee[-1] != sid or header[0] == security.ACCESS_DENIED_ACE_TYPE:
                    continue
                if header[0] != security.ACCESS_ALLOWED_ACE_TYPE:
                    raise OSError(f'unknown decoder storage permission on {item}')
                indices.append(i)
            if indices:
                protect = item == path or any(acl.GetAce(i)[0][1] & security.INHERITED_ACE for i in indices)
                for i in reversed(indices):
                    acl.DeleteAce(i)
                flags = security.DACL_SECURITY_INFORMATION
                if protect:
                    flags |= security.PROTECTED_DACL_SECURITY_INFORMATION
                security.SetSecurityInfo(handle, security.SE_FILE_OBJECT, flags, None, None, acl, None)
                after = security.GetSecurityInfo(handle, security.SE_FILE_OBJECT,
                                                 security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
                if after is None or any(after.GetAce(i)[-1] == sid
                                        and after.GetAce(i)[0][0] != security.ACCESS_DENIED_ACE_TYPE
                                        for i in range(after.GetAceCount())):
                    raise OSError(f'decoder still has access to profile storage: {item}')
        if item.is_dir():
            for child in item.iterdir():
                restrict(child, identity(child))

    restrict(path, expected)


def restrict_registry(name, sid_text):
    """Let the profile only read its own registry storage. Preserve the owner's rights for repair and cleanup.

    The container's own access check ignores an entry that denies the container here: a decoder still wrote with
    one in place (measured on Windows 11, 2026-12-03). So the container's grants give way to a read-only one on the
    storage key, which no longer inherits from above, and its subkeys keep no grant of their own for it.
    """
    import winreg

    import ntsecuritycon as nt
    import pywintypes
    import win32security as security

    from daecore.document_extraction.registry_storage import profile_key

    if not profile_exists(name, sid_text):
        raise OSError('document reader profile has no registration')
    sid = security.ConvertStringSidToSid(sid_text)
    rights = winreg.KEY_READ | nt.WRITE_DAC
    read_only = ((security.ACCESS_ALLOWED_ACE_TYPE, nt.CONTAINER_INHERIT_ACE), winreg.KEY_READ)

    def restrict(key, top):
        sd = security.GetSecurityInfo(int(key), security.SE_REGISTRY_KEY, security.DACL_SECURITY_INFORMATION)
        acl = sd.GetSecurityDescriptorDacl()
        if acl is None:
            raise OSError('unrestricted document reader registry storage')
        entries = [acl.GetAce(i) for i in range(acl.GetAceCount())]
        mine = [(i, header, mask) for i, (header, mask, *rest) in enumerate(entries) if rest[-1] == sid]
        # Below the top only explicit entries count: inherited ones follow the top's read-only grant.
        wanted = [read_only] if top else []
        held = [(header, mask) for _, header, mask in mine if top or not header[1] & security.INHERITED_ACE]
        if held != wanted:
            for index, header, _ in reversed(mine):
                if top or not header[1] & security.INHERITED_ACE:
                    acl.DeleteAce(index)
            flags = security.DACL_SECURITY_INFORMATION
            if top:
                acl.AddAccessAllowedAceEx(security.ACL_REVISION_DS, nt.CONTAINER_INHERIT_ACE, winreg.KEY_READ, sid)
                flags |= security.PROTECTED_DACL_SECURITY_INFORMATION
            security.SetSecurityInfo(int(key), security.SE_REGISTRY_KEY, flags, None, None, acl, None)
        for index in range(winreg.QueryInfoKey(key)[0]):
            # Open the link object itself if one exists. Never follow a link into another profile.
            with winreg.OpenKey(key, winreg.EnumKey(key, index), 8, rights) as child:
                restrict(child, False)

    try:
        with profile_key(name, rights) as key:
            restrict(key, True)
    except pywintypes.error as exc:
        raise OSError(f'Windows refused decoder registry protection: {exc}') from exc
