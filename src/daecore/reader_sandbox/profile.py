"""The Windows container profile the document reader runs under, and the storage Windows gives every such profile."""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

from daecore.document_extraction import windows_launcher
from daecore.private_files import control_directory
from daecore.reader_sandbox import access

_MAPPINGS = r'Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppContainer\Mappings'


class ReaderProfile:
    """One installation's profile. Its name, and from that its SID, follow from the home's identity."""

    def __init__(self, name):
        self.name = name
        try:
            self.sid = windows_launcher.decoder_profile_sid(name)
        except (ImportError, AttributeError) as error:
            raise OSError('the selected core cannot manage Windows decoder profiles') from error

    def registered(self):
        import winreg

        try:
            handle = winreg.OpenKey(winreg.HKEY_CURRENT_USER, _MAPPINGS + '\\' + self.sid)
        except FileNotFoundError:
            return False
        with handle:
            try:
                actual = winreg.QueryValueEx(handle, 'Moniker')[0]
            except FileNotFoundError as error:
                raise OSError('decoder profile registration has no owner name') from error
        if not isinstance(actual, str) or actual.casefold() != self.name.casefold():
            raise OSError('decoder profile SID belongs to another profile')
        return True

    def create(self):
        windows_launcher.create_decoder_profile(self.name)

    def delete(self):
        windows_launcher.delete_decoder_profile(self.name)
        if self.registered():
            raise OSError('decoder profile removal is incomplete')

    def owns(self, storage):
        """Whether a path is the storage folder Windows makes for this profile."""
        return (storage.is_absolute() and '..' not in storage.parts and storage.name.casefold() == 'ac'
                and storage.parent.name.casefold() == self.name.casefold()
                and storage.parent.parent.name.casefold() == 'packages')

    @contextmanager
    def storage(self):
        """Hold the profile's storage folder where Windows keeps it, and yield what the record says of it."""
        folder = storage_folder(self.sid)
        if not self.owns(folder):
            raise OSError('unexpected decoder profile storage path')
        with control_directory(folder):
            yield {'path': str(folder), 'identity': access.identity(folder),
                   'profile_folder': access.identity(folder.parent)}

    def close_storage(self, storage):
        """Windows lets a profile use its own folder and registry key. Neither may carry anything between two readers."""
        restrict_folder(Path(storage['path']), storage['identity'], self.sid)
        restrict_registry(self.name, self.sid)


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


def restrict_folder(path, expected, sid_text):
    """The profile owns AC. Remove its grant there and any explicit grants below it."""
    import win32security as security

    sid = security.ConvertStringSidToSid(sid_text)
    for _ in access.descendants(path):
        pass
    _close_folder(path, expected, sid, top=True)


def _close_folder(path, expected, sid, *, top=False):
    with access.permissions(path, expected) as (handle, acl):
        _drop_grants(path, handle, acl, sid, top=top)
    if path.is_dir():
        for child in path.iterdir():
            _close_folder(child, access.identity(child), sid)


def _drop_grants(path, handle, acl, sid, *, top):
    import win32security as security

    grants = [(index, header) for index, header, _ in access.entries_of(acl, sid)
              if header[0] != security.ACCESS_DENIED_ACE_TYPE]
    if any(kind != security.ACCESS_ALLOWED_ACE_TYPE for _, (kind, _) in grants):
        raise OSError(f'unknown decoder storage permission on {path}')
    if not grants:
        return
    flags = security.DACL_SECURITY_INFORMATION
    if top or any(header[1] & security.INHERITED_ACE for _, header in grants):
        flags |= security.PROTECTED_DACL_SECURITY_INFORMATION
    for index, _ in reversed(grants):
        acl.DeleteAce(index)
    security.SetSecurityInfo(handle, security.SE_FILE_OBJECT, flags, None, None, acl, None)
    after = security.GetSecurityInfo(handle, security.SE_FILE_OBJECT,
                                     security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
    if after is None or any(header[0] != security.ACCESS_DENIED_ACE_TYPE
                            for _, header, _ in access.entries_of(after, sid)):
        raise OSError(f'decoder still has access to profile storage: {path}')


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

    sid = security.ConvertStringSidToSid(sid_text)
    try:
        with profile_key(name, winreg.KEY_READ | nt.WRITE_DAC) as key:
            _close_key(key, sid, top=True)
    except pywintypes.error as exc:
        raise OSError(f'Windows refused decoder registry protection: {exc}') from exc


def _close_key(key, sid, *, top=False):
    import winreg

    import ntsecuritycon as nt

    _limit_key(key, sid, top=top)
    for index in range(winreg.QueryInfoKey(key)[0]):
        # Open the link object itself if one exists. Never follow a link into another profile.
        with winreg.OpenKey(key, winreg.EnumKey(key, index), 8, winreg.KEY_READ | nt.WRITE_DAC) as child:
            _close_key(child, sid)


def _limit_key(key, sid, *, top):
    """Leave the storage key one read-only grant, and a key below it none of its own."""
    import winreg

    import ntsecuritycon as nt
    import win32security as security

    descriptor = security.GetSecurityInfo(int(key), security.SE_REGISTRY_KEY, security.DACL_SECURITY_INFORMATION)
    acl = descriptor.GetSecurityDescriptorDacl()
    if acl is None:
        raise OSError('unrestricted document reader registry storage')
    # Below the top only explicit entries count: inherited ones follow the top's read-only grant.
    held = [(index, header, rights) for index, header, rights in access.entries_of(acl, sid)
            if top or not header[1] & security.INHERITED_ACE]
    wanted = [((security.ACCESS_ALLOWED_ACE_TYPE, nt.CONTAINER_INHERIT_ACE), winreg.KEY_READ)] if top else []
    if [entry[1:] for entry in held] == wanted:
        return
    for index, _, _ in reversed(held):
        acl.DeleteAce(index)
    flags = security.DACL_SECURITY_INFORMATION
    if top:
        acl.AddAccessAllowedAceEx(security.ACL_REVISION_DS, nt.CONTAINER_INHERIT_ACE, winreg.KEY_READ, sid)
        flags |= security.PROTECTED_DACL_SECURITY_INFORMATION
    security.SetSecurityInfo(int(key), security.SE_REGISTRY_KEY, flags, None, None, acl, None)
