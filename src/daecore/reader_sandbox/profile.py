"""The Windows container profile the document reader runs under, and the storage Windows gives every such profile."""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

from daecore import file_probe
from daecore.document_extraction import windows_launcher
from daecore.private_files import control_directory
from daecore.reader_sandbox import access
from daecore.tree_copy import remove_control_tree

_MAPPINGS = r'Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppContainer\Mappings'


class ReaderProfile:
    """One installation's profile. Its name, and from that its SID, follow from the home's identity."""

    def __init__(self, name):
        self.name = name
        try:
            self.sid = windows_launcher.decoder_profile_sid(name)
        except (ImportError, AttributeError) as error:
            raise OSError('the installed core cannot set up a sandbox for the document reader') from error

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
                raise OSError('Windows lists the document reader\'s sandbox without a name') from error
        if not isinstance(actual, str) or actual.casefold() != self.name.casefold():
            raise OSError('Windows lists the document reader\'s sandbox under another name')
        return True

    def ensure(self):
        """Have Windows register the profile, or make again the folder and the registry key it has lost."""
        listed = self.registered()
        folder = storage_folder(self.sid).parent if listed else _usual_folder(self.name)
        if not (listed and self._has_storage(folder)):
            _refuse_link(folder)
            windows_launcher.create_decoder_profile(self.name)

    def remove(self, recorded):
        """Delete the profile with its files. A folder that Windows no longer lists goes only when it is the recorded one."""
        if self.registered():
            _refuse_link(storage_folder(self.sid).parent)
            windows_launcher.delete_decoder_profile(self.name)
            if self.registered():
                raise OSError('Windows did not delete the document reader\'s sandbox')
        if recorded is None:
            return
        folder = access.Target(Path(recorded['path']).parent, recorded['profile_folder'])
        if folder.stands():
            with control_directory(folder.path.parent):
                remove_control_tree(folder.path)

    def _has_storage(self, folder):
        import winreg

        from daecore.document_extraction.registry_storage import profile_key

        try:
            profile_key(self.name, winreg.KEY_READ).Close()
        except FileNotFoundError:
            return False
        return file_probe.path_is_dir(folder / 'AC', follow_symlinks=False)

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
            raise OSError('Windows names a storage folder that is not the document reader\'s')
        with control_directory(folder):
            yield {'path': str(folder), 'identity': access.identity(folder),
                   'profile_folder': access.identity(folder.parent)}

    def close_storage(self, storage):
        """Windows lets a profile use its own folder and registry key. Neither may carry anything between two readers."""
        restrict_folder(Path(storage['path']), storage['identity'], self.sid)
        restrict_registry(self.name, self.sid)


def _refuse_link(folder):
    """Windows empties a profile's folder when it makes or deletes the profile. Where a link stands in its place, it
    empties the folder behind the link."""
    if file_probe.path_is_symlink(folder) or file_probe.path_is_junction(folder):
        raise OSError(f'a link stands where Windows keeps the document reader\'s files; delete the link: {folder}')


def _usual_folder(name):
    """Where Windows will keep the files of a profile it does not list yet. ``USERPROFILE`` can name another account
    folder than Windows uses, so this asks for the account's own."""
    import win32api
    import win32security

    get_folder = ctypes.windll.userenv.GetUserProfileDirectoryW
    get_folder.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    path, size = ctypes.create_unicode_buffer(1 << 15), wintypes.DWORD(1 << 15)
    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    try:
        if not get_folder(int(token), path, ctypes.byref(size)):
            raise OSError('Windows does not name the folder of this account')
    finally:
        token.Close()
    return Path(path.value) / 'AppData' / 'Local' / 'Packages' / name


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
    _drop_grants(path, expected, sid, top)
    if path.is_dir():
        for child in path.iterdir():
            _close_folder(child, access.identity(child), sid)


def _drop_grants(path, expected, sid, top):
    import win32security as security

    with access.permissions(path, expected) as (handle, acl):
        grants = _grants(acl, sid)
        if any(kind != security.ACCESS_ALLOWED_ACE_TYPE for _, kind, _ in grants):
            raise OSError(f'the document reader has an unknown kind of access to its storage: {path}')
        if not grants:
            return
        # What it had from the folder above must not come back.
        detach = top or any(flags & security.INHERITED_ACE for _, _, flags in grants)
        for index, _, _ in reversed(grants):
            acl.DeleteAce(index)
        security.SetSecurityInfo(handle, security.SE_FILE_OBJECT, security.DACL_SECURITY_INFORMATION
                                 | (security.PROTECTED_DACL_SECURITY_INFORMATION if detach else 0), None, None, acl, None)
        after = security.GetSecurityInfo(handle, security.SE_FILE_OBJECT,
                                         security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
        if after is None or _grants(after, sid):
            raise OSError(f'the document reader still has access to its storage: {path}')


def _grants(acl, sid):
    """Each entry that gives the profile something: its position, type and flags."""
    import win32security as security

    return [(index, kind, flags) for index, (kind, flags), _ in access.entries_of(acl, sid)
            if kind != security.ACCESS_DENIED_ACE_TYPE]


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
        raise OSError(f'Windows refused to close the registry to the document reader: {exc}') from exc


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
