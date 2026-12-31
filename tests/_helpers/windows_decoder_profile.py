"""Scratch AppContainer profiles. A locked receipt precedes any external change."""
from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import sys
import uuid
import winreg
from contextlib import ExitStack, contextmanager
from ctypes import wintypes
from pathlib import Path

import win32event
import win32security

from daecore.document_extraction import windows_launcher
from daecore.held_lock import hold_file_lock, lock_is_held

MAPPINGS = r'Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppContainer\Mappings'
GRANTS = ('python', 'site', 'program')


class ProfilePool:
    def __init__(self, base):
        self.base = Path(base).resolve(strict=True)
        scope = hashlib.sha256(os.fsencode(str(self.base).casefold())).hexdigest()[:12]
        self.prefix = f'DaecoreTest.{scope}.'
        self.receipts = self.base.parent / ('.' + self.base.name + '-decoder-profiles')
        self.receipts.mkdir(exist_ok=True)

    @contextmanager
    def serial(self):
        mutex = win32event.CreateMutex(None, False, 'Local\\' + self.prefix + 'cleanup')
        try:
            status = win32event.WaitForSingleObject(mutex, 30000)
            if status not in (win32event.WAIT_OBJECT_0, win32event.WAIT_ABANDONED):
                raise TimeoutError('another decoder profile cleanup is still running')
            try:
                yield
            finally:
                win32event.ReleaseMutex(mutex)
        finally:
            mutex.Close()

    def profiles(self):
        names = set()
        try:
            mapping = winreg.OpenKey(winreg.HKEY_CURRENT_USER, MAPPINGS)
        except FileNotFoundError:
            return names
        with mapping:
            for index in range(winreg.QueryInfoKey(mapping)[0]):
                try:
                    with winreg.OpenKey(mapping, winreg.EnumKey(mapping, index)) as key:
                        name = winreg.QueryValueEx(key, 'Moniker')[0].lower()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    if exc.winerror == 259:  # Concurrent deletion of another scope's last entry.
                        break
                    if exc.winerror == 1018:  # Concurrent deletion of this entry, which was already open here.
                        continue
                    raise
                if self.owns(name):
                    names.add(name)
        return names

    def owns(self, name):
        return re.fullmatch(re.escape(self.prefix) + '[0-9a-f]{32}', name, re.IGNORECASE) is not None

    def cleanup(self, name):
        assert self.owns(name)
        sid = windows_launcher.decoder_profile_sid(name)
        for folder in GRANTS:
            root = self.base / name / folder
            if root.resolve() != root:
                raise ValueError(f'redirected scratch grant: {root}')
            if root.is_dir():
                # Inherited entries normally disappear with the explicit entry on the
                # root. Reconcile a cleanup interrupted during propagation as well.
                for directory, folders, files in root.walk(follow_symlinks=False):
                    for path in (directory, *(directory / part for part in folders + files)):
                        if path.is_symlink() or path.is_junction():
                            raise ValueError(f'redirected scratch grant: {path}')
                        if has_entry(path, sid):
                            change_entry(path, '/remove:g', '*' + sid)
                            assert not has_entry(path, sid)
        if name.lower() in self.profiles():
            try:
                storage = profile_storage(sid)
            finally:
                windows_launcher.delete_decoder_profile(name)
            assert name.lower() not in self.profiles()
            assert storage.parent.name.lower() == name.lower() and not storage.parent.exists()

    def sweep(self):
        with self.serial():
            names = self.profiles() | {p.name.lower() for p in self.receipts.iterdir() if self.owns(p.name)}
            for name in names:
                receipt = self.receipts / name
                if receipt.exists() and lock_is_held(receipt):
                    continue
                self.cleanup(name)
                receipt.unlink(missing_ok=True)

    @contextmanager
    def profile(self):
        self.sweep()
        name = self.prefix + uuid.uuid4().hex
        receipt = self.receipts / name
        with ExitStack() as custody:
            with self.serial():
                assert name.lower() not in self.profiles()
                lease = custody.enter_context(receipt.open('x+b'))
                custody.enter_context(hold_file_lock(lease))
                try:
                    windows_launcher.create_decoder_profile(name)
                except OSError:
                    # A refused create (including a name collision) gives us no profile to delete.
                    custody.close()
                    receipt.unlink()
                    raise
            try:
                sid = windows_launcher.decoder_profile_sid(name)
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, MAPPINGS + '\\' + sid) as key:
                    assert winreg.QueryValueEx(key, 'Moniker')[0].lower() == name.lower()
                (self.base / name).mkdir()
                yield name
            finally:
                with self.serial():
                    try:
                        self.cleanup(name)
                    finally:
                        custody.close()
                    receipt.unlink()


def change_entry(folder, *args):
    subprocess.run([Path(os.environ['SystemRoot']) / 'System32' / 'icacls.exe', folder, *args],
                   check=True, capture_output=True, timeout=60)


def has_entry(folder, sid):
    sd = win32security.GetNamedSecurityInfo(str(folder), win32security.SE_FILE_OBJECT,
                                           win32security.DACL_SECURITY_INFORMATION)
    acl = sd.GetSecurityDescriptorDacl()
    return any(win32security.ConvertSidToStringSid(acl.GetAce(i)[-1]) == sid for i in range(acl.GetAceCount()))


def profile_storage(sid):
    # The OS profile exists independently of pytest's isolated LOCALAPPDATA.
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


def grant(pool, name, folder):
    assert pool.owns(name) and folder in GRANTS
    root = pool.base / name / folder
    assert root.resolve(strict=True) == root
    sid = windows_launcher.decoder_profile_sid(name)
    change_entry(root, '/grant', f'*{sid}:(OI)(CI)(RX)')
    assert has_entry(root, sid)


if __name__ == '__main__':
    # A real crash drops the receipt lock while both the profile and its access entry still exist.
    pool = ProfilePool(sys.argv[1])
    with pool.profile() as name:
        (pool.base / name / 'program').mkdir()
        grant(pool, name, 'program')
        print(name, flush=True)
        os._exit(0)
