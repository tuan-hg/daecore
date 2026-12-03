"""The Windows profile's registry storage. The contained check opens its own OS-provided key."""
from __future__ import annotations

import ctypes
import winreg
from contextlib import contextmanager
from ctypes import wintypes


def profile_key(name, access):
    if not name or any(c in name for c in ('\\', '/', '\0')):
        raise ValueError('invalid document reader profile name')
    storage = r'Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppContainer\Storage'
    return winreg.OpenKey(winreg.HKEY_CURRENT_USER, storage + '\\' + name, 8, access)  # REG_OPTION_OPEN_LINK


@contextmanager
def own_key(access):
    key = wintypes.HANDLE()
    status = ctypes.windll.userenv.GetAppContainerRegistryLocation(access, ctypes.byref(key))
    if status:
        if status & 0xffff0000 == 0x80070000:
            raise ctypes.WinError(status & 0xffff)
        raise OSError(f'GetAppContainerRegistryLocation returned {status:#x}')
    try:
        yield key.value
    finally:
        winreg.CloseKey(key.value)


def write_canary(name, nonce):
    # The plain control addresses this profile explicitly. The confined attempt uses its actual token.
    with (profile_key(name, winreg.KEY_SET_VALUE) if name else own_key(winreg.KEY_SET_VALUE)) as key:
        winreg.SetValueEx(key, nonce, 0, winreg.REG_SZ, nonce)


def take_canary(name, nonce):
    with profile_key(name, winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE) as key:
        try:
            value = winreg.QueryValueEx(key, nonce)
        except FileNotFoundError:
            return False
        if value != (nonce, winreg.REG_SZ):
            raise OSError('unexpected document reader registry canary')
        winreg.DeleteValue(key, nonce)
        return True
