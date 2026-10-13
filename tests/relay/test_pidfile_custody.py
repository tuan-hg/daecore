"""Both the package and standalone relay require custody before trusting a pin."""
import json
import os
from pathlib import Path

import pytest

from daecore.daemon.pidfile import write_pidfile
from daecore.private_files import create_private_directory
from daecore.relay_support import identity
from tests.relay._attachment_support import current_pidfile_document
from tests.relay._support import load_relay


@pytest.fixture(params=['package', 'standalone'])
def reader(request):
    return identity if request.param == 'package' else load_relay()


@pytest.mark.parametrize('damage', ['hardlink', 'directory_alias', 'file_write', 'directory_write', 'oversized', 'deep_json'])
def test_identity_refuses_unsafe_files_without_changing_them(tmp_path, reader, damage):
    home = tmp_path / 'home'
    create_private_directory(home)
    path = home / 'daemon.pid'
    write_pidfile(path, json.loads(current_pidfile_document()))
    assert reader.read_pidfile_record(path) is not None
    if damage == 'hardlink':
        os.link(path, tmp_path / 'alias')
    elif damage == 'directory_alias':
        home.rename(tmp_path / 'actual')
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(str(tmp_path / 'actual'), str(home))
        else:
            home.symlink_to(tmp_path / 'actual', target_is_directory=True)
    elif damage in {'file_write', 'directory_write'}:
        selected = path if damage == 'file_write' else home
        if os.name == 'nt':
            import ntsecuritycon
            import win32security

            sd = win32security.GetFileSecurity(str(selected), win32security.DACL_SECURITY_INFORMATION)
            acl = sd.GetSecurityDescriptorDacl()
            acl.AddAccessAllowedAceEx(win32security.ACL_REVISION, 0, ntsecuritycon.FILE_GENERIC_WRITE,
                                      win32security.ConvertStringSidToSid('S-1-1-0'))
            win32security.SetNamedSecurityInfo(str(selected), win32security.SE_FILE_OBJECT,
                win32security.DACL_SECURITY_INFORMATION, None, None, acl, None)
        else:
            selected.chmod(0o777 if selected == home else 0o666)
    elif damage == 'oversized':
        path.write_bytes(b' ' * (128 * 1024 + 1))
    else:
        path.write_bytes(b'[' * 5000 + b']' * 5000)
    before = path.read_bytes()
    assert reader.read_pidfile_record(path) is None
    assert path.read_bytes() == before


@pytest.mark.skipif(os.name != 'nt', reason='Windows sandbox principal and DACLs')
@pytest.mark.parametrize('write_grant', [False, True])
def test_read_only_sandbox_is_not_promoted_to_a_trusted_writer(tmp_path, monkeypatch, reader, write_grant):
    import ctypes
    import winreg

    import win32api
    import win32security

    home = tmp_path / 'home'
    create_private_directory(home)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    try:
        publisher_sid = win32security.ConvertSidToStringSid(win32security.GetTokenInformation(token, win32security.TokenUser)[0])
    finally:
        token.Close()
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
        rf'SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList\{publisher_sid}') as record:
        profile, _kind = winreg.QueryValueEx(record, 'ProfileImagePath')
    monkeypatch.setattr(Path, 'home', classmethod(lambda _cls: Path(os.path.expandvars(profile))))
    sid = 'S-1-5-21-111-222-333-1005'
    # Substitute only the OS token user; registry lookup and file ACLs stay real.
    sid_data = ctypes.create_string_buffer(bytes(win32security.ConvertStringSidToSid(sid)))
    load_library = ctypes.WinDLL
    security = load_library('advapi32', use_last_error=True)

    def token_information(token, kind, buffer, length, size):
        security.GetTokenInformation.argtypes = token_information.argtypes
        security.GetTokenInformation.restype = token_information.restype
        result = security.GetTokenInformation(token, kind, buffer, length, size)
        if result and kind == 1:
            ctypes.c_void_p.from_buffer(buffer).value = ctypes.addressof(sid_data)
        return result

    class ReaderSecurity:
        GetTokenInformation = staticmethod(token_information)

        def __getattr__(self, name):
            return getattr(security, name)

    monkeypatch.setattr(ctypes, 'WinDLL', lambda name, **kwargs:
        ReaderSecurity() if name == 'advapi32' else load_library(name, **kwargs))
    path = home / 'daemon.pid'
    write_pidfile(path, json.loads(current_pidfile_document()), readers=(sid,))
    if write_grant:
        import ntsecuritycon
        import win32security

        acl = win32security.GetFileSecurity(str(path), win32security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
        acl.AddAccessAllowedAceEx(win32security.ACL_REVISION, 0, ntsecuritycon.FILE_GENERIC_WRITE,
                                  win32security.ConvertStringSidToSid(sid))
        win32security.SetNamedSecurityInfo(str(path), win32security.SE_FILE_OBJECT,
            win32security.DACL_SECURITY_INFORMATION, None, None, acl, None)
    assert (reader.read_pidfile_record(path) is not None) is (not write_grant)


@pytest.mark.skipif(os.name != 'nt', reason='Windows directory sharing')
def test_traverse_only_parent_handle_blocks_namespace_replacement(tmp_path):
    import _winapi

    parent = tmp_path / 'parent'
    parent.mkdir()
    handle = _winapi.CreateFile(str(parent), 0x20, 3, 0, 3, 0x02200000, 0)
    try:
        with pytest.raises(OSError) as caught:
            parent.rename(tmp_path / 'moved')
        assert caught.value.winerror == 32
    finally:
        _winapi.CloseHandle(handle)


@pytest.mark.skipif(os.name != 'nt', reason='Windows inherit-only ACE semantics')
@pytest.mark.parametrize('inherit_only', [True, False])
def test_parent_inherit_only_grant_is_not_effective_access(tmp_path, reader, inherit_only):
    import ntsecuritycon
    import win32security

    home = tmp_path / 'home'
    create_private_directory(home)
    path = home / 'daemon.pid'
    record = json.loads(current_pidfile_document())
    write_pidfile(path, record)
    acl = win32security.GetFileSecurity(str(home), win32security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
    flags = ntsecuritycon.OBJECT_INHERIT_ACE | (ntsecuritycon.INHERIT_ONLY_ACE if inherit_only else 0)
    acl.AddAccessAllowedAceEx(win32security.ACL_REVISION, flags, ntsecuritycon.FILE_GENERIC_WRITE,
                              win32security.ConvertStringSidToSid('S-1-5-21-111-222-333-1005'))
    win32security.SetNamedSecurityInfo(str(home), win32security.SE_FILE_OBJECT,
        win32security.DACL_SECURITY_INFORMATION, None, None, acl, None)
    before = path.read_bytes()
    if inherit_only:
        write_pidfile(path, record)
        assert reader.read_pidfile_record(path) is not None
    else:
        with pytest.raises(OSError, match='untrusted write access'):
            write_pidfile(path, record)
        assert reader.read_pidfile_record(path) is None
    assert path.read_bytes() == before
