"""Credential staging starts private even below a permissive Windows parent."""
from __future__ import annotations

import os

import pytest

from daecore.private_files import open_private, restrict_owned_directory


@pytest.mark.skipif(os.name != 'nt', reason='Windows DACL boundary')
def test_empty_staging_has_private_dacl_before_any_secret_is_written(tmp_path):
    import ntsecuritycon
    import win32security

    directory = tmp_path / 'broad'
    directory.mkdir()
    sd = win32security.GetFileSecurity(str(directory), win32security.DACL_SECURITY_INFORMATION)
    dacl = sd.GetSecurityDescriptorDacl()
    dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION,
                              ntsecuritycon.OBJECT_INHERIT_ACE | ntsecuritycon.CONTAINER_INHERIT_ACE,
                              ntsecuritycon.FILE_GENERIC_READ,
                              win32security.ConvertStringSidToSid('S-1-1-0'))
    win32security.SetNamedSecurityInfo(str(directory), win32security.SE_FILE_OBJECT,
                                     win32security.DACL_SECURITY_INFORMATION, None, None, dacl, None)
    path = directory / 'secret'
    fd = open_private(path)
    try:
        sd = win32security.GetFileSecurity(str(path), win32security.DACL_SECURITY_INFORMATION)
        dacl = sd.GetSecurityDescriptorDacl()
        sids = {win32security.ConvertSidToStringSid(dacl.GetAce(i)[2]) for i in range(dacl.GetAceCount())}
        assert 'S-1-1-0' not in sids
        os.write(fd, b'private')
    finally:
        os.close(fd)
    assert path.read_bytes() == b'private'
    with pytest.raises(FileExistsError):
        open_private(path)
    assert path.read_bytes() == b'private'
    restrict_owned_directory(directory)
    sd = win32security.GetFileSecurity(str(directory), win32security.DACL_SECURITY_INFORMATION)
    assert all(win32security.ConvertSidToStringSid(sd.GetSecurityDescriptorDacl().GetAce(i)[2]) != 'S-1-1-0'
               for i in range(sd.GetSecurityDescriptorDacl().GetAceCount()))


@pytest.mark.skipif(os.name != 'nt', reason='Windows DACL boundary')
def test_pidfile_publication_retains_declared_reader_through_transition(tmp_path):
    import win32security

    from daecore.daemon.pidfile import running_record, transition_state, write_pidfile
    from daecore.daemon.tls import generate_identity
    from daecore.security.posture import publication_readers

    # A synthetic explicit trust choice; no machine group or live ACL is changed.
    readers = publication_readers(trusted_principals=('S-1-5-11',))
    certificate, _key = generate_identity()
    path = tmp_path / 'daemon.pid'
    record = running_record(pid=os.getpid(), host='127.0.0.1', port=17424, started_at=1,
                            tool_timeout_sec=30, version='test', runtime_fingerprint='test',
                            python_executable='test', config='test', attach_token='private',
                            tls_certificate=certificate)
    write_pidfile(path, record, readers=readers)
    transition_state(path, 'draining', pid=os.getpid(), readers=readers)
    sd = win32security.GetFileSecurity(str(path), win32security.DACL_SECURITY_INFORMATION)
    dacl = sd.GetSecurityDescriptorDacl()
    sids = {win32security.ConvertSidToStringSid(dacl.GetAce(i)[2]) for i in range(dacl.GetAceCount())}
    assert 'S-1-5-11' in sids and 'S-1-1-0' not in sids


@pytest.mark.skipif(os.name != 'nt', reason='Windows DACL boundary')
def test_untrusted_writer_on_credential_parent_refuses_before_publication(tmp_path):
    import ntsecuritycon
    import win32security

    from daecore.daemon.pidfile import write_pidfile

    directory = tmp_path / 'writable'
    directory.mkdir()
    sd = win32security.GetFileSecurity(str(directory), win32security.DACL_SECURITY_INFORMATION)
    dacl = sd.GetSecurityDescriptorDacl()
    dacl.AddAccessAllowedAce(win32security.ACL_REVISION, ntsecuritycon.FILE_GENERIC_WRITE,
                             win32security.ConvertStringSidToSid('S-1-1-0'))
    win32security.SetNamedSecurityInfo(str(directory), win32security.SE_FILE_OBJECT,
                                     win32security.DACL_SECURITY_INFORMATION, None, None, dacl, None)
    with pytest.raises(OSError, match='untrusted write access'):
        write_pidfile(directory / 'daemon.pid', {'attach_token': 'private'})
    assert not (directory / 'daemon.pid').exists()


@pytest.mark.skipif(os.name != 'nt', reason='Windows DACL boundary')
@pytest.mark.parametrize('grant', ['read', 'write', 'delete_child'])
def test_declared_credential_reader_has_no_parent_writer_authority(tmp_path, grant):
    import ntsecuritycon
    import win32security

    from daecore.daemon.pidfile import write_pidfile

    sid = 'S-1-5-21-111-222-333-1005'
    directory = tmp_path / 'home'
    directory.mkdir()
    path = directory / 'daemon.pid'
    write_pidfile(path, {'value': 'original'}, readers=(sid,))
    before = path.read_bytes()
    mask = {'read': ntsecuritycon.FILE_GENERIC_READ, 'write': ntsecuritycon.FILE_GENERIC_WRITE,
            'delete_child': ntsecuritycon.FILE_DELETE_CHILD}[grant]
    acl = win32security.GetFileSecurity(str(directory), win32security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
    acl.AddAccessAllowedAceEx(win32security.ACL_REVISION, 0, mask, win32security.ConvertStringSidToSid(sid))
    win32security.SetNamedSecurityInfo(str(directory), win32security.SE_FILE_OBJECT,
        win32security.DACL_SECURITY_INFORMATION, None, None, acl, None)
    if grant == 'read':
        write_pidfile(path, {'value': 'replacement'}, readers=(sid,))
        assert path.read_bytes() != before
    else:
        with pytest.raises(OSError, match='untrusted write access'):
            write_pidfile(path, {'value': 'replacement'}, readers=(sid,))
        assert path.read_bytes() == before
