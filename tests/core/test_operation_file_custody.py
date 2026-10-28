"""Work publication and reuse retain their selected filesystem authority."""
import hashlib
import os
import tracemalloc
from pathlib import Path

import pytest

from daecore.operation_files import PreimageChanged, WorkArea, replace_file, require_preimage
from daecore.private_files import control_descriptor


@pytest.mark.parametrize('overwrite', [False, True])
def test_both_publication_modes_refuse_a_redirected_destination_parent(tmp_path, overwrite):
    outside, alias = tmp_path / 'outside', tmp_path / 'alias'
    outside.mkdir()
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(outside), str(alias))
    else:
        alias.symlink_to(outside, target_is_directory=True)
    area = WorkArea(tmp_path / 'home')
    with pytest.raises(OSError):
        area.publish_bytes(alias / 'published', b'private bytes', overwrite=overwrite)
    assert list(outside.iterdir()) == []


def test_existing_external_group_refuses_a_root_with_untrusted_write_access(tmp_path):
    home = tmp_path / 'home'
    area = WorkArea(home, root=tmp_path / WorkArea._publication_name(home))
    with area.allocate('snapshot', state='retained', reason='retained recovery copy') as group:
        group.payload.write_bytes(b'approved recovery bytes')
    with area.open(group.path) as reopened:
        assert reopened.payload.read_bytes() == b'approved recovery bytes'
    if os.name == 'nt':
        import ntsecuritycon
        import win32security
        old = win32security.GetFileSecurity(str(area.root), win32security.DACL_SECURITY_INFORMATION)
        dacl = win32security.GetFileSecurity(
            str(area.root), win32security.DACL_SECURITY_INFORMATION,
        ).GetSecurityDescriptorDacl()
        dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, 0, ntsecuritycon.FILE_DELETE_CHILD,
                                  win32security.ConvertStringSidToSid('S-1-1-0'))
        win32security.SetNamedSecurityInfo(str(area.root), win32security.SE_FILE_OBJECT,
            win32security.DACL_SECURITY_INFORMATION, None, None, dacl, None)
    else:
        old = area.root.stat().st_mode
        area.root.chmod(0o777)
    try:
        with pytest.raises(OSError, match='untrusted'):
            with WorkArea(home, root=area.root).open(group.path):
                pass
        assert group.payload.read_bytes() == b'approved recovery bytes'
    finally:
        if os.name == 'nt':
            win32security.SetNamedSecurityInfo(str(area.root), win32security.SE_FILE_OBJECT,
                win32security.DACL_SECURITY_INFORMATION, None, None, old.GetSecurityDescriptorDacl(), None)
        else:
            area.root.chmod(old)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX namespace write permissions')
def test_trusted_control_file_refuses_a_replaceable_nonsticky_ancestor(tmp_path):
    ancestor = tmp_path / 'shared'
    directory = ancestor / 'private'
    directory.mkdir(parents=True, mode=0o700)
    record = directory / 'authority'
    record.write_bytes(b'owned authority')
    record.chmod(0o600)
    ancestor.chmod(0o777)
    try:
        with pytest.raises(OSError, match='untrusted'):
            with control_descriptor(record):
                pass
    finally:
        ancestor.chmod(0o700)


def test_preimage_check_streams_a_large_legitimate_file(tmp_path):
    path = tmp_path / 'configuration'
    payload = b'legitimate authored configuration\n' * 300_000
    path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    tracemalloc.start()
    try:
        require_preimage(path, expected)
        assert tracemalloc.get_traced_memory()[1] < 1024 * 1024
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize('relative', ['missing', 'absent-parent/missing'])
def test_preimage_absence_has_the_same_typed_refusal_for_file_and_parent(tmp_path, relative):
    with pytest.raises(PreimageChanged) as raised:
        require_preimage(tmp_path / relative, hashlib.sha256(b'approved').hexdigest())
    assert raised.value.subject == 'existence'


@pytest.mark.skipif(os.name == 'nt', reason='Windows holds directories against rename')
def test_preimage_and_replacement_use_the_same_opened_parent(tmp_path, monkeypatch):
    directory, moved = tmp_path / 'destination', tmp_path / 'moved'
    directory.mkdir()
    target, staged = directory / 'configuration', tmp_path / 'staged'
    target.write_bytes(b'approved')
    staged.write_bytes(b'replacement')
    opened = os.open
    changed = False

    def substitute(path, flags, *args, **kwargs):
        nonlocal changed
        fd = opened(path, flags, *args, **kwargs)
        if flags & os.O_DIRECTORY and Path(path).name == directory.name and not changed:
            changed = True
            directory.rename(moved)
            (moved / target.name).write_bytes(b'concurrent edit')
            directory.mkdir()
            target.write_bytes(b'approved')
        return fd

    monkeypatch.setattr(os, 'open', substitute)
    with pytest.raises(PreimageChanged):
        replace_file(staged, target, replaces=hashlib.sha256(b'approved').hexdigest())
    assert changed and staged.read_bytes() == b'replacement'
    assert (moved / target.name).read_bytes() == b'concurrent edit'
    assert target.read_bytes() == b'approved'
