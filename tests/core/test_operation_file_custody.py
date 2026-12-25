"""Work publication and reuse retain their selected filesystem authority."""
import hashlib
import os
import shutil
import subprocess
import sys
import tracemalloc
from pathlib import Path

import pytest

from daecore.file_replace import PreimageChanged, replace_file, require_preimage
from daecore.operation_files import collection, publication
from daecore.operation_files.work_area import WorkArea
from daecore.private_files import control_descriptor


@pytest.mark.parametrize('digest_matches', [True, False])
def test_withdrawal_proves_the_held_bytes_when_a_move_changes_the_file_index(tmp_path, monkeypatch, digest_matches):
    path = tmp_path / 'memories.daecore'
    area = WorkArea.for_publication(tmp_path / 'home', path, in_destination=True)
    original = b'approved export bytes'
    moved = []

    def change_index(target):
        before = target.stat()
        copy = tmp_path / 'new-directory-entry'
        shutil.copy2(target, copy)
        os.replace(copy, target)
        assert not os.path.samestat(before, target.stat())
        assert (target.stat().st_size, target.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
        moved.append(target)

    rename, link = os.rename, os.link

    def rename_entry(source, target, **options):
        rename(source, target, **options)
        if Path(target).parent.name == '.withdrawn' or (target == path and Path(source).name.startswith('atomic-file-')):
            change_index(Path(target))

    def link_entry(source, target, **options):
        link(source, target, **options)
        if Path(source).name.startswith('atomic-file-') and target == path.name:
            change_index(path)

    monkeypatch.setattr(os, 'rename', rename_entry)
    monkeypatch.setattr(os, 'link', link_entry)
    with publication.staged_file(area) as staged:
        staged.handle.write(original)
        assert staged.publish_new([path]) == path
        approved = path.stat()
        if not digest_matches:
            path.write_bytes(original.upper())
            os.utime(path, ns=(approved.st_atime_ns, approved.st_mtime_ns))
        assert staged.withdraw_published(sha256=hashlib.sha256(original).hexdigest()) is digest_matches
    assert [entry.parent for entry in moved] == [tmp_path, area.root / '.withdrawn']
    if digest_matches:
        assert not path.exists()
    else:
        assert path.read_bytes() == original.upper()
    assert not area.root.exists()


@pytest.mark.parametrize('name_reused', [False, True])
def test_collection_restores_a_file_after_a_process_dies_during_its_deletion_hash(tmp_path, name_reused):
    home, path = tmp_path / 'home', tmp_path / 'chosen name.daecore'
    original = b'export file' * 20000
    path.write_bytes(original)
    child = subprocess.run([sys.executable, '-c', """
import os, sys
from pathlib import Path
from daecore.operation_files.publication import withdraw_if_unchanged
home, path = map(Path, sys.argv[1:3])
def interrupt(done, total):
    if 0 < done < total:
        os._exit(97)
withdraw_if_unchanged(home, path, path.stat(), sha256=sys.argv[3], on_bytes=interrupt)
""", str(home), str(path), hashlib.sha256(original).hexdigest()], capture_output=True, timeout=30)
    assert child.returncode == 97, child.stderr
    assert not path.exists()
    coordinator = WorkArea(home)
    area, = coordinator.external_areas()
    held = area.root / '.withdrawn' / path.name
    assert held.read_bytes() == original
    if name_reused:
        path.write_bytes(b'another file')
        assert any(r.status == 'failed' for r in collection.collect_external(coordinator.home))
        assert path.read_bytes() == b'another file' and held.read_bytes() == original
        path.rename(tmp_path / 'other file')
    assert all(r.status != 'failed' for r in collection.collect_external(coordinator.home))
    assert path.read_bytes() == original
    assert not area.root.exists() and not coordinator.external_areas()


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
        publication.publish_bytes(area, alias / 'published', b'private bytes', overwrite=overwrite)
    assert list(outside.iterdir()) == []


def test_existing_external_group_refuses_a_root_with_untrusted_write_access(tmp_path):
    home = tmp_path / 'home'
    area = WorkArea.for_publication(home, tmp_path / 'x', in_destination=True)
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
            with WorkArea.for_publication(home, tmp_path / 'x', in_destination=True).open(group.path):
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
