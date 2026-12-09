"""Shared lock writers cannot follow attacker-supplied files or directories."""
import errno
import os

import pytest

from daecore import private_files
from daecore._exclusive_lock import acquire_exclusive, acquire_lease, exclusive_lock_held
from daecore.held_lock import acquire_held_lock
from daecore.private_files import control_descriptor, open_private, read_control_bytes
from tests.core.test_rooted_file_read import _alias


def lease(path):
    return acquire_lease(path, exclusive=True)


@pytest.mark.parametrize('acquire', [acquire_exclusive, acquire_held_lock, lease])
def test_preplaced_hardlink_is_refused_before_any_control_write(tmp_path, acquire):
    protected, lock = tmp_path / 'private', tmp_path / 'control.lock'
    protected.write_bytes(b'protected original')
    lock.hardlink_to(protected)
    with pytest.raises(OSError, match='single regular file'):
        with acquire(lock):
            pytest.fail('a linked control file was admitted')
    assert protected.read_bytes() == b'protected original'
    assert exclusive_lock_held(lock), 'an untrusted control file must not appear available to cleanup'


@pytest.mark.parametrize('acquire', [acquire_exclusive, acquire_held_lock, lease])
def test_directory_alias_cannot_redirect_control_writes(tmp_path, acquire):
    protected = tmp_path / 'private'
    protected.mkdir()
    target = protected / 'control.lock'
    target.write_bytes(b'protected original')
    alias = tmp_path / 'alias'
    _alias(alias, protected)
    with pytest.raises(OSError):
        with acquire(alias / target.name):
            pytest.fail('a directory alias was admitted')
    assert target.read_bytes() == b'protected original'


def test_control_descriptor_retains_its_directory_authority_until_close(tmp_path):
    directory = tmp_path / 'selected'
    directory.mkdir()
    path = directory / 'control'
    private = tmp_path / 'private'
    private.mkdir()
    protected = private / path.name
    protected.write_bytes(b'protected original')
    moved = tmp_path / 'moved'
    with control_descriptor(path, create=True, writable=True) as fd:
        if os.name == 'nt':
            with pytest.raises(OSError):
                directory.rename(moved)
        else:
            directory.rename(moved)
            _alias(directory, private)
        os.write(fd, b'approved control data')
    assert protected.read_bytes() == b'protected original'
    assert ((directory if os.name == 'nt' else moved) / path.name).read_bytes() == b'approved control data'


def test_lifecycle_heartbeat_cannot_overwrite_a_preplaced_hardlink(tmp_path, monkeypatch):
    from daecore import lifecycle_gate

    protected, lock = tmp_path / 'private', tmp_path / 'lifecycle.lock'
    protected.write_bytes(b'protected original')
    lock.hardlink_to(protected)
    monkeypatch.setattr(lifecycle_gate, 'lifecycle_lock_path', lambda: lock)
    with pytest.raises(OSError, match='single regular file'):
        lifecycle_gate.acquire_lifecycle_lease(lifecycle_gate.LifecycleMode.STARTUP, operation='test')
    assert protected.read_bytes() == b'protected original'


def test_control_path_validation_preserves_the_selected_namespace(tmp_path):
    from daecore.relay_support.startup_files import (
        UnsafeControlPathError,
        validate_external_control_dir,
    )

    protected, control = tmp_path / 'private', tmp_path / 'control'
    protected.mkdir()
    _alias(control, protected)
    with pytest.raises(UnsafeControlPathError, match='linked or nonphysical'):
        validate_external_control_dir(control, (tmp_path / 'home',))


@pytest.mark.skipif(os.name == 'nt', reason='POSIX FIFO')
def test_control_fifo_open_never_waits_for_a_writer(tmp_path):
    path = tmp_path / 'control'
    os.mkfifo(path)
    with pytest.raises(OSError, match='single regular file'):
        with control_descriptor(path, writable=True):
            pytest.fail('FIFO admitted as a control file')


def test_uninstall_reader_refuses_a_replaceable_journal_namespace(tmp_path, monkeypatch):
    from daecore.daemon import uninstall_transaction

    directory = tmp_path / 'control'
    directory.mkdir()
    journal = directory / 'uninstall.json'
    with os.fdopen(open_private(journal), 'wb') as stream:
        stream.write(b'{}')
    assert read_control_bytes(journal, max_bytes=64) == b'{}'
    if os.name == 'nt':
        import ntsecuritycon
        import win32security

        sd = win32security.GetFileSecurity(str(directory), win32security.DACL_SECURITY_INFORMATION)
        dacl = sd.GetSecurityDescriptorDacl()
        dacl.AddAccessAllowedAce(win32security.ACL_REVISION, ntsecuritycon.FILE_DELETE_CHILD,
                                 win32security.ConvertStringSidToSid('S-1-1-0'))
        win32security.SetNamedSecurityInfo(str(directory), win32security.SE_FILE_OBJECT,
                                         win32security.DACL_SECURITY_INFORMATION, None, None, dacl, None)
    else:
        directory.chmod(0o777)
    with pytest.raises(OSError, match='untrusted write access'):
        read_control_bytes(journal, max_bytes=64)
    monkeypatch.setattr(uninstall_transaction, 'uninstall_journal_path', lambda: journal)
    with pytest.raises(uninstall_transaction.TransactionIntegrityError, match='untrusted write access'):
        uninstall_transaction.read_uninstall_transaction()
    assert journal.read_bytes() == b'{}', 'an unauthenticated recovery record must remain untouched'


def test_control_metadata_budget_is_checked_before_reading(tmp_path, monkeypatch):
    journal = tmp_path / 'control'
    journal.write_bytes(b'x' * 65)
    monkeypatch.setattr(os, 'fdopen', lambda *_a, **_kw: pytest.fail('oversized metadata was read'))
    with pytest.raises(OSError, match='exceeds 64 bytes'):
        read_control_bytes(journal, max_bytes=64)


def test_write_private_creates_exclusively_with_its_content_in_place(tmp_path):
    target = tmp_path / 'secret.pem'

    private_files.write_private(target, b'first')

    assert target.read_bytes() == b'first'
    with pytest.raises(FileExistsError):
        private_files.write_private(target, b'second')
    assert target.read_bytes() == b'first'


def test_shared_delete_control_reader_does_not_block_unlink_or_rename(tmp_path):
    """Snapshot readers must not cause Windows sharing violations when records retire."""
    record = tmp_path / 'maintenance-operation.json'
    record.write_bytes(b'{"phase":"reopening"}\n')
    with control_descriptor(record, share_delete=True) as fd:
        record.unlink()
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            assert stream.read() == b'{"phase":"reopening"}\n'
    assert not record.exists()

    moved = tmp_path / 'completed-operation.json'
    record.write_bytes(b'{"phase":"reopening"}\n')
    with control_descriptor(record, share_delete=True) as fd:
        record.rename(moved)
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            assert stream.read() == b'{"phase":"reopening"}\n'
    assert not record.exists()
    assert moved.read_bytes() == b'{"phase":"reopening"}\n'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX opens the file by name inside the held folder')
@pytest.mark.parametrize(('create', 'misses', 'opened'), [(True, 2, True), (True, 3, False), (False, 1, False)])
def test_only_an_open_that_may_create_repeats_a_missing_file(tmp_path, monkeypatch, create, misses, opened):
    """macOS can report a file missing to a create while another process creates the same name."""
    path = tmp_path / 'control.lock'
    path.write_bytes(b'')
    real_open = os.open
    attempts = []

    def missing_at_first(name, flags, *args, **kwargs):
        if name == path.name:
            attempts.append(name)
            if len(attempts) <= misses:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), name)
        return real_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', missing_at_first)
    if opened:
        with control_descriptor(path, create=create, writable=True) as fd:
            assert os.fstat(fd).st_size == 0
    else:
        with pytest.raises(FileNotFoundError):
            with control_descriptor(path, create=create, writable=True):
                pytest.fail('a missing file was opened')
    assert len(attempts) == (3 if create else 1)


def test_read_only_control_descriptor_treats_concurrent_unlink_as_missing(tmp_path, monkeypatch):
    """A record unlinked between open and fstat reports absence, not a hardlink violation."""
    record = tmp_path / 'maintenance-operation.json'
    record.write_bytes(b'{"phase":"reopening"}\n')
    real_fstat = os.fstat
    unlinked = False

    def unlink_before_fstat(fd):
        nonlocal unlinked
        if not unlinked:
            unlinked = True
            record.unlink()
        return real_fstat(fd)

    monkeypatch.setattr(os, 'fstat', unlink_before_fstat)
    with pytest.raises(FileNotFoundError):
        read_control_bytes(record, max_bytes=1024)
