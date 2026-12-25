from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("offline_store_replacement_authority")


@pytest.mark.parametrize('interruption', [KeyboardInterrupt, SystemExit])
def test_interrupted_snapshot_pin_closes_its_read_transaction(tmp_path, monkeypatch, interruption):
    from daecore_core import sqlcipher

    from daecore.storage import database
    from daecore.storage.encrypted_snapshot import EncryptedStoreSnapshot

    source, key = tmp_path / 'source.enc', b'i' * 32
    connection = database.open_encrypted_db(source, key)
    connection.execute('CREATE TABLE retained(value)')
    connection.commit()
    connection.close()
    opened = []
    original_open = database.open_encrypted_db

    class InterruptedRead:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, sql):
            if sql.startswith('SELECT rootpage'):
                raise interruption('interrupted after BEGIN')
            return self.connection.execute(sql)

        def __getattr__(self, name):
            return getattr(self.connection, name)

    def open_interrupted(*args, **kwargs):
        connection = original_open(*args, **kwargs)
        opened.append(connection)
        return InterruptedRead(connection)

    monkeypatch.setattr(database, 'open_encrypted_db', open_interrupted)
    with pytest.raises(interruption) as caught:
        with EncryptedStoreSnapshot(source, key):
            pytest.fail('the interrupted view must not become usable')
    assert caught.value.__traceback__ is not None
    assert len(opened) == 1
    try:
        with pytest.raises(sqlcipher.ProgrammingError, match='closed'):
            opened[0].execute('SELECT 1')
    finally:
        opened[0].close()


@pytest.mark.skipif(os.name != 'nt', reason='requires the real Windows publication primitive')
def test_backup_requests_write_through_publication(tmp_path, monkeypatch):
    from daecore import file_replace
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.encrypted_snapshot import backup_encrypted_store

    source, destination = tmp_path / 'source.enc', tmp_path / 'backup.enc'
    key = b'w' * 32
    connection = open_encrypted_db(source, key)
    connection.execute('CREATE TABLE retained(value)')
    connection.execute("INSERT INTO retained VALUES ('preserved')")
    connection.commit()
    connection.close()
    seen = []
    move = file_replace.move_file_ex

    def observe(source, target, flags):
        if Path(target) == destination:
            seen.append(flags)
        move(source, target, flags)

    monkeypatch.setattr(file_replace, 'move_file_ex', observe)
    assert backup_encrypted_store(source, destination, key, owner_home=tmp_path) == destination
    assert seen == [0x1 | 0x8]
    connection = open_encrypted_db(destination, key, mode='recovery-ro')
    try:
        assert connection.execute('SELECT value FROM retained').fetchone()[0] == 'preserved'
    finally:
        connection.close()


@pytest.mark.parametrize('replaced', [False, True])
def test_backup_publication_failure_preserves_visible_destination(tmp_path, monkeypatch, replaced):
    from daecore.storage import encrypted_snapshot
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.encrypted_snapshot import BackupRestoreError

    source, destination = tmp_path / 'source.enc', tmp_path / 'backup.enc'
    key = b'f' * 32
    connection = open_encrypted_db(source, key)
    connection.execute('CREATE TABLE retained(value)')
    connection.execute("INSERT INTO retained VALUES ('verified new snapshot')")
    connection.commit()
    connection.close()
    destination.write_bytes(b'previous backup')
    publish = encrypted_snapshot.durable_replace

    def interrupted(source, target):
        if replaced:
            publish(source, target)
        raise OSError('publication barrier interrupted')

    monkeypatch.setattr(encrypted_snapshot, 'durable_replace', interrupted)
    with pytest.raises(BackupRestoreError, match='could not confirm durability'):
        encrypted_snapshot.backup_encrypted_store(source, destination, key, owner_home=tmp_path)
    if not replaced:
        assert destination.read_bytes() == b'previous backup'
    else:
        connection = open_encrypted_db(destination, key, mode='recovery-ro')
        try:
            assert connection.execute('SELECT value FROM retained').fetchone()[0] == 'verified new snapshot'
        finally:
            connection.close()


def test_published_backup_survives_sidecar_cleanup_failure(
    monkeypatch,
    tmp_path,
    caplog,
) -> None:
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.encrypted_snapshot import backup_encrypted_store

    key = b"s" * 32
    source = tmp_path / "source.enc"
    destination = tmp_path / "backup.enc"
    conn = open_encrypted_db(source, key)
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,)])
        conn.commit()
    finally:
        conn.close()

    destination_wal = Path(str(destination) + "-wal")
    real_unlink = Path.unlink

    def _unlink(path, *args, **kwargs):
        if path == destination_wal:
            raise PermissionError("held by scanner")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _unlink)

    assert backup_encrypted_store(source, destination, key) == destination
    assert destination.is_file()
    assert "sidecar cleanup failed" in caplog.text


def test_snapshot_uses_its_explicit_home_before_resolving_an_ambient_home(tmp_path, monkeypatch):
    from daecore.operation_files import collection
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.encrypted_snapshot import backup_encrypted_store

    owner = tmp_path / 'selected-home'
    source, destination = owner / 'source.enc', tmp_path / 'export.enc'
    key = b'h' * 32
    connection = open_encrypted_db(source, key)
    connection.execute('CREATE TABLE t (v TEXT)')
    connection.execute("INSERT INTO t VALUES ('selected home')")
    connection.commit()
    connection.close()
    monkeypatch.setattr('daecore._atomic_file.publication_area', lambda *_a, **_k: pytest.fail('ambient publication owner was consulted'))
    assert backup_encrypted_store(source, destination, key, owner_home=owner) == destination
    assert (owner / 'work').is_dir()
    assert collection.collect(owner) == ()


def test_snapshot_publication_owner_failure_preserves_the_backup_error_contract(tmp_path, monkeypatch):
    from daecore.storage.encrypted_snapshot import BackupRestoreError, backup_encrypted_store

    source, destination = tmp_path / 'source.enc', tmp_path / 'destination.enc'
    source.write_bytes(b'publication fails before database inspection')
    def unavailable(*_args, **_kwargs):
        raise OSError('private publication owner is unavailable')
    monkeypatch.setattr('daecore._atomic_file.publication_area', unavailable)
    with pytest.raises(BackupRestoreError, match='private publication owner is unavailable'):
        backup_encrypted_store(source, destination, b'o' * 32)
    assert not destination.exists()


def test_snapshot_includes_committed_wal_without_copying_independent_files(tmp_path, monkeypatch):
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.encrypted_snapshot import backup_encrypted_store

    key = b'w' * 32
    source = tmp_path / 'with-wal.enc'
    destination = tmp_path / 'restored.enc'
    writer = open_encrypted_db(source, key)
    try:
        writer.execute('CREATE TABLE t (v TEXT)')
        writer.execute('INSERT INTO t VALUES (?)', ('committed in WAL',))
        writer.commit()
        assert Path(str(source) + '-wal').stat().st_size > 0
        monkeypatch.setattr('shutil.copy2', lambda *_a, **_kw: pytest.fail('split database/WAL copy'))
        assert backup_encrypted_store(source, destination, key, owner_home=tmp_path) == destination
    finally:
        writer.close()
    assert not Path(str(destination) + '-wal').exists()
    reader = open_encrypted_db(destination, key, mode='recovery-ro')
    try:
        assert [tuple(row) for row in reader.execute('SELECT v FROM t')] == [('committed in WAL',)]
    finally:
        reader.close()


def test_backup_refuses_a_destination_with_committed_wal_without_changing_it(tmp_path):
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.encrypted_snapshot import BackupRestoreError, backup_encrypted_store

    key = b'q' * 32
    source, destination = tmp_path / 'source.enc', tmp_path / 'destination.enc'
    for path in (source, destination):
        conn = open_encrypted_db(path, key)
        conn.execute('CREATE TABLE t (v TEXT)')
        conn.commit()
        conn.close()
    writer = open_encrypted_db(destination, key)
    try:
        writer.execute('INSERT INTO t VALUES (?)', ('newer destination data',))
        writer.commit()
        paths = (destination, Path(str(destination) + '-wal'), Path(str(destination) + '-shm'))
        before = {path: path.read_bytes() for path in paths}
        with pytest.raises(BackupRestoreError, match='destination has a WAL'):
            backup_encrypted_store(source, destination, key)
        assert {path: path.read_bytes() for path in paths} == before
        assert [tuple(row) for row in writer.execute('SELECT v FROM t')] == [('newer destination data',)]
    finally:
        writer.close()


def test_process_death_before_backup_publication_preserves_target_and_reclaims_stage(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    from daecore.operation_files import collection
    from daecore.operation_files.work_area import WorkArea

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    destination = tmp_path / 'backup.enc'
    destination.write_bytes(b'previous verified backup')
    child = subprocess.run([sys.executable, '-c', '''
import os
from pathlib import Path
from daecore.storage import encrypted_snapshot
from daecore.storage.encrypted_snapshot import backup_encrypted_store
from daecore.paths import home
from daecore.storage.database import open_encrypted_db
key = b's' * 32
source = home() / 'source.enc'
conn = open_encrypted_db(source, key)
conn.execute('CREATE TABLE t (v TEXT)')
conn.execute('INSERT INTO t VALUES (?)', ('new snapshot',))
conn.commit()
conn.close()
original = encrypted_snapshot.durable_replace
def crash(source, target):
    if Path(target) == home() / 'backup.enc':
        os._exit(77)
    return original(source, target)
encrypted_snapshot.durable_replace = crash
backup_encrypted_store(source, home() / 'backup.enc', key)
'''], env=dict(os.environ), capture_output=True, text=True, timeout=30)
    assert child.returncode == 77, child.stderr
    assert destination.read_bytes() == b'previous verified backup'
    area = WorkArea(tmp_path)
    (group,) = area.root.glob('encrypted-snapshot-*')
    assert (group / 'payload' / 'snapshot.enc').is_file()
    assert any(result.path == group and result.status == 'removed' for result in collection.collect_area(area))
    assert not group.exists()
    assert destination.read_bytes() == b'previous verified backup'


def _copied_by_path(source, destination, key):
    from daecore.storage.encrypted_snapshot import backup_encrypted_store

    backup_encrypted_store(source, destination, key)


def _copied_from_a_pinned_read(source, destination, key):
    from daecore.storage.encrypted_snapshot import EncryptedStoreSnapshot

    with EncryptedStoreSnapshot(source, key) as snapshot:
        snapshot.backup_to(destination)


ordinary_copies = pytest.mark.parametrize('copy', [_copied_by_path, _copied_from_a_pinned_read])


def _source_with_a_previous_backup(tmp_path, key):
    from daecore.storage.database import open_encrypted_db

    source, destination = tmp_path / 'source.enc', tmp_path / 'backup.enc'
    connection = open_encrypted_db(source, key)
    connection.execute('CREATE TABLE retained(value)')
    connection.execute("INSERT INTO retained VALUES ('one row')")
    connection.commit()
    connection.close()
    destination.write_bytes(b'previous backup')
    return source, destination


@ordinary_copies
def test_an_ordinary_copy_that_lost_a_row_is_refused_and_replaces_nothing(tmp_path, monkeypatch, copy):
    from daecore.storage import database
    from daecore.storage.encrypted_snapshot import BackupRestoreError

    key = b'r' * 32
    source, destination = _source_with_a_previous_backup(tmp_path, key)
    opened = database.open_encrypted_db

    def lose_a_row_before_the_read_back(path, *args, **kwargs):
        if Path(path) != source and kwargs.get('mode') == 'recovery-ro':
            stage = opened(path, key)
            stage.execute('DELETE FROM retained')
            stage.commit()
            stage.close()
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(database, 'open_encrypted_db', lose_a_row_before_the_read_back)
    with pytest.raises(BackupRestoreError, match='semantic digest differs'):
        copy(source, destination, key)
    assert destination.read_bytes() == b'previous backup'


@ordinary_copies
def test_an_ordinary_copy_failing_its_page_check_is_refused_and_replaces_nothing(tmp_path, monkeypatch, copy):
    from daecore.storage import database
    from daecore.storage.encrypted_snapshot import BackupRestoreError

    key = b'p' * 32
    source, destination = _source_with_a_previous_backup(tmp_path, key)
    monkeypatch.setattr(database, 'verify_page_integrity', lambda _conn: False)
    with pytest.raises(BackupRestoreError, match='cipher_integrity_check failed'):
        copy(source, destination, key)
    assert destination.read_bytes() == b'previous backup'
