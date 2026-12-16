"""The page check behind the breach gate: a healthy store must not fail it, a damaged one must.

A breach refuses every read until a trusted restore, so these run against real encrypted files.
"""
from __future__ import annotations

import secrets
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import sqlite_identity
from daecore.storage import database
from daecore.storage.database import EncryptedDbUnavailable, open_encrypted_db
from daecore.storage.integrity import inspect_page_integrity, pages_proven_intact

MASTER = secrets.token_bytes(32)
ROWS = 1200


def _key() -> bytes:
    from daecore.security.key_material import derive_project_key

    return derive_project_key(MASTER, 'default')


def _store(home: Path):
    """A checkpointed store and the open writer, with one table worth dropping."""
    path = home / 'projects' / 'default' / 'store.enc'
    path.parent.mkdir(parents=True)
    writer = open_encrypted_db(path, _key(), mode='active')
    writer.execute('CREATE TABLE kept(id INTEGER PRIMARY KEY, body BLOB)')
    writer.execute('CREATE TABLE dropped(id INTEGER PRIMARY KEY, body BLOB)')
    with writer:
        writer.executemany('INSERT INTO kept VALUES(?, ?)', ((row, secrets.token_bytes(300)) for row in range(ROWS)))
        writer.executemany('INSERT INTO dropped VALUES(?, ?)', ((row, secrets.token_bytes(300)) for row in range(ROWS)))
    writer.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
    return path, writer


def _root_page(writer, table: str) -> int:
    return int(writer.execute('SELECT rootpage FROM sqlite_master WHERE name=?', (table,)).fetchone()[0])


def _damage(path: Path, page: int, writer) -> None:
    size = int(writer.execute('PRAGMA page_size').fetchone()[0])
    with path.open('r+b') as stream:
        stream.seek((page - 1) * size + 200)
        byte = stream.read(1)
        stream.seek(-1, 1)
        stream.write(bytes([byte[0] ^ 0xFF]))


def _inspect(home: Path):
    return inspect_page_integrity(home, master_supplier=lambda: SimpleNamespace(key=MASTER, strong=True))


def test_a_healthy_store_verifies(tmp_path):
    _path, writer = _store(tmp_path)
    writer.close()

    report = _inspect(tmp_path)

    assert (report.verified_count, report.breach_count, report.transient_count) == (1, 0, 0)


def test_damage_a_reader_would_hit_is_a_breach(tmp_path):
    path, writer = _store(tmp_path)
    _damage(path, _root_page(writer, 'kept') + 5, writer)
    writer.close()

    report = _inspect(tmp_path)

    assert (report.verified_count, report.breach_count, report.transient_count) == (0, 1, 0)


def test_a_page_a_newer_wal_frame_replaces_is_not_damage(tmp_path):
    """The file beneath SQLite fails its check while every reader gets the page from the WAL.

    A checkpoint writing a page leaves the same evidence for an instant, and one such read
    of a healthy store used to refuse every read until a restore.
    """
    path, writer = _store(tmp_path)
    writer.execute('PRAGMA wal_autocheckpoint=0')
    with writer:
        writer.execute('UPDATE kept SET body=? WHERE id<400', (secrets.token_bytes(300),))
    _damage(path, _root_page(writer, 'kept') + 2, writer)

    report = _inspect(tmp_path)

    assert (report.verified_count, report.breach_count, report.transient_count) == (1, 0, 0)
    assert int(writer.execute('SELECT count(*) FROM kept').fetchone()[0]) == ROWS
    writer.close()


def test_damage_on_a_free_page_is_not_damage_to_the_store(tmp_path):
    """The page holds nothing, so no reader can meet it and no one need act on it."""
    path, writer = _store(tmp_path)
    with writer:
        writer.execute('DROP TABLE dropped')
    writer.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
    assert int(writer.execute('PRAGMA freelist_count').fetchone()[0])
    _damage(path, int(writer.execute('PRAGMA page_count').fetchone()[0]) - 3, writer)
    writer.close()

    report = _inspect(tmp_path)

    assert (report.verified_count, report.breach_count, report.transient_count) == (1, 0, 0)


@pytest.mark.parametrize(('damaged', 'verified', 'breach'), [(False, 1, 0), (True, 0, 1)])
def test_a_page_check_that_cannot_run_leaves_the_readers_verdict(tmp_path, monkeypatch, damaged, verified, breach):
    path, writer = _store(tmp_path)
    if damaged:
        _damage(path, _root_page(writer, 'kept') + 5, writer)
    writer.close()

    def unavailable(_connection):
        raise EncryptedDbUnavailable('cipher_integrity_check failed: disk I/O error')

    monkeypatch.setattr(database, 'verify_page_integrity', unavailable)

    report = _inspect(tmp_path)

    assert (report.verified_count, report.breach_count, report.transient_count) == (verified, breach, 0)


def _break_a_row_rule(path, writer):
    writer.execute('PRAGMA writable_schema=ON')
    writer.execute("UPDATE sqlite_master SET sql='CREATE TABLE kept(id INTEGER PRIMARY KEY, body BLOB CHECK(id<5))' "
                   "WHERE name='kept'")
    writer.commit()


def _damage_the_write_log(path, writer):
    writer.execute('PRAGMA wal_autocheckpoint=0')
    with writer:
        writer.execute('UPDATE kept SET body=? WHERE id<400', (secrets.token_bytes(300),))
    log_header, frame_header = 32, 24
    with path.with_name(f'{path.name}-wal').open('r+b') as stream:
        stream.seek(log_header + frame_header + 200)
        byte = stream.read(1)
        stream.seek(-1, 1)
        stream.write(bytes([byte[0] ^ 0xFF]))


@pytest.mark.parametrize('break_it', [_break_a_row_rule, _damage_the_write_log])
def test_a_store_readers_cannot_trust_fails_without_a_breach_while_its_file_is_sealed(tmp_path, break_it):
    """A breach refuses every read, so it still needs the file's own seals to fail."""
    path, writer = _store(tmp_path)
    break_it(path, writer)

    report = _inspect(tmp_path)

    assert (report.verified_count, report.damaged_count, report.breach_count, report.transient_count) == (0, 1, 0, 0)
    writer.close()


@pytest.mark.parametrize(('code', 'breach', 'transient'), [
    (5, 0, 1),  # busy
    (6, 0, 1),  # locked
    (9, 0, 1),  # interrupted
    (7, 0, 1),  # out of memory
    (10, 0, 1),  # disk access
    (13, 0, 1),  # disk full
    (14, 0, 1),  # cannot open
    (266, 0, 1),  # disk read, an extended code
    (11, 1, 0),  # corrupt
    (1, 1, 0),  # a damaged page reports only this generic error
    (26, 1, 0),  # not a database
])
def test_a_recheck_that_could_not_finish_proves_nothing(tmp_path, monkeypatch, code, breach, transient):
    path, writer = _store(tmp_path)
    _damage(path, _root_page(writer, 'kept') + 5, writer)
    writer.close()

    class Refused(database.DB_ERRORS[0]):
        sqlite_errorcode = code

    def refuse(_connection):
        raise Refused('the read did not complete')

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', refuse)

    report = _inspect(tmp_path)

    assert (report.breach_count, report.transient_count) == (breach, transient)


@pytest.mark.parametrize(('code', 'breach', 'transient'), [
    (7, 0, 1),  # out of memory
    (10, 0, 1),  # disk access
    (266, 0, 1),  # disk read, an extended code
    (11, 1, 0),  # corrupt
    (26, 1, 0),  # not a database
])
def test_the_failure_beneath_a_failed_open_decides_the_breach(tmp_path, monkeypatch, code, breach, transient):
    """Opening a store reports every failure as a key check, so its text cannot decide."""
    _path, writer = _store(tmp_path)
    writer.close()

    class Refused(database.DB_ERRORS[0]):
        sqlite_errorcode = code

    def refuse(*_args, **_kwargs):
        raise EncryptedDbUnavailable('encrypted database open succeeded but key verification failed') from Refused()

    monkeypatch.setattr(database, 'open_encrypted_db', refuse)

    report = _inspect(tmp_path)

    assert (report.breach_count, report.transient_count) == (breach, transient)


def test_a_proof_of_health_needs_a_store_and_a_clean_read_of_it(tmp_path, monkeypatch):
    supplier = lambda: SimpleNamespace(key=MASTER, strong=True)  # noqa: E731
    assert pages_proven_intact(tmp_path, master_supplier=supplier) is False

    _path, writer = _store(tmp_path)
    writer.close()
    assert pages_proven_intact(tmp_path, master_supplier=supplier) is True

    def readers_fail(_connection):
        raise sqlite_identity.DatabaseIntegrityError('SQLite quick_check failed: a damaged write-log page')

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', readers_fail)
    assert pages_proven_intact(tmp_path, master_supplier=supplier) is False


def test_damage_a_reader_would_hit_is_no_proof_of_health(tmp_path):
    path, writer = _store(tmp_path)
    _damage(path, _root_page(writer, 'kept') + 5, writer)
    writer.close()

    assert pages_proven_intact(
        tmp_path, master_supplier=lambda: SimpleNamespace(key=MASTER, strong=True)) is False


def test_damage_in_the_write_log_is_no_proof_of_health(tmp_path):
    """Readers take the newest page from the write log, so the proof must read it there."""
    path, writer = _store(tmp_path)
    _damage_the_write_log(path, writer)

    assert pages_proven_intact(
        tmp_path, master_supplier=lambda: SimpleNamespace(key=MASTER, strong=True)) is False
    writer.close()


def test_a_page_the_write_log_replaces_cannot_hold_a_breach_open(tmp_path):
    path, writer = _store(tmp_path)
    writer.execute('PRAGMA wal_autocheckpoint=0')
    with writer:
        writer.execute('UPDATE kept SET body=? WHERE id<400', (secrets.token_bytes(300),))
    _damage(path, _root_page(writer, 'kept') + 2, writer)

    assert pages_proven_intact(
        tmp_path, master_supplier=lambda: SimpleNamespace(key=MASTER, strong=True)) is True
    writer.close()


def test_a_free_page_cannot_hold_a_breach_open(tmp_path):
    """Nothing can open a breach here, so nothing may keep one open either."""
    path, writer = _store(tmp_path)
    with writer:
        writer.execute('DROP TABLE dropped')
    writer.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
    assert int(writer.execute('PRAGMA freelist_count').fetchone()[0])
    _damage(path, int(writer.execute('PRAGMA page_count').fetchone()[0]) - 3, writer)
    writer.close()

    assert pages_proven_intact(
        tmp_path, master_supplier=lambda: SimpleNamespace(key=MASTER, strong=True)) is True
