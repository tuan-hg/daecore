"""Transient SQLite coordination cannot change the observed database subject."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

from daecore.assurance.campaign import sqlite_subject_identity


def test_real_wal_changes_are_visible_but_shared_memory_is_excluded(tmp_path):
    path = tmp_path / 'subject.sqlite3'
    connection = sqlite3.connect(path)
    try:
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('CREATE TABLE evidence (value INTEGER)')
        connection.commit()
        before = sqlite_subject_identity(path)
        assert set(before) == {'main', 'wal'}
        connection.execute('INSERT INTO evidence VALUES (1)')
        connection.commit()
        after = sqlite_subject_identity(path)
        assert after['main'] == before['main']
        assert after['wal'] != before['wal']
        connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        checkpointed = sqlite_subject_identity(path)
        assert checkpointed['main'] != before['main']
        assert checkpointed['wal'] == {'state': 'empty'}
    finally:
        connection.close()
    # The writer has released these SQLite coordination files. Arbitrary SHM
    # contents must remain excluded from the persistent data observation.
    path.with_name(path.name + '-shm').write_bytes(b'transient coordination')
    assert sqlite_subject_identity(path) == checkpointed


def test_unreadable_wal_is_not_normalized_to_empty(tmp_path, monkeypatch):
    path = tmp_path / 'subject.sqlite3'
    wal = path.with_name(path.name + '-wal')
    # The observation is one lstat of the sidecar; since Python 3.14 the other
    # pathlib queries no longer route through it.
    original = Path.lstat
    def denied(target, *args, **kwargs):
        if target == wal:
            raise PermissionError('stat denied')
        return original(target, *args, **kwargs)
    monkeypatch.setattr(Path, 'lstat', denied)
    assert sqlite_subject_identity(path)['wal'] == {'state': 'unreadable', 'error': 'PermissionError'}


def test_a_zero_byte_reparse_file_retains_exact_file_facts(tmp_path, monkeypatch):
    path = tmp_path / 'subject.sqlite3'
    wal = path.with_name(path.name + '-wal')
    wal.touch()
    original = Path.lstat
    def reparse_stat(target, *args, **kwargs):
        result = original(target, *args, **kwargs)
        if target != wal:
            return result
        facts = {name: getattr(result, name) for name in dir(result) if name.startswith('st_')}
        facts['st_file_attributes'] = facts.get('st_file_attributes', 0) | 0x400
        return SimpleNamespace(**facts)
    monkeypatch.setattr(Path, 'lstat', reparse_stat)
    observed = sqlite_subject_identity(path)['wal']
    assert observed['state'] == 'file'
    assert observed['size'] == 0
    assert observed['file_id'] == [original(wal).st_dev, original(wal).st_ino]
