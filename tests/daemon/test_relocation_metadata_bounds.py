"""Unapproved relocation destinations cannot require unbounded metadata reads."""
import os

import pytest

from daecore.daemon.relocation.state import (
    RELOCATION_MARKER_NAME,
    RELOCATION_METADATA_MAX_BYTES,
    RelocationStateError,
    read_relocation_marker,
)


@pytest.mark.parametrize('recorded', [False, True])
def test_the_backup_keeps_the_exact_location_record_under_private_custody(tmp_path, recorded):
    """An undone move puts back exactly what it replaced: the record's bytes, or no record."""
    from daecore import home_pointer
    from daecore.daemon.relocation.copy import (
        read_source_backup,
        relocation_record_path,
        reserve_source_backup,
        seal_source_backup,
    )
    from daecore.private_files import control_descriptor, create_private_directory

    source, target = [tmp_path / name for name in ('source', 'target')]
    create_private_directory(source)
    if recorded:
        home_pointer.record_home(source, journal='9' * 32)
    before = home_pointer.read_record()
    journal_id = 'a' * 32
    reserve_source_backup(source, target, journal_id=journal_id)
    seal_source_backup(source, journal_id=journal_id)
    with control_descriptor(relocation_record_path(journal_id) / 'payload', private=True):
        pass
    kept = read_source_backup(source)['location_before']
    assert (kept.encode('utf-8') if kept is not None else None) == before
    assert (before is not None) is recorded


def test_backup_writer_refuses_unrecoverable_metadata_before_publication(tmp_path, monkeypatch):
    from daecore.daemon.relocation import copy as relocation_copy
    from daecore.private_files import create_private_directory

    backup = tmp_path / 'backup'
    create_private_directory(backup)
    monkeypatch.setattr(relocation_copy, 'RELOCATION_BACKUP_METADATA_MAX_BYTES', 100)
    with pytest.raises(RelocationStateError, match='metadata budget'):
        relocation_copy.reserve_source_backup(backup, tmp_path / 'target', journal_id='b' * 32)
    assert list(backup.iterdir()) == []


@pytest.mark.parametrize('relative', [
    'daecore.retired.json', 'daemon.lock', 'daemon_events.jsonl.1',
    'models/.model-cache.lock', 'runtime/daecore-test/package/__pycache__',
])
def test_copied_metadata_cannot_claim_reserved_paths(tmp_path, monkeypatch, relative):
    from daecore.daemon.relocation import copy as relocation_copy
    from daecore.tree_copy import CopiedPathChange

    source = tmp_path / 'source'
    source.mkdir()
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(source / 'models'))
    relocation_copy.reserve_source_backup(source, tmp_path / 'target', journal_id='c' * 32)
    relocation_copy.seal_source_backup(source, journal_id='c' * 32)
    with pytest.raises(RelocationStateError, match='reserved copied metadata'):
        relocation_copy.bind_copy_changes(source, (CopiedPathChange(relative, contents=b'forbidden'),))


def test_completed_record_remains_readable_without_source(tmp_path):
    from daecore.daemon.relocation import copy as relocation_copy
    from daecore.tree_copy import CopiedPathChange

    source = tmp_path / 'source'
    source.mkdir()
    relocation_copy.reserve_source_backup(source, tmp_path / 'target', journal_id='d' * 32)
    relocation_copy.seal_source_backup(source, journal_id='d' * 32)
    record = relocation_copy.bind_copy_changes(source, (CopiedPathChange('update-state.json', contents=b'{}'),))
    (source / RELOCATION_MARKER_NAME).unlink()
    source.rmdir()
    assert relocation_copy.read_relocation_record('d' * 32) == record


def test_oversized_destination_marker_is_refused_before_reading(tmp_path, monkeypatch):
    marker = tmp_path / RELOCATION_MARKER_NAME
    with marker.open('wb') as stream:
        stream.truncate(RELOCATION_METADATA_MAX_BYTES + 1)
    monkeypatch.setattr(os, 'read', lambda *_: pytest.fail('oversized marker reached read'))
    with pytest.raises(RelocationStateError, match='byte limit'):
        read_relocation_marker(tmp_path)


@pytest.mark.parametrize('payload', [b'[' * 50000 + b']' * 50000, b'{"n":' + b'9' * 5000 + b'}'],
                         ids=['excessive-depth', 'overlong-integer'])
def test_deep_or_overlong_numeric_metadata_is_a_typed_refusal(tmp_path, payload):
    (tmp_path / RELOCATION_MARKER_NAME).write_bytes(payload)
    with pytest.raises(RelocationStateError, match='valid JSON'):
        read_relocation_marker(tmp_path)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX FIFO')
def test_fifo_marker_is_refused_without_waiting_for_a_writer(tmp_path):
    os.mkfifo(tmp_path / RELOCATION_MARKER_NAME)
    with pytest.raises(RelocationStateError, match='regular file'):
        read_relocation_marker(tmp_path)
