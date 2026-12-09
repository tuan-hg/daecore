"""Unapproved relocation destinations cannot require unbounded metadata reads."""
import os

import pytest

from daecore.daemon.relocation.state import (
    RELOCATION_METADATA_MAX_BYTES,
    RelocationStateError,
    read_relocation_marker,
)
from daecore.relay_support.startup_files import SET_ASIDE_MARKER_NAME

# These tests are about the copy; on one drive a move renames the folder unless told otherwise.
pytestmark = pytest.mark.usefixtures('moves_copy')


def test_the_moves_record_is_private_outside_both_homes_and_leaves_the_source_unmarked(tmp_path):
    """Until the new location is recorded the source is still the home, so nothing is written into it."""
    from daecore.daemon.relocation.copy import (
        read_source_backup,
        relocation_record_path,
        reserve_source_backup,
    )
    from daecore.private_files import control_descriptor, create_private_directory

    source, target = [tmp_path / name for name in ('source', 'target')]
    create_private_directory(source)
    journal_id = 'a' * 32
    reserve_source_backup(source, target, journal_id=journal_id)
    with control_descriptor(relocation_record_path(journal_id) / 'payload', private=True):
        pass
    record = read_source_backup(source, journal_id=journal_id)
    assert record['phase'] == 'prepared' and record['removable'] is None
    assert not relocation_record_path(journal_id).is_relative_to(tmp_path)
    assert list(source.iterdir()) == [] and read_source_backup(source) is None


def test_a_record_too_large_to_read_back_is_refused_before_it_is_written(tmp_path, monkeypatch):
    from daecore.daemon.relocation import copy as relocation_copy
    from daecore.private_files import create_private_directory

    backup = tmp_path / 'backup'
    create_private_directory(backup)
    monkeypatch.setattr(relocation_copy, 'RELOCATION_METADATA_MAX_BYTES', 100)
    with pytest.raises(RelocationStateError, match='size limit'):
        relocation_copy.reserve_source_backup(backup, tmp_path / 'target', journal_id='b' * 32)
    assert list(backup.iterdir()) == []
    assert not relocation_copy.relocation_record_path('b' * 32).exists()


def test_a_home_with_too_many_paths_to_list_fails_at_the_copy_and_a_listed_one_stays_readable(tmp_path):
    """The list of what removal may delete is saved before the move commits, within the one limit every
    reader uses, with room left for what later steps add; so no record is ever saved that cannot be read."""
    from daecore.daemon.relocation import copy as relocation_copy
    from daecore.operations.tree_snapshot import TreeSnapshotEntry

    source = tmp_path / 'source'
    source.mkdir()

    def entries(count):
        return tuple(TreeSnapshotEntry(f'memory/{index:06d}-' + 'x' * 80, 'file', size=3, content_sha256='0' * 64)
                     for index in range(count))

    relocation_copy.reserve_source_backup(source, tmp_path / 'target', journal_id='e' * 32)
    with pytest.raises(RelocationStateError, match='size limit'):
        relocation_copy.record_copied_payload(source, journal_id='e' * 32, entries=entries(12_000))
    assert relocation_copy.read_relocation_record('e' * 32)['removable'] is None

    record = relocation_copy.record_copied_payload(source, journal_id='e' * 32, entries=entries(9_000))
    assert len(record['removable']['paths']) > 9_000 and record['payload_bytes'] == 27_000

    def bounded(path, *, max_bytes):
        assert max_bytes == RELOCATION_METADATA_MAX_BYTES
        raw = path.read_bytes()
        assert len(raw) <= max_bytes - 64 * 1024
        return raw

    assert relocation_copy.read_relocation_record('e' * 32, read_metadata=bounded) == record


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
    # Recorded before anything is written into the copy, so the refusal changes nothing.
    with pytest.raises(RelocationStateError, match='reserved copied metadata'):
        relocation_copy.record_copied_payload(
            source, journal_id='c' * 32, entries=(),
            changes=(CopiedPathChange(relative, contents=b'forbidden'),))


def test_completed_record_remains_readable_without_source(tmp_path):
    from daecore.daemon.relocation import copy as relocation_copy

    source = tmp_path / 'source'
    source.mkdir()
    relocation_copy.reserve_source_backup(source, tmp_path / 'target', journal_id='d' * 32)
    from daecore.tree_copy import CopiedPathChange

    record = relocation_copy.record_copied_payload(
        source, journal_id='d' * 32, entries=(),
        changes=(CopiedPathChange('update-state.json', contents=b'{}'),))
    relocation_copy.mark_source_moved(source, journal_id='d' * 32)
    (source / SET_ASIDE_MARKER_NAME).unlink()
    source.rmdir()
    assert relocation_copy.read_relocation_record('d' * 32) == record


def test_oversized_destination_marker_is_refused_before_reading(tmp_path, monkeypatch):
    marker = tmp_path / SET_ASIDE_MARKER_NAME
    with marker.open('wb') as stream:
        stream.truncate(RELOCATION_METADATA_MAX_BYTES + 1)
    monkeypatch.setattr(os, 'read', lambda *_: pytest.fail('oversized marker reached read'))
    with pytest.raises(RelocationStateError, match='byte limit'):
        read_relocation_marker(tmp_path)


@pytest.mark.parametrize(('payload', 'refusal'), [
    # Nesting this deep exhausts the decoder's stack where the stack is small, and decodes to a
    # list where it is large. Either way the marker is refused, and never as an unhandled error.
    (b'[' * 50000 + b']' * 50000, 'valid JSON|root is not an object'),
    (b'{"n":' + b'9' * 5000 + b'}', 'valid JSON'),
], ids=['excessive-depth', 'overlong-integer'])
def test_deep_or_overlong_numeric_metadata_is_a_typed_refusal(tmp_path, payload, refusal):
    (tmp_path / SET_ASIDE_MARKER_NAME).write_bytes(payload)
    with pytest.raises(RelocationStateError, match=refusal):
        read_relocation_marker(tmp_path)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX FIFO')
def test_fifo_marker_is_refused_without_waiting_for_a_writer(tmp_path):
    os.mkfifo(tmp_path / SET_ASIDE_MARKER_NAME)
    with pytest.raises(RelocationStateError, match='regular file'):
        read_relocation_marker(tmp_path)
