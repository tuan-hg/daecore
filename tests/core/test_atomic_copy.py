"""Atomic copies remain bounded and never publish a changing source."""
import os
from pathlib import Path

import pytest

from daecore._atomic_file import atomic_copy_file
from daecore.file_replace import LONG_WAIT_S
from tests._helpers.scanner import only_windows_refuses


@pytest.mark.parametrize('mutate', [False, True])
def test_copy_streams_one_stable_source_and_preserves_previous_destination(tmp_path, monkeypatch, mutate):
    source, destination = tmp_path / 'source', tmp_path / 'destination'
    source.write_bytes(b'copy block\n' * 20000)
    expected = source.read_bytes()
    destination.write_bytes(b'previous complete file')
    read = os.read
    read_bytes = Path.read_bytes
    reads = []

    def observe(fd, size):
        reads.append(size)
        if mutate and len(reads) == 1:
            with source.open('ab') as stream:
                stream.write(b'changed')
        return read(fd, size)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'read', observe)
        patch.setattr(Path, 'read_bytes', lambda path:
                      pytest.fail('copy buffered the whole source') if path == source else read_bytes(path))
        assert atomic_copy_file(source, destination) is not mutate
    assert reads and max(reads) <= 64 * 1024
    assert sum(reads) == len(expected)
    assert destination.read_bytes() == (b'previous complete file' if mutate else expected)


@only_windows_refuses
@pytest.mark.parametrize('stuck', [False, True])
def test_a_copy_waits_as_long_as_an_undo_deserves(tmp_path, scanner, stuck):
    source, destination = tmp_path / 'source', tmp_path / 'destination'
    source.write_bytes(b'saved')
    destination.write_bytes(b'previous complete file')
    scanner.stuck = stuck
    scanner.open(destination, lets='read write')
    assert atomic_copy_file(source, destination) is not stuck
    assert scanner.waited == pytest.approx(LONG_WAIT_S) if stuck else 0 < scanner.waited < 1
    scanner.close()
    assert destination.read_bytes() == (b'previous complete file' if stuck else b'saved')


def test_created_private_descriptor_cannot_be_redirected_by_a_later_name_swap(tmp_path, monkeypatch):
    from daecore.operation_files import publication

    source, destination, protected = (tmp_path / name for name in ('source', 'destination', 'protected'))
    source.write_bytes(b'private payload')
    destination.write_bytes(b'previous complete file')
    protected.write_bytes(b'protected bytes')
    create = publication.open_private
    substituted = []

    def swap(path, **kwargs):
        fd = create(path, **kwargs)
        if path.name.startswith('atomic-file-'):
            path.replace(tmp_path / 'opened-original')
            path.hardlink_to(protected)
            substituted.append(path)
        return fd

    monkeypatch.setattr(publication, 'open_private', swap)
    assert atomic_copy_file(source, destination) is False
    assert protected.read_bytes() == b'protected bytes'
    assert destination.read_bytes() == b'previous complete file'
    assert substituted and substituted[0].read_bytes() == b'protected bytes'
