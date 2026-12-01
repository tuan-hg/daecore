"""Hashing and decoding share one input, with owned-copy failure recovery."""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest

from daecore import source_capture
from daecore.parsers import auto, source_text_overrides


def _page(sentence: str, repeat: int = 1) -> bytes:
    return ('<!doctype html><html><body><h1>Guide</h1>' + f'<p>{sentence}</p>' * repeat + '</body></html>').encode()


ORIGINAL = _page('Original evidence in this record.')
REPLACEMENT = _page('Replacement evidence in this record.')


@pytest.mark.parametrize('frozen', [False, True])
def test_a_document_is_parsed_from_the_bytes_that_were_hashed(tmp_path, monkeypatch, frozen) -> None:
    path = tmp_path / 'guide.html'
    path.write_bytes(ORIGINAL)
    snapshot = tmp_path / 'borrowed.snapshot'
    snapshot.write_bytes(ORIGINAL)
    if frozen:
        path.write_bytes(REPLACEMENT)
    reads = []
    edits = []
    original_open = source_capture.open_checked_regular
    cut = auto.parse_sections
    extract = auto.extract_source_document

    def counted(source, **kwargs):
        reads.append(source)
        return original_open(source, **kwargs)

    def _edit_then_extract(*args, **kwargs):
        # The file changes after it was hashed and before it is decoded.
        path.write_bytes(REPLACEMENT)
        edits.append(path)
        return extract(*args, **kwargs)

    def _edit_then_cut(*args, **kwargs):
        # And again after it was decoded and before it is cut.
        path.write_bytes(REPLACEMENT)
        edits.append(path)
        return cut(*args, **kwargs)

    monkeypatch.setattr(auto, 'extract_source_document', _edit_then_extract)
    monkeypatch.setattr(auto, 'parse_sections', _edit_then_cut)
    monkeypatch.setattr(source_capture, 'open_checked_regular', counted)
    with source_text_overrides({path.resolve(): snapshot}) if frozen else nullcontext():
        outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)

    assert outcome.input_content_hash == hashlib.sha256(ORIGINAL).hexdigest()
    assert outcome.input_bytes == len(ORIGINAL)
    assert 'Original evidence' in outcome.input_text
    assert any('Original evidence' in chunk['content'] for chunk in outcome.chunks)
    assert not any('Replacement' in chunk['content'] for chunk in outcome.chunks)
    assert reads == [snapshot if frozen else path]
    assert edits == [path, path]
    assert snapshot.read_bytes() == ORIGINAL


def test_a_capture_parses_as_its_file_would_without_reading_the_file(tmp_path) -> None:
    path = tmp_path / 'guide.html'
    path.write_bytes(ORIGINAL)
    expected = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    # The file no longer holds the capture, and must not be read again.
    path.write_bytes(REPLACEMENT)
    snapshot = tmp_path / 'guide.snapshot'
    snapshot.write_bytes(ORIGINAL)
    with source_text_overrides({path: snapshot}):
        outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)

    assert outcome.chunks == expected.chunks
    assert outcome.input_content_hash == expected.input_content_hash
    assert outcome.input_text == expected.input_text
    # Bytes alone cannot say when or under what identity the original file was read.
    assert expected.input_stamp is not None and outcome.input_stamp is None


def test_a_parse_carries_the_original_files_stamp_and_a_frozen_copys_read_none(tmp_path) -> None:
    import time

    path = tmp_path / 'guide.html'
    path.write_bytes(ORIGINAL)
    hour_ago = time.time_ns() - 3_600_000_000_000
    os.utime(path, ns=(hour_ago, hour_ago))
    before = time.time_ns()
    outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    info = os.stat(path)
    stamp = outcome.input_stamp
    assert (stamp.size, stamp.mtime_ns, stamp.identity) == (len(ORIGINAL), hour_ago, source_capture.file_identity(info))
    assert stamp.read_at_ns >= before

    # A frozen copy holds the same bytes, but its own time and identity are not the original's.
    snapshot = tmp_path / 'frozen.snapshot'
    snapshot.write_bytes(ORIGINAL)
    with source_text_overrides({path.resolve(): snapshot}):
        frozen = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert frozen.input_content_hash == outcome.input_content_hash
    assert frozen.input_stamp is None


@pytest.mark.parametrize(('failure', 'cause'), [
    (PermissionError('sharing violation'), 'input_unreadable'),
    (OSError('device error'), 'input_unreadable'),
])
def test_a_read_failure_is_unreadable_with_its_cause(tmp_path, monkeypatch, failure, cause) -> None:
    from daecore.file_read import FileChangedError

    path = tmp_path / 'guide.html'
    path.write_bytes(ORIGINAL)

    def refuse(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(source_capture, 'open_checked_regular', refuse)
    outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert (outcome.disposition, outcome.cause, outcome.input_stamp) == ('unreadable', cause, None)

    def changed(*_args, **_kwargs):
        raise FileChangedError(f'{path}: source changed during capture')

    monkeypatch.setattr(source_capture, 'open_checked_regular', changed)
    assert auto.parse_auto_outcome(path, 'docs', {}, tmp_path).cause == 'input_changed'


def test_a_capture_stamps_the_opened_file_even_over_its_limit(tmp_path, monkeypatch) -> None:
    from daecore.input_budget import InputBudgetExceeded

    path = tmp_path / 'big.pdf'
    path.write_bytes(b'%PDF-1.4\n' + b'x' * 100)
    monkeypatch.setattr(source_capture, 'document_input_limit', lambda _suffix: 10)
    with pytest.raises(source_capture.SourceTooLarge) as failure:
        source_capture.capture_source(path, root=tmp_path)
    assert not isinstance(failure.value, InputBudgetExceeded)
    info = os.stat(path)
    # Even a fingerprint-only read returns the refusal, with the metadata that caused it.
    opened = failure.value.info
    assert (opened.st_size, opened.st_mtime_ns, source_capture.file_identity(opened)) == (
        info.st_size, info.st_mtime_ns, source_capture.file_identity(info))


def test_a_file_that_is_not_a_native_document_is_refused(tmp_path) -> None:
    path = tmp_path / 'guide.md'
    path.write_bytes(b'# Guide\n\nWords.\n')
    # Text and record files have readers of their own; reaching the parser with one is a fault in the caller.
    with pytest.raises(ValueError, match='native documents only'):
        auto.parse_auto_outcome(path, 'docs', {}, tmp_path)


def test_the_copy_reads_the_source_once_in_bounded_blocks_and_reuses_frozen_inputs(tmp_path, monkeypatch):
    from daecore.paths import home

    path = tmp_path / 'guide.html'
    data = _page('Original evidence in this record.', 4000)
    path.write_bytes(data)
    opened, blocks = [], []
    original_open = source_capture.open_checked_regular
    original_read = os.read
    active = set()

    @contextmanager
    def counted(source, **kwargs):
        opened.append((source, 'rb'))
        with original_open(source, **kwargs) as fd:
            active.add(fd)
            try:
                yield fd
            finally:
                active.remove(fd)

    def counted_read(fd, size):
        if fd in active:
            assert 0 < size <= 64 * 1024
        data = original_read(fd, size)
        if fd in active:
            blocks.append(len(data))
        return data

    with monkeypatch.context() as observing:
        observing.setattr(source_capture, 'open_checked_regular', counted)
        observing.setattr(os, 'read', counted_read)
        outcome = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert outcome.disposition == 'parsed' and outcome.input_bytes == len(data)
    assert [mode for source, mode in opened if source == path] == ['rb']
    assert sum(blocks) == len(data) and max(blocks) == 64 * 1024
    assert not list((home() / 'work').glob('parser-input-*'))

    frozen = tmp_path / 'borrowed.snapshot'
    frozen.write_bytes(data)
    path.write_bytes(REPLACEMENT)
    opened.clear()
    with monkeypatch.context() as observing, source_text_overrides({path.resolve(): frozen}):
        observing.setattr(source_capture, 'open_checked_regular', counted)
        observing.setattr(os, 'read', counted_read)
        outcome = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert outcome.input_content_hash == hashlib.sha256(data).hexdigest()
    assert outcome.disposition == 'parsed' and frozen.read_bytes() == data
    assert not [source for source, _mode in opened if source == path or source.parent.name.startswith('parser-input-')]


def test_a_failed_cut_releases_its_input_and_restores_reads(tmp_path, monkeypatch):
    from daecore.parsers import resolve_source_path
    from daecore.paths import home

    path = tmp_path / 'guide.html'
    path.write_bytes(ORIGINAL)

    def failed(*_args):
        assert resolve_source_path(path) != path.resolve()
        path.write_bytes(REPLACEMENT)
        raise RuntimeError('cut failed after capture')

    with monkeypatch.context() as fault:
        fault.setattr(auto, 'parse_sections', failed)
        with pytest.raises(RuntimeError, match='cut failed'):
            auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert resolve_source_path(path) == path.resolve()
    assert not list((home() / 'work').glob('parser-input-*'))
    retry = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert retry.disposition == 'parsed'
    assert any('Replacement' in chunk['content'] for chunk in retry.chunks)


def test_a_partial_copy_failure_rejects_the_input_and_releases_the_copy(tmp_path, monkeypatch):
    import errno

    from daecore.parsers import resolve_source_path
    from daecore.paths import home

    path = tmp_path / 'guide.html'
    data = _page('Evidence remains in the source.', 4000)
    path.write_bytes(data)
    original_open = Path.open

    class FailedWrite:
        def __init__(self, handle):
            self.handle = handle
            self.name = handle.name

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self.handle.__exit__(*exc)

        def write(self, block):
            self.handle.write(block[:128])
            raise OSError(errno.ENOSPC, 'no space for the rest of the copy')

    def open_with_full_disk(source, *args, **kwargs):
        handle = original_open(source, *args, **kwargs)
        return FailedWrite(handle) if source.name == 'payload' and source.parent.name.startswith('parser-input-') else handle

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'open', open_with_full_disk)
        outcome = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert outcome.disposition == 'unreadable'
    assert outcome.chunks == [] and outcome.input_content_hash is None
    assert path.read_bytes() == data and resolve_source_path(path) == path.resolve()
    assert not list((home() / 'work').glob('parser-input-*'))
    assert auto.parse_auto_outcome(path, 'data', {}, tmp_path).disposition == 'parsed'


def test_cleanup_failure_preserves_the_parse_and_the_collector_can_retry(tmp_path, monkeypatch):
    from daecore.operation_files import WorkArea
    from daecore.paths import home

    path = tmp_path / 'guide.html'
    path.write_bytes(ORIGINAL)
    original_unlink = Path.unlink
    blocked = []
    cut = auto.parse_sections

    def collect_during_parse(*args, **kwargs):
        [group] = (home() / 'work').glob('parser-input-*')
        results = WorkArea(home()).collect()
        assert any(result.path == group and result.status == 'deferred' for result in results)
        assert (group / 'payload').read_bytes() == ORIGINAL
        return cut(*args, **kwargs)

    def busy_copy(source, *args, **kwargs):
        if source.name == 'payload' and source.parent.name.startswith('parser-input-'):
            blocked.append(source)
            raise PermissionError('a reader still has the copy open')
        return original_unlink(source, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'unlink', busy_copy)
        fault.setattr(auto, 'parse_sections', collect_during_parse)
        outcome = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert blocked
    assert outcome.disposition == 'parsed'
    assert outcome.input_content_hash == hashlib.sha256(ORIGINAL).hexdigest()
    [group] = (home() / 'work').glob('parser-input-*')
    assert (group / 'payload').read_bytes() == ORIGINAL
    results = WorkArea(home()).collect()
    assert any(result.path == group and result.status == 'removed' for result in results)
    assert not group.exists() and path.read_bytes() == ORIGINAL


@pytest.mark.parametrize('edit', ['append', 'overwrite'])
def test_editing_a_document_during_capture_rejects_the_copy_and_allows_a_retry(tmp_path, monkeypatch, edit):
    from daecore.parsers import resolve_source_path
    from daecore.paths import home

    path = tmp_path / 'guide.html'
    data = _page('Original evidence in this record.', 4000)
    path.write_bytes(data)
    original_open = Path.open

    original_read = os.read
    changed = False

    def editing_read(fd, size):
        nonlocal changed
        block = original_read(fd, size)
        if not changed:
            changed = True
            stamp = path.stat()
            with original_open(path, 'ab' if edit == 'append' else 'r+b') as writer:
                writer.write(b'<p>Replaced evidence in this record.</p>')
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
        return block

    with monkeypatch.context() as fault:
        fault.setattr(os, 'read', editing_read)
        outcome = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert outcome.disposition == 'unreadable'
    assert outcome.chunks == [] and outcome.input_content_hash is None and outcome.input_bytes is None
    assert resolve_source_path(path) == path.resolve()
    assert not list((home() / 'work').glob('parser-input-*'))
    retry = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert retry.disposition == 'parsed'
    assert retry.input_content_hash == hashlib.sha256(path.read_bytes()).hexdigest()
