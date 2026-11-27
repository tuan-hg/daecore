"""Hashing and extraction share one input, with owned-copy failure recovery."""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest

from daecore import source_capture
from daecore.parsers import auto, builtin, source_text_overrides


@pytest.mark.parametrize('frozen', [False, True])
@pytest.mark.parametrize(('filename', 'original', 'extractor'), [
    ('guide.md', '# Guide\n\n## First\n\nOriginal words in the file.\n', 'parse_sections'),
    ('lessons.md', '## 2026-01-01\n\n- TRAP: Original words in the file.\n', 'parse_dated_entries'),
    ('incidents.md', '## 2026-01-01 — Incident\n\n- **Fix:** Original words in the file.\n', 'parse_dated_incidents'),
    ('2026-01-01-guide.md', '# Guide\n\n## First\n\nOriginal words in the file.\n', 'parse_titled_sections'),
    ('guide.txt', 'Original words in the file.\n', 'parse_plaintext_blocks'),
])
def test_a_text_document_is_parsed_from_the_bytes_that_were_hashed(
    tmp_path, monkeypatch, frozen, filename, original, extractor,
) -> None:
    path = tmp_path / filename
    path.write_bytes(original.encode('utf-8'))
    extract = getattr(builtin, extractor)
    snapshot = tmp_path / 'borrowed.snapshot'
    snapshot.write_bytes(original.encode('utf-8'))
    if frozen:
        path.write_bytes(original.replace('Original', 'Replacement').encode('utf-8'))
    reads = []
    edits = []
    original_open = source_capture.open_checked_regular

    def counted(source, **kwargs):
        reads.append(source)
        return original_open(source, **kwargs)

    def _edit_then_extract(*args, **kwargs):
        # The file changes after it was hashed and before it is chunked.
        path.write_bytes(original.replace('Original', 'Replacement').encode('utf-8'))
        edits.append(path)
        return extract(*args, **kwargs)

    monkeypatch.setattr(builtin, extractor, _edit_then_extract)
    monkeypatch.setattr(source_capture, 'open_checked_regular', counted)
    with source_text_overrides({path.resolve(): snapshot}) if frozen else nullcontext():
        outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)

    assert outcome.input_content_hash == hashlib.sha256(original.encode('utf-8')).hexdigest()
    assert outcome.input_text == original
    assert any('Original words' in chunk['content'] for chunk in outcome.chunks)
    assert not any('Replacement' in chunk['content'] for chunk in outcome.chunks)
    assert reads == [snapshot if frozen else path]
    assert edits == [path]
    assert 'input_text' not in outcome.to_dict()
    assert 'Original words' not in str(outcome.to_dict())


def test_a_capture_parses_as_its_file_would_without_reading_the_file(tmp_path, monkeypatch) -> None:
    path = tmp_path / 'guide.md'
    data = b'# Guide\n\n## First\n\nOriginal words in the file.\n'
    path.write_bytes(data)
    expected = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    # The file no longer holds the capture, and must not be read again.
    path.write_bytes(b'# Other\n\nReplacement words.\n')
    reads = []
    original_open = Path.open

    def counted(source, *args, **kwargs):
        reads.append(source)
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', counted)
    outcome = auto.parse_auto_capture(path, data, 'docs', {}, tmp_path)

    assert reads == []
    assert outcome.chunks == expected.chunks
    assert outcome.input_content_hash == expected.input_content_hash
    assert outcome.input_text == expected.input_text
    # Bytes alone cannot say when or under what identity the original file was read.
    assert expected.input_stamp is not None and outcome.input_stamp is None
    with pytest.raises(ValueError, match='not a text document'):
        auto.parse_auto_capture(tmp_path / 'rows.jsonl', b'{}\n', 'docs', {}, tmp_path)


@pytest.mark.parametrize(('filename', 'data'), [
    ('guide.md', b'# Guide\n\nOriginal words in the file.\n'),
    ('rows.csv', b'name,value\nalpha,the first row\n'),
])
def test_a_parse_carries_the_original_files_stamp_and_a_frozen_copys_read_none(tmp_path, filename, data) -> None:
    import time

    path = tmp_path / filename
    path.write_bytes(data)
    hour_ago = time.time_ns() - 3_600_000_000_000
    os.utime(path, ns=(hour_ago, hour_ago))
    before = time.time_ns()
    outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    info = os.stat(path)
    stamp = outcome.input_stamp
    assert (stamp.size, stamp.mtime_ns, stamp.identity) == (len(data), hour_ago, source_capture.file_identity(info))
    assert stamp.read_at_ns >= before

    # A frozen copy holds the same bytes, but its own time and identity are not the original's.
    snapshot = tmp_path / 'frozen.snapshot'
    snapshot.write_bytes(data)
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

    path = tmp_path / 'guide.md'
    path.write_bytes(b'# Guide\n\nWords.\n')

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


def test_crlf_and_a_byte_order_mark_decode_as_a_text_read_would(tmp_path) -> None:
    path = tmp_path / 'notes.txt'
    path.write_bytes('\ufeffline one\r\nline two\rline three\n'.encode() + b'bad byte: \xff')
    outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)

    assert outcome.input_text == path.read_text(encoding='utf-8', errors='replace')
    assert outcome.input_text == '\ufeffline one\nline two\nline three\nbad byte: \ufffd'


@pytest.mark.parametrize('frozen', [False, True])
@pytest.mark.parametrize(('filename', 'body', 'extractor'), [
    ('rows.jsonl', '{"title":"entry","body":"Original evidence in this record."}\n', 'parse_jsonl_records_outcome'),
    ('rows.ndjson', '{"body":"Original evidence in this record."}\n', 'parse_jsonl_records_outcome'),
    ('rows.csv', 'title,body\nentry,Original evidence in this record.\n', 'parse_csv_records_outcome'),
    ('doc.json', '{"title":"entry","body":"Original evidence in this record."}\n', 'parse_json_document_outcome'),
    ('run.log', 'INFO Original evidence in this record.\n', 'parse_plaintext_blocks'),
])
def test_record_fingerprint_and_parsed_text_cannot_come_from_different_file_versions(
    tmp_path, monkeypatch, frozen, filename, body, extractor,
) -> None:
    path = tmp_path / filename
    original = body.encode('utf-8')
    replacement = body.replace('Original', 'Replacement').encode('utf-8')
    path.write_bytes(original)
    snapshot = tmp_path / 'borrowed.snapshot'
    snapshot.write_bytes(original)
    if frozen:
        path.write_bytes(replacement)
    extract = getattr(builtin, extractor)

    def changed_before_parse(*args, **kwargs):
        path.write_bytes(replacement)
        return extract(*args, **kwargs)

    monkeypatch.setattr(builtin, extractor, changed_before_parse)
    with source_text_overrides({path.resolve(): snapshot}) if frozen else nullcontext():
        outcome = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert outcome.input_content_hash == hashlib.sha256(original).hexdigest()
    assert outcome.input_bytes == len(original) and outcome.input_text is None
    assert outcome.chunks
    assert any('Original evidence' in chunk['content'] for chunk in outcome.chunks)
    assert not any('Replacement' in chunk['content'] for chunk in outcome.chunks)
    assert snapshot.read_bytes() == original


def test_record_copy_reads_the_source_once_in_bounded_blocks_and_reuses_frozen_inputs(tmp_path, monkeypatch):
    from daecore.paths import home

    path = tmp_path / 'rows.jsonl'
    data = b'{"body":"Original evidence in this record."}\n' * 2000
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
    assert outcome.records_emitted == 2000 and outcome.input_bytes == len(data)
    assert [mode for source, mode in opened if source == path] == ['rb']
    assert sum(blocks) == len(data) and max(blocks) == 64 * 1024
    assert not list((home() / 'work').glob('parser-input-*'))

    frozen = tmp_path / 'borrowed.snapshot'
    frozen.write_bytes(data)
    path.write_bytes(b'{"body":"Different live bytes."}\n')
    opened.clear()
    with monkeypatch.context() as observing, source_text_overrides({path.resolve(): frozen}):
        observing.setattr(source_capture, 'open_checked_regular', counted)
        observing.setattr(os, 'read', counted_read)
        outcome = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert outcome.input_content_hash == hashlib.sha256(data).hexdigest()
    assert outcome.records_emitted == 2000 and frozen.read_bytes() == data
    assert not [source for source, _mode in opened if source == path or source.parent.name.startswith('parser-input-')]


@pytest.mark.parametrize(('filename', 'data', 'extractor'), [
    ('rows.jsonl', b'{"body":"Evidence remains in the source."}\n', 'parse_jsonl_records_outcome'),
    ('guide.txt', b'Evidence remains in the source.\n', 'parse_plaintext_blocks'),
])
def test_a_failed_extractor_releases_its_input_and_restores_reads(
    tmp_path, monkeypatch, filename, data, extractor,
):
    from daecore.parsers import read_source_text, resolve_source_path
    from daecore.paths import home

    path = tmp_path / filename
    path.write_bytes(data)

    def failed(*_args):
        if filename == 'rows.jsonl':
            assert resolve_source_path(path) != path.resolve()
        path.write_bytes(data.replace(b'Evidence', b'Replacement'))
        raise RuntimeError('extractor failed after capture')

    with monkeypatch.context() as fault:
        fault.setattr(builtin, extractor, failed)
        with pytest.raises(RuntimeError, match='extractor failed'):
            auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert resolve_source_path(path) == path.resolve()
    assert not list((home() / 'work').glob('parser-input-*'))
    assert read_source_text(path) == data.replace(b'Evidence', b'Replacement').decode()
    retry = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert retry.disposition == 'parsed'
    assert any('Replacement' in chunk['content'] for chunk in retry.chunks)
    if filename == 'rows.jsonl':
        assert retry.records_emitted == 1


def test_a_partial_copy_failure_rejects_the_input_and_releases_the_copy(tmp_path, monkeypatch):
    import errno

    from daecore.parsers import resolve_source_path
    from daecore.paths import home

    path = tmp_path / 'rows.jsonl'
    data = b'{"body":"Evidence remains in the source."}\n' * 2000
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
    assert auto.parse_auto_outcome(path, 'data', {}, tmp_path).records_emitted == 2000


def test_cleanup_failure_preserves_the_parse_and_the_collector_can_retry(tmp_path, monkeypatch):
    from daecore.operation_files import WorkArea
    from daecore.paths import home

    path = tmp_path / 'rows.jsonl'
    data = b'{"body":"Evidence remains in the source."}\n'
    path.write_bytes(data)
    original_unlink = Path.unlink
    blocked = []
    extract = builtin.parse_jsonl_records_outcome

    def collect_during_parse(*args, **kwargs):
        [group] = (home() / 'work').glob('parser-input-*')
        results = WorkArea(home()).collect()
        assert any(result.path == group and result.status == 'deferred' for result in results)
        assert (group / 'payload').read_bytes() == data
        return extract(*args, **kwargs)

    def busy_copy(source, *args, **kwargs):
        if source.name == 'payload' and source.parent.name.startswith('parser-input-'):
            blocked.append(source)
            raise PermissionError('a reader still has the copy open')
        return original_unlink(source, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'unlink', busy_copy)
        fault.setattr(builtin, 'parse_jsonl_records_outcome', collect_during_parse)
        outcome = auto.parse_auto_outcome(path, 'data', {}, tmp_path)
    assert blocked
    assert outcome.records_emitted == 1
    assert outcome.input_content_hash == hashlib.sha256(data).hexdigest()
    [group] = (home() / 'work').glob('parser-input-*')
    assert (group / 'payload').read_bytes() == data
    results = WorkArea(home()).collect()
    assert any(result.path == group and result.status == 'removed' for result in results)
    assert not group.exists() and path.read_bytes() == data


@pytest.mark.parametrize('edit', ['append', 'overwrite'])
def test_editing_a_record_during_capture_rejects_the_copy_and_allows_a_retry(tmp_path, monkeypatch, edit):
    import os

    from daecore.parsers import resolve_source_path
    from daecore.paths import home

    path = tmp_path / 'rows.jsonl'
    data = b'{"body":"Original evidence in this record."}\n' * 2000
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
                writer.write(b'{"body":"Replaced evidence in this record."}\n')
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
    assert retry.records_emitted == 2000 + (edit == 'append')
    assert retry.input_content_hash == hashlib.sha256(path.read_bytes()).hexdigest()
