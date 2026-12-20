"""A native document is decoded from the one copy its capture hashed, and the copy never outlives its decoder."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from daecore import source_capture
from tests.indexing.test_file_ingest import _ingest, _workspaces

pytestmark = pytest.mark.usefixtures('held_decoder', 'index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _page(sentence: str, repeat: int = 1) -> bytes:
    return ('<!doctype html><html><body><h1>Guide</h1>' + f'<p>{sentence}</p>' * repeat + '</body></html>').encode()


ORIGINAL = _page('Original evidence in this record.')
REPLACEMENT = _page('Replacement evidence in this record.')


def _stored(root: Path) -> list[str]:
    from contextlib import closing

    from daecore.config import load_config
    from daecore.storage.index import connections
    from daecore.storage.index.payloads import hydrate_text_rows

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        rows = conn.execute("SELECT id, content_ref FROM chunks WHERE source_path = 'docs/guide.html'").fetchall()
        return [row['content'] for row in hydrate_text_rows(conn, rows)]


def _copies() -> list[Path]:
    from daecore.paths import home

    return list((home() / 'work').glob('parser-input-*'))


def test_a_document_is_decoded_from_the_bytes_that_were_hashed(tmp_path, monkeypatch):
    from daecore import document_extraction

    root = _workspaces(tmp_path, **{'ws-a': {'guide.html': REPLACEMENT}})['ws-a']
    path = root / 'docs' / 'guide.html'
    path.write_bytes(ORIGINAL)
    decode = document_extraction.decode
    edits = []

    def edit_then_decode(copy, **kwargs):
        # The file changes after it was captured and before its copy is decoded.
        path.write_bytes(REPLACEMENT)
        edits.append(copy)
        return decode(copy, **kwargs)

    monkeypatch.setattr(document_extraction, 'decode', edit_then_decode)
    result = _ingest(root, 'guide.html')

    assert result.action == 'indexed'
    assert result.row.stored_fingerprint == hashlib.sha256(ORIGINAL).hexdigest()
    [copy] = edits
    assert copy != path and not copy.exists()
    passages = _stored(root)
    assert any('Original evidence' in text for text in passages)
    assert not any('Replacement' in text for text in passages)


def test_the_copy_is_released_after_a_read_and_after_a_failed_one(tmp_path, monkeypatch):
    from daecore import document_extraction

    root = _workspaces(tmp_path, **{'ws-a': {'guide.html': ORIGINAL}})['ws-a']
    assert _copies() == []
    (root / 'docs' / 'guide.html').write_bytes(REPLACEMENT)

    def failed(copy, **_kwargs):
        assert copy.read_bytes() == REPLACEMENT
        raise RuntimeError('decoding failed after capture')

    with monkeypatch.context() as fault:
        fault.setattr(document_extraction, 'decode', failed)
        result = _ingest(root, 'guide.html')
    assert (result.action, result.cause) == ('attempt', 'unknown:RuntimeError')
    assert _copies() == []
    # The last good passages stay until a read succeeds.
    assert any('Original evidence' in text for text in _stored(root))
    assert _ingest(root, 'guide.html').action == 'indexed'
    assert any('Replacement evidence' in text for text in _stored(root))
    assert _copies() == []


def test_a_copy_that_fails_part_way_records_an_attempt_and_is_released(tmp_path, monkeypatch):
    import errno

    root = _workspaces(tmp_path, **{'ws-a': {'other.md': b'# Other\n\nWords.\n'}})['ws-a']
    path = root / 'docs' / 'guide.html'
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
        result = _ingest(root, 'guide.html')
    assert (result.action, result.cause) == ('attempt', 'input_unreadable')
    assert path.read_bytes() == data and _copies() == []
    assert _ingest(root, 'guide.html').action == 'indexed'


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


@pytest.mark.parametrize('persistent', [False, True])
def test_run_retries_changed_documents_with_fresh_exclusive_copies(tmp_path, monkeypatch, persistent):
    from daecore.file_read import FileChangedError
    from daecore.retrieval import file_ingest

    root = _workspaces(tmp_path, **{'ws-a': {'guide.html': ORIGINAL}})['ws-a']
    (root / 'docs' / 'guide.html').write_bytes(REPLACEMENT)
    capture = file_ingest.capture_source
    attempts = []

    def changing(path, *, destination, **kwargs):
        assert 'x' in destination.mode
        copy = Path(destination.name)
        if attempts:
            assert not attempts[0].exists()
        attempts.append(copy)
        if persistent or len(attempts) == 1:
            destination.write(b'partial bytes')
            raise FileChangedError('source changed')
        return capture(path, destination=destination, **kwargs)

    monkeypatch.setattr(file_ingest, 'capture_source', changing)
    with file_ingest.FileRun('ws-a') as run:
        result = _ingest(root, 'guide.html', run=run)
        first, second = attempts
        assert first.parent == second.parent and first != second
        assert not second.exists() and list(first.parent.iterdir()) == []
        assert (result.action, result.cause) == (('attempt', 'input_changed') if persistent else ('indexed', None))
        expected = ORIGINAL if persistent else REPLACEMENT
        assert result.row.stored_fingerprint == hashlib.sha256(expected).hexdigest()
    assert not first.parent.parent.exists()
