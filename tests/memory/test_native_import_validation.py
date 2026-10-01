"""Native-import mapping reports shared content-validation failures honestly."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from daecore.memory.native_import import (
    NativeImportReport,
    NativeMemoryChunk,
    NativeMemoryFile,
    NativeMemorySource,
)
from daecore.memory.native_import.mapping import (
    _import_chunk,
    assign_native_identities,
)
from daecore.memory.native_providers import SOURCE_CODEX
from daecore.memory.store import MemoryStore

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_invalid_native_chunk_is_not_reported_as_oversize(tmp_path) -> None:
    source_path = tmp_path / 'native'
    item_path = source_path / 'raw_memories.md'
    source = NativeMemorySource(
        kind=SOURCE_CODEX,
        path=source_path,
        files=(),
        consent_key='test-consent',
    )
    item = NativeMemoryFile(
        path=item_path,
        basename=item_path.name,
        prefix='raw',
        memory_type='observation',
    )
    chunk = NativeMemoryChunk(
        content='   ',
        index=0,
        count=1,
        chunk_hash='sha256:' + hashlib.sha256(b'   ').hexdigest(),
    )
    report = NativeImportReport()

    def source_words():
        raise AssertionError('invalid content must be refused before reading source positions')

    store = MemoryStore(SimpleNamespace(
        repo_root=tmp_path / 'project',
        memory_root=tmp_path / 'home' / '.daecore' / 'memory',
    ))

    try:
        record_id, source_uid = assign_native_identities(source, item, [chunk], [])[chunk.index]
        accepted = _import_chunk(
            store,
            source,
            item,
            chunk,
            'sha256:file',
            str(item_path),
            '2026-09-07T00:00:00Z',
            report,
            None,
            record_id=record_id,
            source_uid=source_uid,
            source_id='src_' + '1' * 32,
            reproject_unchanged=False,
            source_words=source_words,
        )

        assert accepted is False
        assert report.skipped_oversize == 0
        assert len(report.errors) == 1
        assert 'non-whitespace text' in report.errors[0]
        assert store.list_records(include_inactive=True) == []
    finally:
        store.close()
