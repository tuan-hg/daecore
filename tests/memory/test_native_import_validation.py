"""The native importer reports shared content-validation failures honestly."""

from __future__ import annotations

import pytest

from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.store import MemoryStore
from tests._helpers.native_import import _config, _grant_consent, _parse_every_chunk_as, _wire_home

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_invalid_native_chunk_is_not_reported_as_oversize(tmp_path, monkeypatch) -> None:
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    (memory / 'raw_memories.md').write_text('A note whose parsed chunk arrives blank.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    config = _config(tmp_path)
    _parse_every_chunk_as(monkeypatch, '   ')

    def outline_document(*_args, **_kwargs):
        raise AssertionError('invalid content must be refused before reading source positions')

    monkeypatch.setattr('daecore.documents.outline.outline_document', outline_document)

    report = import_native_memory_sources(config, [source], classifier=None)

    assert report.skipped_oversize == 0
    assert len(report.errors) == 1
    assert 'non-whitespace text' in report.errors[0]
    store = MemoryStore(config)
    try:
        assert store.list_records(include_inactive=True) == []
    finally:
        store.close()
