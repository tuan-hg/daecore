"""The native importer reports shared content-validation refusals under their own cause."""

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
    (memory / 'MEMORY.md').write_text('A note whose parsed chunk arrives blank.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    config = _config(tmp_path)
    _parse_every_chunk_as(monkeypatch, '   ')

    report = import_native_memory_sources(config, [source])

    # Content a memory cannot hold is skipped until the file changes, under its own cause rather than its size.
    assert report.errors == []
    assert [item.reason for item in report.skipped] == [
        'passage 1 cannot be saved: memory content must contain non-whitespace text']
    store = MemoryStore(config)
    try:
        assert store.list_records(include_inactive=True) == []
    finally:
        store.close()
