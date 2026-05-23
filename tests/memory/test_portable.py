"""Portable generated-memory export/import behavior."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.memory import MemoryEventType, MemoryStore
from daecore.memory.portable import (
    PortableImportError,
    export_portable_archive,
    import_portable_archive,
)


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def test_export_writes_records_only_jsonl_and_normalizes_local_paths(tmp_path):
    config = _config(tmp_path)
    repo_file = config.repo_root / 'docs' / 'lesson.md'
    memory_file = config.memory_root / 'records.jsonl'
    store = MemoryStore(config)
    record = store.remember(
        f'Investigated {repo_file} and durable state in {memory_file}',
        scope=str(config.repo_root),
        evidence={'file': str(repo_file)},
        metadata={'memory_file': str(memory_file)},
    )

    archive = tmp_path / 'portable.jsonl'
    result = export_portable_archive(config, archive)

    text = archive.read_text(encoding='utf-8')
    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert result.records_exported == 1
    assert len(lines) == 1
    assert lines[0]['id'] == record.id
    assert 'content' in lines[0]
    assert 'event_type' not in lines[0]
    assert 'source_id' not in lines[0]
    assert str(config.repo_root) not in text
    assert str(config.memory_root) not in text
    assert '${REPO_ROOT}' in text
    assert '${DAECORE_MEMORY_HOME}' in text


def test_import_restores_records_and_rebases_portable_paths(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    source_record = MemoryStore(source).remember(
        f'Use {source.repo_root / "docs" / "lesson.md"} during review',
        scope=str(source.repo_root),
        evidence={'file': str(source.repo_root / 'docs' / 'lesson.md')},
    )
    archive = tmp_path / 'portable.jsonl'
    export_portable_archive(source, archive)

    result = import_portable_archive(dest, archive)

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert result.records_imported == 1
    assert len(records) == 1
    imported = records[0]
    assert imported.id == source_record.id
    assert imported.scope == str(dest.repo_root)
    assert str(dest.repo_root / 'docs' / 'lesson.md') in imported.content
    assert imported.evidence['file'] == str(dest.repo_root / 'docs' / 'lesson.md')


def test_import_refuses_non_empty_store_without_force(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    MemoryStore(source).remember('portable source memory')
    MemoryStore(dest).remember('existing destination memory')
    archive = tmp_path / 'portable.jsonl'
    export_portable_archive(source, archive)

    with pytest.raises(PortableImportError, match='non-empty'):
        import_portable_archive(dest, archive)

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert [record.content for record in records] == ['existing destination memory']


def test_force_import_replaces_records_and_clears_sidecars(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    source_record = MemoryStore(source).remember('portable replacement memory')
    dest_store = MemoryStore(dest)
    existing = dest_store.remember('existing destination memory')
    dest_store.append_event_type(existing.id, MemoryEventType.USED, reason='old event')
    dest_store.edges_path.write_text('{"id":"stale-edge"}\n', encoding='utf-8')
    archive = tmp_path / 'portable.jsonl'
    export_portable_archive(source, archive)

    result = import_portable_archive(dest, archive, force=True)

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert result.replaced_existing is True
    assert [record.id for record in records] == [source_record.id]
    assert [record.content for record in records] == ['portable replacement memory']
    assert dest_store.events_path.read_text(encoding='utf-8') == ''
    assert dest_store.edges_path.read_text(encoding='utf-8') == ''


def test_import_refuses_pending_app_wal_without_force(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    MemoryStore(source).remember('portable source memory')
    archive = tmp_path / 'portable.jsonl'
    export_portable_archive(source, archive)
    home = dest.memory_root.parent
    home.mkdir(parents=True, exist_ok=True)
    (home / 'write_queue.wal.jsonl').write_text(
        json.dumps({
            'id': 'pending-1',
            'content': 'acked pending memory',
            'types': ['observation'],
        }) + '\n',
        encoding='utf-8',
    )

    with pytest.raises(PortableImportError, match='pending write queue'):
        import_portable_archive(dest, archive)

    assert (home / 'write_queue.wal.jsonl').exists()


def test_force_import_clears_pending_app_wal_so_old_memories_cannot_replay(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    MemoryStore(source).remember('portable replacement memory')
    archive = tmp_path / 'portable.jsonl'
    export_portable_archive(source, archive)
    home = dest.memory_root.parent
    home.mkdir(parents=True, exist_ok=True)
    (home / 'write_queue.wal.jsonl').write_text(
        json.dumps({
            'id': 'pending-1',
            'content': 'stale pending memory',
            'types': ['observation'],
        }) + '\n',
        encoding='utf-8',
    )
    (home / 'write_queue.wal.tombstone').write_text('old-flushed\n', encoding='utf-8')

    import_portable_archive(dest, archive, force=True)

    assert not (home / 'write_queue.wal.jsonl').exists()
    assert not (home / 'write_queue.wal.tombstone').exists()
    assert [record.content for record in MemoryStore(dest).list_records()] == [
        'portable replacement memory',
    ]
