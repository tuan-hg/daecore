"""One-shot v1→v2 backfill migration: idempotent, defaults-populated, atomic."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from daecore.memory.migrations.migration_v2 import migrate_records_to_v2
from daecore.memory.schema import MEMORY_SCHEMA_VERSION


def _write_records(jsonl_path: Path, records: list[dict]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open('w', encoding='utf-8') as fh:
        for r in records:
            fh.write(json.dumps(r) + '\n')


def _read_records(jsonl_path: Path) -> list[dict]:
    with jsonl_path.open('r', encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_v1_records_get_v2_fields_after_migration(tmp_path: Path) -> None:
    records = tmp_path / 'records.jsonl'
    _write_records(records, [{
        'schema_version': 1, 'id': 'm1', 'content': 'x', 'tier': 'long',
        'state': 'active', 'types': ['trap'],
        'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
        'metadata': {'_daecore_provenance': 'observed_runtime'},
    }])
    counters = migrate_records_to_v2(records)
    assert counters['migrated'] == 1
    rec = _read_records(records)[0]
    assert rec['schema_version'] == MEMORY_SCHEMA_VERSION
    assert rec['content_type'] == 'trap'
    assert rec['lifecycle_state'] == 'active'
    assert rec['memory_kind'] == 'semantic'


def test_v2_records_are_idempotent(tmp_path: Path) -> None:
    records = tmp_path / 'records.jsonl'
    _write_records(records, [{
        'schema_version': 1, 'id': 'm1', 'content': 'x', 'tier': 'long',
        'state': 'active', 'types': ['observation'],
        'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
        'metadata': {},
    }])
    migrate_records_to_v2(records)  # first run
    counters = migrate_records_to_v2(records)  # second run
    assert counters['migrated'] == 0
    assert counters['already_v2'] == 1


def test_v2_records_with_missing_coordinates_are_normalized(tmp_path: Path) -> None:
    records = tmp_path / 'records.jsonl'
    _write_records(records, [{
        'schema_version': 2, 'id': 'm1', 'content': 'x', 'tier': 'long',
        'state': 'active', 'types': ['trap'],
        'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
        'metadata': {},
        'content_type': None,
        'action_vector': None,
        'memory_kind': None,
        'observed_at': None,
    }])
    counters = migrate_records_to_v2(records)
    rec = _read_records(records)[0]
    assert counters == {'migrated': 1, 'already_v2': 0}
    assert rec['schema_version'] == MEMORY_SCHEMA_VERSION
    assert rec['content_type'] == 'trap'
    assert rec['action_vector'] == 'guard'
    assert rec['memory_kind'] == 'semantic'
    assert rec['observed_at'] == '2026-04-01T00:00:00Z'


def test_legacy_refuted_provenance_routes_to_lifecycle_refuted(tmp_path: Path) -> None:
    records = tmp_path / 'records.jsonl'
    _write_records(records, [{
        'schema_version': 1, 'id': 'm1', 'content': 'x', 'tier': 'long',
        'state': 'active', 'types': ['observation'],
        'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
        'metadata': {'_daecore_provenance': 'refuted'},
    }])
    migrate_records_to_v2(records)
    rec = _read_records(records)[0]
    assert rec['lifecycle_state'] == 'refuted'
    assert rec['epistemic_class'] != 'refuted'


def test_legacy_refuted_epistemic_field_routes_to_lifecycle_refuted(tmp_path: Path) -> None:
    records = tmp_path / 'records.jsonl'
    _write_records(records, [{
        'schema_version': 1, 'id': 'm1', 'content': 'x', 'tier': 'long',
        'state': 'active', 'types': ['observation'],
        'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
        'metadata': {},
        'epistemic_class': 'refuted',
    }])
    migrate_records_to_v2(records)
    rec = _read_records(records)[0]
    assert rec['lifecycle_state'] == 'refuted'
    assert rec['epistemic_class'] == 'imported'


def test_migration_preserves_record_id(tmp_path: Path) -> None:
    records = tmp_path / 'records.jsonl'
    _write_records(records, [{
        'schema_version': 1, 'id': 'mem_keep_me', 'content': 'x', 'tier': 'long',
        'state': 'active', 'types': ['observation'],
        'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
        'metadata': {},
    }])
    migrate_records_to_v2(records)
    rec = _read_records(records)[0]
    # memory_id is identity — must not change across migration
    assert rec['id'] == 'mem_keep_me'


def test_migration_atomic_via_temp_sidecar(tmp_path: Path) -> None:
    records = tmp_path / 'records.jsonl'
    _write_records(records, [{
        'schema_version': 1, 'id': 'm1', 'content': 'x', 'tier': 'long',
        'state': 'active', 'types': ['observation'],
        'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
        'metadata': {},
    }])
    migrate_records_to_v2(records)
    # The .v2tmp sidecar is cleaned up on success
    sidecar = records.parent / 'records.jsonl.v2tmp'
    assert not sidecar.exists()


def test_migration_skips_missing_file_cleanly(tmp_path: Path) -> None:
    """A missing records.jsonl yields a no-op result, not an error."""
    records = tmp_path / 'records.jsonl'
    # File does not exist
    counters = migrate_records_to_v2(records)
    assert counters == {'migrated': 0, 'already_v2': 0}


def test_migration_handles_empty_lines(tmp_path: Path) -> None:
    """Blank lines in the JSONL are skipped, not counted."""
    records = tmp_path / 'records.jsonl'
    records.parent.mkdir(parents=True, exist_ok=True)
    with records.open('w', encoding='utf-8') as fh:
        fh.write(json.dumps({
            'schema_version': 1, 'id': 'm1', 'content': 'x', 'tier': 'long',
            'state': 'active', 'types': ['observation'],
            'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
            'metadata': {},
        }) + '\n')
        fh.write('\n')  # blank line
        fh.write('   \n')  # whitespace-only line
    counters = migrate_records_to_v2(records)
    assert counters['migrated'] == 1


def test_migration_rejects_future_schema_version(tmp_path: Path) -> None:
    records = tmp_path / 'records.jsonl'
    _write_records(records, [{
        'schema_version': 99, 'id': 'future', 'content': 'x', 'tier': 'long',
        'state': 'active', 'types': ['observation'],
        'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
        'metadata': {},
    }])
    original_content = records.read_text()

    with pytest.raises(ValueError, match='Unsupported memory record schema_version'):
        migrate_records_to_v2(records)

    assert records.read_text() == original_content
    assert not (records.parent / 'records.jsonl.v2tmp').exists()


def test_migration_failure_leaves_original_untouched(tmp_path: Path, monkeypatch) -> None:
    """If the rewrite errors mid-stream, original is restored and sidecar cleaned."""
    records = tmp_path / 'records.jsonl'
    _write_records(records, [{
        'schema_version': 1, 'id': 'm1', 'content': 'x', 'tier': 'long',
        'state': 'active', 'types': ['observation'],
        'created_at': '2026-04-01T00:00:00Z', 'updated_at': '2026-04-01T00:00:00Z',
        'metadata': {},
    }])
    original_content = records.read_text()

    # Force os.replace to fail
    import daecore.memory.migrations.migration_v2 as migration_v2_module

    def bad_replace(*args, **kwargs):
        raise OSError("simulated rename failure")
    monkeypatch.setattr(migration_v2_module.os, 'replace', bad_replace)

    with pytest.raises(OSError, match='simulated rename'):
        migrate_records_to_v2(records)

    # Original file unchanged
    assert records.read_text() == original_content
    # Sidecar cleaned up
    sidecar = records.parent / 'records.jsonl.v2tmp'
    assert not sidecar.exists()
