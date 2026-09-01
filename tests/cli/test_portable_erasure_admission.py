"""Portable import passes candidate memory through the erasure authority."""
from __future__ import annotations

import pytest


def test_import_cannot_resurrect_completed_erasures(tmp_path):
    """Archive records matching a completed erasure marker are withheld.

    A record re-created with a new incarnation imports normally, and the
    dependent events and edges of a withheld record are withheld with it.
    """
    import json as _json
    from datetime import UTC, datetime

    from daecore.cli import portable_commands
    from daecore.memory.coordinates import Origin
    from daecore.memory.erasure_ledger import ErasureAuthority, ErasureTarget
    from daecore.memory.schema import MemoryRecord, TierMode, memory_id
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.key_material import derive_memory_key
    from tests._helpers.erasure import seal_erasure
    from tests._helpers.operation_authority import offline_store_operation
    from tests._helpers.records import make_created_event

    master = b'i' * 32
    dest_home = tmp_path / 'dest-home'
    dest_home.mkdir()
    created_at = datetime(2026, 8, 10, tzinfo=UTC)
    marker_at = datetime(2026, 8, 20, tzinfo=UTC)

    def _archived_record(content: str) -> MemoryRecord:
        return MemoryRecord(
            id=memory_id(content),
            content=content,
            tier_mode=TierMode.PINNED_LONG,
            origin=Origin.AUTHORED,
            origin_subtype='test',
            content_types=['observation'],
            facet_posteriors={'observation': 1.0},
            classifier_version='portable-import-test',
            tau_version='portable-import-test',
            workspace_id='default',
            created_at=created_at,
            updated_at=created_at,
            observed_at=created_at,
            zone='unanchored',
        )

    erased = _archived_record('erased before this import')
    kept = _archived_record('never erased at the destination')
    recreated = _archived_record('re-created after its erasure')
    staging = tmp_path / 'staging'
    project_dir = staging / 'projects' / 'default'
    project_dir.mkdir(parents=True)
    (project_dir / 'records.jsonl').write_text(
        ''.join(
            _json.dumps(record.to_dict(), sort_keys=True) + '\n'
            for record in (erased, kept, recreated)
        ),
        encoding='utf-8',
    )
    (project_dir / 'events.jsonl').write_text(
        ''.join(
            _json.dumps(
                make_created_event(record.id, at=created_at).to_dict(),
                sort_keys=True,
            ) + '\n'
            for record in (erased, kept, recreated)
        ),
        encoding='utf-8',
    )

    with offline_store_operation('daecore.cli.store.import.archive'):
        with ErasureAuthority.open(
            dest_home, master_key=master, create=True,
        ) as authority:
            seal_erasure(
                authority,
                [ErasureTarget(erased.id, erased.incarnation_id)],
                request_id='fg_' + 'e' * 32,
                at=marker_at,
            )
            # A marker for an older incarnation does not fence this one.
            seal_erasure(
                authority,
                [ErasureTarget(recreated.id, 'f' * 64)],
                request_id='fg_' + 'f' * 32,
                at=datetime(2026, 8, 1, tzinfo=UTC),
            )
        imported, refused = portable_commands._restore_projects(
            staging=staging,
            daecore_home=dest_home,
            dest_master=master,
            manifest={'projects': ['default']},
            force=False,
        )

    assert imported == 2
    assert refused == 1
    backend = SqlcipherBackend(
        dest_home / 'projects' / 'default',
        derive_memory_key(master),
        mode='recovery-ro',
    )
    try:
        records = backend.read_records()
        assert erased.id not in records
        assert kept.id in records
        assert recreated.id in records
        assert backend.subject_events_for_record(erased.id) == []
        assert len(backend.subject_events_for_record(kept.id)) == 1
    finally:
        backend.close()


def test_import_refuses_exact_marked_incarnations_and_scrubs_references(tmp_path):
    """Incarnation admission is independent of archived wall-clock fields."""
    import json as _json
    from datetime import UTC, datetime, timedelta

    from daecore.cli import portable_commands
    from daecore.memory.coordinates import Origin
    from daecore.memory.erasure_ledger import ErasureAuthority, ErasureTarget
    from daecore.memory.schema import MemoryRecord, TierMode, memory_id
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.key_material import derive_memory_key
    from tests._helpers.erasure import seal_erasure
    from tests._helpers.operation_authority import offline_store_operation

    master = b'j' * 32
    dest_home = tmp_path / 'dest-home'
    dest_home.mkdir()
    created_at = datetime(2026, 8, 10, tzinfo=UTC)
    marker_at = datetime(2026, 8, 20, tzinfo=UTC)

    def _archived_record(content: str) -> MemoryRecord:
        return MemoryRecord(
            id=memory_id(content),
            content=content,
            tier_mode=TierMode.PINNED_LONG,
            origin=Origin.AUTHORED,
            origin_subtype='test',
            content_types=['observation'],
            facet_posteriors={'observation': 1.0},
            classifier_version='portable-import-test',
            tau_version='portable-import-test',
            workspace_id='default',
            created_at=created_at,
            updated_at=created_at,
            observed_at=created_at,
            zone='unanchored',
        )

    timeless = _archived_record('marked row with no archived creation time')
    survivor = _archived_record('admitted survivor pointing at the refused row')
    survivor.superseded_by = timeless.id
    survivor.superseded_at = created_at + timedelta(days=1)
    survivor.invalid_at = created_at + timedelta(days=1)
    survivor.linked_memory_ids = [timeless.id]

    timeless_row = timeless.to_dict()
    timeless_row.pop('created_at', None)
    staging = tmp_path / 'staging'
    project_dir = staging / 'projects' / 'default'
    project_dir.mkdir(parents=True)
    (project_dir / 'records.jsonl').write_text(
        _json.dumps(timeless_row, sort_keys=True) + '\n'
        + _json.dumps(survivor.to_dict(), sort_keys=True) + '\n',
        encoding='utf-8',
    )

    with offline_store_operation('daecore.cli.store.import.archive'):
        with ErasureAuthority.open(
            dest_home, master_key=master, create=True,
        ) as authority:
            seal_erasure(
                authority,
                [ErasureTarget(timeless.id, timeless.incarnation_id)],
                request_id='fg_' + '1' * 32,
                at=marker_at,
            )
        imported, refused = portable_commands._restore_projects(
            staging=staging,
            daecore_home=dest_home,
            dest_master=master,
            manifest={'projects': ['default']},
            force=False,
        )

    assert imported == 1
    assert refused == 1
    backend = SqlcipherBackend(
        dest_home / 'projects' / 'default',
        derive_memory_key(master),
        mode='recovery-ro',
    )
    try:
        records = backend.read_records()
        assert timeless.id not in records
        rehydrated = records[survivor.id]
        assert rehydrated.superseded_by is None
        assert rehydrated.superseded_at is None
        assert rehydrated.linked_memory_ids == []
    finally:
        backend.close()


def test_import_fails_closed_when_the_erasure_ledger_is_unreadable(tmp_path):
    from daecore.cli import portable_commands
    from daecore.memory.erasure_ledger import (
        ErasureAuthorityError,
        erasure_ledger_path,
    )
    from tests._helpers.operation_authority import offline_store_operation

    dest_home = tmp_path / 'dest-home'
    dest_home.mkdir()
    erasure_ledger_path(dest_home).write_bytes(b'unreadable ledger bytes')
    staging = tmp_path / 'staging'
    (staging / 'projects' / 'default').mkdir(parents=True)

    with offline_store_operation('daecore.cli.store.import.archive'):
        with pytest.raises(ErasureAuthorityError):
            portable_commands._restore_projects(
                staging=staging,
                daecore_home=dest_home,
                dest_master=b'i' * 32,
                manifest={'projects': ['default']},
                force=False,
            )
