"""Tests for daecore.memory.inventory: aggregate reporting and record listing."""
from __future__ import annotations

import types
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daecore.memory import MemoryRecord, MemoryState, MemoryStore, MemoryTier
from daecore.memory.inventory import filter_memory_records, memory_inventory_report

NOW = datetime(2026, 7, 14, tzinfo=UTC)


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(_config(tmp_path))


def _record(
    id_: str,
    *,
    content: str = 'content',
    tier: MemoryTier = MemoryTier.LONG,
    content_type: str | None = 'trap',
    epistemic_class: str | None = 'agent_authored',
    workspace_id: str | None = 'ws-daecore',
    state: MemoryState = MemoryState.ACTIVE,
    metadata: dict | None = None,
    created_at: datetime = NOW,
) -> MemoryRecord:
    return MemoryRecord(
        id=id_,
        content=content,
        tier=tier,
        content_type=content_type,
        epistemic_class=epistemic_class,
        workspace_id=workspace_id,
        state=state,
        metadata=metadata or {},
        created_at=created_at,
        updated_at=created_at,
    )


class _FakeStore:
    """Minimal store double exposing only what memory_inventory_report reads.

    A real ``MemoryStore.save_record`` backfills a ``None`` content_type from
    ``record.types`` at validation time (verified empirically: a directly
    constructed record with ``content_type=None`` comes back as
    ``'observation'`` after a save/list round-trip), so a real store cannot
    be used to exercise the residual-bucket ('other' / '(unattributed)')
    path. This double bypasses that write-side policy so the aggregation
    function's own 'other' / '(unattributed)' defaulting is tested
    directly, and it also has neither `backend` nor `records_path`, so the
    storage-size resolver's graceful-omission path is exercised too.
    """

    def __init__(self, records: list[MemoryRecord]) -> None:
        self._records = records

    def list_records(self, *, include_inactive: bool = False) -> list[MemoryRecord]:
        return list(self._records)


def test_memory_inventory_report_aggregates_a_real_store(store: MemoryStore) -> None:
    store.save_record(_record(
        'm1', content_type='trap', tier=MemoryTier.LONG,
        epistemic_class='agent_authored', workspace_id='ws-daecore',
        metadata={'scanner_flagged': True}, created_at=NOW - timedelta(days=1),
    ))
    store.save_record(_record(
        'm2', content_type='decision', tier=MemoryTier.SHORT,
        epistemic_class='imported', workspace_id='ws-other',
        created_at=NOW - timedelta(days=10),
    ))
    store.save_record(_record(
        'm3', content_type='trap', tier=MemoryTier.LONG,
        epistemic_class='generated_synth', workspace_id='ws-daecore',
        state=MemoryState.SUPERSEDED,
        metadata={'scanner_unavailable': True}, created_at=NOW - timedelta(days=2),
    ))

    report = memory_inventory_report(store, now=NOW)

    assert report['totals'] == {'total_records': 3, 'active_records': 2}
    assert report['by_type'] == {'trap': 2, 'decision': 1}
    assert report['by_tier'] == {'long': 2, 'short': 1}
    assert report['by_lifecycle'] == {'active': 2, 'superseded': 1}
    # agent_authored -> written, imported -> imported, generated_synth -> derived
    # (memory_class_for_epistemic — the same bridge server/tools/recall.py uses).
    assert report['by_class'] == {'written': 1, 'imported': 1, 'derived': 1}
    # Unregistered ws-ids bucket under the raw id (still real attribution).
    assert report['by_workspace'] == {'ws-daecore': 2, 'ws-other': 1}
    assert report['safety'] == {'flagged': 1, 'unavailable': 1}
    assert report['temporal']['created_last_7d'] == 2  # m1 (1d) + m3 (2d); m2 is 10d old
    assert report['temporal']['oldest_created_at'] is not None
    assert report['temporal']['newest_created_at'] is not None
    # A freshly-provisioned JSONL store has a resolvable records file.
    assert report['storage']['bytes'] is not None
    assert report['storage']['name'] is not None


def test_memory_inventory_report_buckets_none_fields_as_residual() -> None:
    fake = _FakeStore([
        _record('m1', content_type=None, workspace_id=None),
        _record('m2', content_type='trap', workspace_id='ws-daecore'),
    ])

    report = memory_inventory_report(fake, now=NOW)

    assert report['by_type'] == {'other': 1, 'trap': 1}
    assert report['by_workspace'] == {'(unattributed)': 1, 'ws-daecore': 1}
    # _FakeStore exposes neither `backend` nor `records_path` -- resolution
    # must degrade to None rather than raise (optional per the CLI spec).
    assert report['storage'] == {'name': None, 'bytes': None}


def test_memory_inventory_report_active_records_matches_lifecycle_active_bucket() -> None:
    # totals.active_records must equal by_lifecycle['active'], not the wider
    # budget.py ACTIVE_RETRIEVAL_STATES (active/candidate/decayed) set -- an
    # inventory's headline number must match the breakdown shown beside it.
    fake = _FakeStore([
        _record('m1', state=MemoryState.ACTIVE),
        _record('m2', state=MemoryState.CANDIDATE),
        _record('m3', state=MemoryState.DECAYED),
    ])

    report = memory_inventory_report(fake, now=NOW)

    assert report['totals'] == {'total_records': 3, 'active_records': 1}


def test_workspace_buckets_use_registry_display_names(tmp_path: Path) -> None:
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    register_workspace(WorkspaceEntry(
        workspace_id='ws-daecore', display_name='daecore',
        root_path=str(tmp_path / 'daecore'),
    ))
    records = [
        _record('m1', workspace_id='ws-daecore'),
        _record('m2', workspace_id='ws-unregistered'),
        _record('m3', workspace_id=None),
    ]

    report = memory_inventory_report(_FakeStore(records), now=NOW)
    assert report['by_workspace'] == {
        'daecore': 1, 'ws-unregistered': 1, '(unattributed)': 1,
    }

    # The filter matches the bucket label (display name), the raw ws-id, and
    # the unattributed sentinel.
    assert {r['id'] for r in filter_memory_records(records, workspace='daecore')} == {'m1'}
    assert {r['id'] for r in filter_memory_records(records, workspace='ws-daecore')} == {'m1'}
    assert {r['id'] for r in filter_memory_records(records, workspace='(unattributed)')} == {'m3'}


def test_filter_memory_records_by_type() -> None:
    records = [
        _record('m1', content_type='trap'),
        _record('m2', content_type='decision'),
        _record('m3', content_type='trap'),
    ]

    rows = filter_memory_records(records, content_type='trap')

    assert {row['id'] for row in rows} == {'m1', 'm3'}
    assert all(row['content_type'] == 'trap' for row in rows)


def test_filter_memory_records_by_flagged() -> None:
    records = [
        _record('m1', metadata={'scanner_flagged': True}),
        _record('m2', metadata={}),
        _record('m3', metadata={'scanner_flagged': False}),
    ]

    rows = filter_memory_records(records, flagged=True)

    assert [row['id'] for row in rows] == ['m1']
    assert rows[0]['flagged'] is True


def test_filter_memory_records_sorts_newest_first_and_respects_limit() -> None:
    records = [
        _record('old', created_at=NOW - timedelta(days=5)),
        _record('newest', created_at=NOW),
        _record('mid', created_at=NOW - timedelta(days=2)),
    ]

    rows = filter_memory_records(records, limit=2)

    assert [row['id'] for row in rows] == ['newest', 'mid']


def test_filter_memory_records_limit_none_returns_every_match() -> None:
    records = [_record(f'm{i}', created_at=NOW - timedelta(days=i)) for i in range(5)]

    rows = filter_memory_records(records, limit=None)

    assert len(rows) == 5


def test_filter_memory_records_summary_truncated_to_160_chars() -> None:
    long_content = 'x' * 500
    records = [_record('m1', content=long_content)]

    rows = filter_memory_records(records)

    assert len(rows[0]['summary']) == 160
    assert rows[0]['summary'] == long_content[:160]


def test_filter_memory_records_short_content_summary_not_padded() -> None:
    records = [_record('m1', content='short')]

    rows = filter_memory_records(records)

    assert rows[0]['summary'] == 'short'
