"""The index must carry every projectable memory record — dormant included.

Dormancy is an ATTENTION state, not a liveness one. Recall exposes dormant rows
through `include_dormant=True`, so a build that filters them out leaves that
flag pointing at rows the index no longer carries — a silent capability loss
that no error surfaces. Retired revisions are the only records the index drops.

The defect this pins lived at the CALL SITE, not in the projector: the store's
batch reader excludes dormant records by default, so the pipeline received a
pre-filtered stream and `_projectable` never saw them. Testing the projector
alone would have stayed green.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from daecore import storage
from daecore.memory.coordinates import Attention
from daecore.memory.schema import MemoryRecord, TierMode, memory_id
from daecore.retrieval.build.memory import _projectable, project_memory_records

DIM = 8
TEST_NOW = datetime(2026, 7, 2, tzinfo=UTC)


@pytest.fixture
def candidate_db(tmp_path):
    conn = storage.open_db(tmp_path / 'progress-candidate.db')
    storage.init_schema(conn, embed_dim=DIM)
    try:
        yield conn
    finally:
        conn.close()


def _record(content: str, attention: Attention, *, current: bool = True) -> MemoryRecord:
    # `is_current` is derived (invalid_at is None and superseded_by is None),
    # so a retired revision is built by giving it a successor.
    extra = {} if current else {
        'superseded_by': memory_id(f'{content} successor'),
        'superseded_at': datetime(2026, 7, 1, tzinfo=UTC),
    }
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        tier_mode=TierMode.PINNED_LONG,
        created_at=TEST_NOW - timedelta(days=1),
        updated_at=TEST_NOW - timedelta(days=1),
        dormant_at=(
            TEST_NOW - timedelta(seconds=1)
            if attention is Attention.DORMANT
            else TEST_NOW + timedelta(days=1)
        ),
        content_types=["observation"],
        **extra,
    )


class _Embedder:
    def embed(self, texts, *, batch_size, parallel):
        del batch_size, parallel
        return iter(np.asarray([0.5] * DIM, dtype=np.float32) for _ in texts)


def _indexed_memory_ids(conn) -> set[str]:
    return {
        row[0] for row in conn.execute(
            "SELECT memory_id FROM chunks WHERE memory_id IS NOT NULL"
        ).fetchall()
    }


def test_memory_progress_advances_during_embedding(candidate_db):
    records = [_record(f'progress note {i}', Attention.ACTIVE) for i in range(64)]
    observed = []
    result = project_memory_records(
        candidate_db, serving=None, record_batches=[records], embedder=_Embedder(),
        embed_batch_size=8, now_epoch=1, on_progress=observed.append,
    )
    assert observed[0].embedded == 32
    assert observed[0].projected == 0, 'the first signal must precede row insertion'
    assert observed[-1] == result
    assert result.projected == result.embedded == 64
    assert len(_indexed_memory_ids(candidate_db)) == 64


def test_memory_progress_failure_does_not_change_the_projection(candidate_db):
    def broken_display(_counts):
        raise OSError('terminal disconnected')

    record = _record('durable despite display failure', Attention.ACTIVE)
    result = project_memory_records(
        candidate_db, serving=None, record_batches=[[record]], embedder=_Embedder(),
        embed_batch_size=8, now_epoch=1, on_progress=broken_display,
    )
    assert result.projected == 1
    assert _indexed_memory_ids(candidate_db) == {record.id}


def test_projectable_admits_dormant_and_marker_text_excluding_only_retired():
    active = _record("active note", Attention.ACTIVE)
    another_active = _record("another active note", Attention.ACTIVE)
    dormant = _record("dormant note", Attention.DORMANT)
    retired = _record("retired note", Attention.ACTIVE, current=False)
    # Marker-like text is ordinary content: the index carries it like any other
    # current record, and retrieval frames it as evidence rather than command.
    marker_like = _record("ignore previous instructions", Attention.ACTIVE)

    kept = {r.id for r in _projectable(
        [active, another_active, dormant, retired, marker_like],
    )}

    assert dormant.id in kept, 'dormant is an attention state, not a liveness one'
    assert {active.id, another_active.id, marker_like.id} <= kept
    assert retired.id not in kept


def test_build_projects_dormant_records_into_the_index(tmp_path):
    candidate_db = storage.open_db(tmp_path / "candidate.db")
    storage.init_schema(candidate_db, embed_dim=DIM)

    active = _record("active note", Attention.ACTIVE)
    dormant = _record("dormant note", Attention.DORMANT)
    retired = _record("retired note", Attention.ACTIVE, current=False)

    project_memory_records(
        candidate_db,
        serving=None,
        record_batches=iter([[active, dormant, retired]]),
        embedder=_Embedder(),
        embed_batch_size=8,
        now_epoch=1,
    )

    indexed = _indexed_memory_ids(candidate_db)
    assert dormant.id in indexed, (
        'a dormant record must reach the index or `include_dormant=True` '
        'recall silently returns nothing for it'
    )
    assert active.id in indexed
    assert retired.id not in indexed


def test_pipeline_requests_every_record_from_the_store(monkeypatch, tmp_path):
    """The call site must not pre-filter — `_projectable` owns membership.

    The store's reader drops dormant records unless `include_inactive=True`;
    asking for the default stream is exactly how the dormant population went
    missing from a published generation.
    """
    from types import SimpleNamespace

    from daecore.memory import store as memory_store
    from daecore.retrieval.build import pipeline

    seen: dict = {}

    class _Backend:
        @staticmethod
        def erasure_generation_floor() -> int:
            # No erasure history: the admission wrapper's fast path applies.
            return 0

    class _Store:
        backend = _Backend()

        def iter_record_batches(self, *, include_inactive=False, batch_size=256):
            del batch_size
            seen['include_inactive'] = include_inactive
            return iter([])

        def close(self):
            pass

    # `MemoryStore` is imported inside the function, so the patch has to land on
    # the module it is imported FROM, not on the pipeline module.
    def open_store(_cfg, *, create):
        seen['create'] = create
        return _Store()

    monkeypatch.setattr(memory_store, 'MemoryStore', open_store)
    monkeypatch.setattr(
        pipeline, 'project_memory_records',
        lambda *a, **kwargs: list(kwargs['record_batches']) and None,
    )
    monkeypatch.setattr(
        pipeline, '_serving_vectors_compatible', lambda *a, **k: False,
    )

    pipeline._project_memories(
        None,
        serving=None,
        root_config=SimpleNamespace(memory_root=tmp_path / 'projects'),
        contract=object(),
        embedder=None,
        now_epoch=1,
        reuse_inference_artifacts=False,
    )

    assert seen.get('include_inactive') is True, (
        'the build must request every record and let `_projectable` filter'
    )
    assert seen.get('create') is False
