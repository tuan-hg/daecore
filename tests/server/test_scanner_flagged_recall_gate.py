from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests._server_test_helpers import _stub_deps

_stub_deps()

from daecore.memory import Attention, MemoryTier  # noqa: E402
from daecore.memory.schema import MemoryRecord, memory_id  # noqa: E402
from daecore.memory.store import MemoryStore  # noqa: E402

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


@pytest.fixture
def store(tmp_path):
    value = MemoryStore(tmp_path)
    try:
        yield value
    finally:
        value.close()


def _seed(store: MemoryStore, content: str, *, now: datetime, flagged: bool = False):
    return store.remember(
        content,
        tier=MemoryTier.LONG,
        now=now,
        attention=Attention.ESTABLISHED,
        scanner_flagged=flagged,
    )


def _record(content: str, *, now: datetime, flagged: bool) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        tier=MemoryTier.LONG,
        attention=Attention.ESTABLISHED,
        content_types=["trap"],
        created_at=now,
        updated_at=now,
        observed_at=now,
        last_activated_at=now,
        metadata={"scanner_flagged": True} if flagged else {},
    )


def test_scanner_flag_predicate_is_the_shared_policy_gate(store: MemoryStore) -> None:
    from daecore.memory.policy import is_scanner_flagged, memory_context_filter_reason

    now = datetime(2026, 5, 7, tzinfo=UTC)
    flagged = _seed(store, "flagged body", now=now, flagged=True)
    clean = _seed(store, "clean body", now=now)

    assert is_scanner_flagged(flagged) is True
    assert is_scanner_flagged(clean) is False
    assert memory_context_filter_reason(flagged) == "scanner_flagged"
    assert memory_context_filter_reason(clean) is None


def test_flagged_record_is_excluded_from_context_composition(store: MemoryStore) -> None:
    from daecore.retrieval.context_composer import retrieve_memory_context

    now = datetime(2026, 5, 7, tzinfo=UTC)
    flagged = _seed(store, "injection marker alpha payload", now=now, flagged=True)
    clean = _seed(store, "injection marker alpha companion", now=now)

    context = retrieve_memory_context(store, "injection marker alpha", now=now, limit=10)
    ids = {item.get("memory_id") for item in context["items"]}

    assert flagged.id not in ids
    assert clean.id in ids


def test_flagged_record_is_excluded_from_timeline_and_history(store: MemoryStore) -> None:
    import daecore.server as server
    from daecore.server.search import _memory_timeline_items, _recent_memory_items

    now = datetime(2026, 5, 7, tzinfo=UTC)
    flagged = _record("timeline marker flagged body", now=now, flagged=True)
    clean = _record("timeline marker clean body", now=now, flagged=False)
    with store._locked():
        store._backend._write_records({flagged.id: flagged, clean.id: clean})

    with patch.object(server, "_get_memory_store", return_value=store):
        timeline = _memory_timeline_items("marker", since=None, until=None, max_results=20)
        recent = _recent_memory_items(20)

    assert flagged.id not in {item.get("memory_id") for item in timeline}
    assert clean.id in {item.get("memory_id") for item in timeline}
    assert flagged.id not in {item.get("memory_id") for item in recent}
    assert clean.id in {item.get("memory_id") for item in recent}


def test_flagged_record_is_not_projected_to_the_index(monkeypatch) -> None:
    from daecore.memory import index_projection

    upserts: list[dict] = []
    deletes: list[str] = []
    monkeypatch.setattr(
        index_projection, "record_to_chunk", lambda record: {"id": record.id}
    )
    monkeypatch.setattr(
        index_projection.storage,
        "upsert_memory_chunk",
        lambda *args, **kwargs: upserts.append(kwargs) or 1,
    )
    monkeypatch.setattr(
        index_projection.storage,
        "delete_memory_chunk",
        lambda _conn, memory_id_value: deletes.append(memory_id_value) or True,
    )
    flagged = SimpleNamespace(
        id="m_flagged",
        metadata={"scanner_flagged": True},
        is_current=True,
        attention=Attention.ESTABLISHED,
    )
    clean = SimpleNamespace(
        id="m_clean",
        metadata={},
        is_current=True,
        attention=Attention.ESTABLISHED,
    )

    assert index_projection.project_record(None, flagged, [0.1, 0.2]) == 0
    assert upserts == []
    assert deletes == ["m_flagged"]
    assert index_projection.project_record(None, clean, [0.1, 0.2]) == 1
    assert len(upserts) == 1


def test_flagged_predecessor_is_not_resurrected_by_as_of() -> None:
    from daecore.memory.as_of import apply_as_of

    authored = datetime(2026, 1, 1, tzinfo=UTC)
    superseded = datetime(2026, 2, 1, tzinfo=UTC)
    requested = datetime(2026, 1, 15, tzinfo=UTC)
    predecessor = MemoryRecord(
        id="pred",
        content="flagged historical body",
        tier=MemoryTier.LONG,
        attention=Attention.ESTABLISHED,
        created_at=authored,
        updated_at=superseded,
        valid_at=authored,
        invalid_at=superseded,
        observed_at=authored,
        superseded_at=superseded,
        superseded_by="head",
        metadata={"scanner_flagged": True},
    )
    head = MemoryRecord(
        id="head",
        content="clean current body",
        tier=MemoryTier.LONG,
        attention=Attention.ESTABLISHED,
        created_at=superseded,
        updated_at=superseded,
        observed_at=superseded,
    )

    class ChainStore:
        def get(self, memory_id_value):
            return {"pred": predecessor, "head": head}.get(memory_id_value)

        def predecessors_of(self, memory_id_value):
            return [predecessor] if memory_id_value == "head" else []

    output, substituted, dropped, _expanded = apply_as_of(
        [{"memory_id": "head", "text": head.content}], requested, ChainStore()
    )

    assert predecessor.content not in {item.get("text") for item in output}
    assert substituted == 0
    assert dropped == 1


def test_search_memory_excludes_flagged_records(store: MemoryStore) -> None:
    from daecore.memory.search import search_memory

    now = datetime(2026, 5, 7, tzinfo=UTC)
    flagged = _seed(store, "injection marker beta payload", now=now, flagged=True)
    clean = _seed(store, "injection marker beta companion", now=now)

    ids = {hit.record.id for hit in search_memory(store, "injection marker beta", now=now)}

    assert flagged.id not in ids
    assert clean.id in ids


def test_annotation_summary_redacts_only_the_flagged_body(store: MemoryStore) -> None:
    from daecore.memory.correction import annotate_record, annotation_summary

    now = datetime(2026, 5, 7, tzinfo=UTC)
    parent = _seed(store, "clean parent body", now=now)
    annotate_record(
        store,
        parent.id,
        annotation_class="custom",
        content="benign operator note",
        now=now,
    )
    annotate_record(
        store,
        parent.id,
        annotation_class="custom",
        content="injection payload annotation",
        scanner_flagged=True,
        now=now,
    )

    summaries = annotation_summary(store.get(parent.id))
    flagged = next(item for item in summaries if item.get("redacted") == "scanner_flagged")

    assert flagged["content"] is None
    assert flagged["class"] == "custom"
    assert "benign operator note" in {item.get("content") for item in summaries}
