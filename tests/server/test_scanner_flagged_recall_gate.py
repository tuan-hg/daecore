"""Content-safety recall gate.

A memory whose body the content scanner matched is stamped
``metadata.scanner_flagged`` at write time. These tests assert the READ paths
honor that stamp: a flagged record is withheld from every agent-facing recall
surface (the composer funnel that backs recall_memory/brief/facet recalls, plus
the timeline and history browses) even when it is ACTIVE and validated. It
surfaces only through the operator review path. ``scanner_unavailable`` is a
softer signal and is deliberately NOT gated.
"""
from __future__ import annotations

import tempfile
import types
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from tests._server_test_helpers import _stub_deps

_stub_deps()

from daecore.memory import MemoryState, MemoryStore, MemoryTier  # noqa: E402


def _config(root):
    return types.SimpleNamespace(repo_root=root)


def _seed(store, content, *, now, flagged=False):
    """Write an ACTIVE record so nothing but the scanner flag can explain its
    absence from a recall surface (a CANDIDATE would be dropped by the recency
    browse for an unrelated reason and make the gate assertion vacuous)."""
    return store.remember(
        content, tier=MemoryTier.LONG, now=now,
        state=MemoryState.ACTIVE, scanner_flagged=flagged,
    )


def test_scanner_flagged_predicate_and_policy_reason():
    from daecore.memory.policy import is_scanner_flagged, memory_context_filter_reason

    now = datetime(2026, 5, 7, tzinfo=UTC)
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(_config(Path(td)))
        flagged = store.remember(
            "flagged body", tier=MemoryTier.LONG, now=now, scanner_flagged=True
        )
        clean = store.remember("clean body", tier=MemoryTier.LONG, now=now)

        assert is_scanner_flagged(flagged) is True
        assert is_scanner_flagged(clean) is False
        assert memory_context_filter_reason(flagged) == "scanner_flagged"
        assert memory_context_filter_reason(clean) is None


def test_flagged_excluded_from_retrieve_memory_context():
    # Covers the single composer funnel that backs recall_memory / brief / facet
    # recalls / salience / eval (context_composer._memory_filter_reason).
    from daecore.retrieval.context_composer import retrieve_memory_context

    now = datetime(2026, 5, 7, tzinfo=UTC)
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(_config(Path(td)))
        flagged = _seed(store, "injection marker alpha payload", now=now, flagged=True)
        clean = _seed(store, "injection marker alpha companion", now=now)

        ctx = retrieve_memory_context(store, "injection marker alpha", now=now, limit=10)
        ids = {it.get("memory_id") for it in ctx.get("items", [])}

        assert flagged.id not in ids
        assert clean.id in ids  # positive control: the query matches; only the flag hides it


def test_flagged_excluded_from_timeline_and_history():
    import daecore.server as _s
    from daecore.memory.schema import MemoryRecord, memory_id
    from daecore.server.search import _memory_timeline_items, _recent_memory_items

    now = datetime(2026, 5, 7, tzinfo=UTC)
    with tempfile.TemporaryDirectory() as td:
        cfg = _config(Path(td))
        store = MemoryStore(cfg)

        def _write(content, *, flagged):
            # Seed an ACTIVE record directly (the recency browse reads only active
            # records; `remember` lands a CANDIDATE), stamping scanner_flagged so
            # the ONLY difference between the two records is the scanner verdict.
            rec = MemoryRecord(
                id=memory_id(content), content=content, tier=MemoryTier.LONG,
                state=MemoryState.ACTIVE, source="test", types=["trap"], scope=None,
                created_at=now, updated_at=now, observed_at=now, last_activated_at=now,
                content_type="trap", epistemic_class="agent_authored",
                validation_status="unverified",
                metadata={"scanner_flagged": True} if flagged else {},
            )
            with store._locked():
                existing = store._backend._read_records()
                existing[rec.id] = rec
                store._backend._write_records(existing)
            return rec

        flagged = _write("timeline marker flagged body", flagged=True)
        clean = _write("timeline marker clean body", flagged=False)

        with patch.object(_s, "_get_config", return_value=cfg):
            timeline = _memory_timeline_items(
                "marker", since=None, until=None, max_results=20
            )
            timeline_ids = {it.get("memory_id") for it in timeline}
            assert flagged.id not in timeline_ids
            assert clean.id in timeline_ids  # positive control: only the flag hides it

            history = _recent_memory_items(20)
            history_ids = {it.get("memory_id") for it in history}
            assert flagged.id not in history_ids
            assert clean.id in history_ids  # positive control


def test_flagged_record_not_projected_to_index(monkeypatch):
    """The write-path projector withholds a scanner-flagged record from the index —
    the chokepoint that closes every index-backed recall channel, covering the
    incremental drain path the read-surface tests above do not exercise."""
    from daecore.memory import index_projection

    upserts: list = []
    monkeypatch.setattr(
        index_projection, "record_to_chunk", lambda r: {"id": getattr(r, "id", None)}
    )
    monkeypatch.setattr(
        index_projection.storage, "upsert_memory_chunk",
        lambda *a, **kw: upserts.append(kw) or 1,
    )

    flagged = types.SimpleNamespace(id="m_flagged", metadata={"scanner_flagged": True})
    clean = types.SimpleNamespace(id="m_clean", metadata={})

    assert index_projection.project_record(None, flagged, [0.1, 0.2]) == 0
    assert upserts == []  # a flagged body never enters the index
    assert index_projection.project_record(None, clean, [0.1, 0.2]) == 1
    assert len(upserts) == 1  # a clean record projects normally


def test_flagged_predecessor_not_resurrected_by_as_of():
    """A scanner-flagged predecessor must not be substituted into a result slot by
    a historical (as_of) read: when it is the only version current at the query
    time, the row is dropped rather than resurrected with flagged content."""
    from daecore.memory import as_of as _as_of
    from daecore.memory.schema import MemoryRecord

    t0 = datetime(2026, 1, 1, tzinfo=UTC)   # predecessor authored
    t1 = datetime(2026, 2, 1, tzinfo=UTC)   # head authored / predecessor superseded
    at = datetime(2026, 1, 15, tzinfo=UTC)  # only the predecessor was current at `at`

    def _rec(rid, content, *, created, superseded_at, superseded_by, flagged, state):
        return MemoryRecord(
            id=rid, content=content, tier=MemoryTier.LONG, state=state,
            source="test", types=["trap"], scope=None,
            created_at=created, updated_at=created, observed_at=created,
            last_activated_at=created, superseded_at=superseded_at,
            superseded_by=superseded_by, content_type="trap",
            epistemic_class="agent_authored", validation_status="unverified",
            metadata={"scanner_flagged": True} if flagged else {},
        )

    pred = _rec("pred", "flagged historical body", created=t0, superseded_at=t1,
                superseded_by="head", flagged=True, state=MemoryState.SUPERSEDED)
    head = _rec("head", "clean current body", created=t1, superseded_at=None,
                superseded_by=None, flagged=False, state=MemoryState.ACTIVE)

    class _ChainStore:
        def get(self, mid):
            return {"pred": pred, "head": head}.get(mid)

        def predecessors_of(self, mid):
            return [pred] if mid == "head" else []

    items = [{"memory_id": "head", "text": "clean current body", "lifecycle_state": "active"}]
    out, substituted, dropped, expanded = _as_of.apply_as_of(items, at, _ChainStore())

    texts = [it.get("text") for it in out]
    assert "flagged historical body" not in texts  # flagged predecessor withheld
    assert dropped == 1  # only the flagged version was current at `at` → dropped
    assert substituted == 0


def test_wal_overlay_carries_scanner_flag_off_pending_write():
    """recall_memory's WAL overlay skips a flagged pending write by keying on the
    `scanner_flagged` field _to_searcher_row carries off the memtable row. Pin that
    carry — the load-bearing half the overlay's row.get('scanner_flagged') skip
    depends on (the overlay consumer itself is covered in test_server_memory_tools)."""
    from daecore.store.write_queue import _to_searcher_row

    flagged = _to_searcher_row(
        {"chunk_id": "m_flagged", "content": "injection body",
         "_daecore_scanner_flagged": True}
    )
    clean = _to_searcher_row({"chunk_id": "m_clean", "content": "ordinary body"})

    assert flagged["scanner_flagged"] is True
    assert clean["scanner_flagged"] is False


def test_search_memory_excludes_scanner_flagged():
    """search_memory is the source-level gate for the lexical recall paths that
    bypass the composer filter — the CLI `memory search` / `brief` renderers and
    the as_of / eval scans. A flagged ACTIVE record matching the query is never
    returned, so those surfaces can neither render nor reinforce it."""
    from daecore.memory.search import search_memory

    now = datetime(2026, 5, 7, tzinfo=UTC)
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(_config(Path(td)))
        flagged = _seed(store, "injection marker beta payload", now=now, flagged=True)
        clean = _seed(store, "injection marker beta companion", now=now)

        ids = {h.record.id for h in search_memory(store, "injection marker beta", now=now)}

        assert flagged.id not in ids
        assert clean.id in ids  # positive control: the query matches; only the flag hides it


def test_annotation_summary_redacts_scanner_flagged_annotation():
    """A scanner-flagged annotation is withheld from recall even when its parent
    record is clean: annotation_summary drops the flagged body (class + timestamp
    kept) so a flagged annotation riding a clean record cannot leak through the
    recall surfaces (`_memory_item` / the server formatter) that render it."""
    from daecore.memory.correction import annotate_record, annotation_summary

    now = datetime(2026, 5, 7, tzinfo=UTC)
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(_config(Path(td)))
        rec = store.remember(
            "clean parent body", tier=MemoryTier.LONG, now=now, state=MemoryState.ACTIVE,
        )
        annotate_record(store, rec.id, annotation_class="custom",
                        content="benign operator note", now=now)
        annotate_record(store, rec.id, annotation_class="custom",
                        content="injection payload annotation", scanner_flagged=True, now=now)

        summary = annotation_summary(store.get(rec.id))
        contents = {s.get("content") for s in summary}
        flagged_entry = next(s for s in summary if s.get("redacted") == "scanner_flagged")

        assert "injection payload annotation" not in contents  # flagged body withheld
        assert flagged_entry["content"] is None
        assert flagged_entry["class"] == "custom"  # non-content signal preserved
        assert "benign operator note" in contents  # the clean annotation still surfaces
