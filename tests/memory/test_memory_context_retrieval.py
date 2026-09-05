"""Store-side memory retrieval: the stage that runs BEFORE composition.

`retrieve_memory_context` applies lifecycle revalidation against the live
record, unions the pending-projection outbox, and accounts every drop. It is
not part of the retrieval-closed Composer, and it never re-sorts the order the
retrieval stack handed it.
"""
from __future__ import annotations

import tempfile
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.memory.search import MemorySearchHit
from daecore.memory.store import MemoryStore
from daecore.retrieval.context_composer import retrieve_memory_context


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


def _utc_now() -> datetime:
    """Attention is a stored deadline compared against the wall clock, so a
    test that wants a specific state anchors on the real clock."""
    from daecore.memory.schema import utc_now
    return utc_now()


class RankPreservationTests(unittest.TestCase):
    """Rank-preservation regression: the memory channel carries the hybrid
    stack's final order, labels its score identity, records per-item drop
    dispositions, and earns no lifecycle credit for what it delivers."""

    def _hybrid_hits(self, store, ids_scores):
        return [
            MemorySearchHit(record=store.get(mid), score=score,
                            reasons=[f'hybrid={score:.4f}'])
            for mid, score in ids_scores
        ]

    def test_hybrid_order_is_carried_not_resorted(self):
        # Three records returned by the hybrid stack in an order that
        # CONTRADICTS both raw score order and any lifecycle composite — the
        # delivered order must match the hybrid order exactly.
        from unittest.mock import patch
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(_config(Path(td)))
            ids = []
            for i in range(3):
                rec = store.remember(f"ranking fact number {i}", now=now).record
                ids.append(rec.id)
            hybrid_order = [(ids[1], 0.42), (ids[2], 0.91), (ids[0], 0.10)]
            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                return_value=self._hybrid_hits(store, hybrid_order),
            ):
                context = retrieve_memory_context(
                    store, 'ranking fact', limit=5,
                    searcher=object(), query_embedding=[0.0],
                )
        delivered = [item['memory_id'] for item in context['items']]
        self.assertEqual(delivered, [ids[1], ids[2], ids[0]])
        self.assertEqual([item['rank'] for item in context['items']], [1, 2, 3])
        self.assertEqual(context['ranking_pipeline'], 'memory_hybrid')
        self.assertEqual(context['score_kind'], 'hybrid_fused')
        self.assertFalse(context['degraded'])
        self.assertIsNone(context['degradation_reason'])
        for item in context['items']:
            self.assertNotIn('composite_score', item)
            self.assertEqual(item['score_kind'], 'hybrid_fused')

    def test_hybrid_call_threads_only_the_window(self):
        # Reactive search is lossless across attention states, so there is no
        # membership posture left to thread: the hybrid call carries the
        # window and nothing else, and lifecycle gating stays with the caller
        # (the index row may lag the record by one outbox hop).
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(_config(Path(td)))
            captured = {}

            def fake_hits(searcher, s, query, emb, **kwargs):
                captured.update(kwargs)
                return []

            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                side_effect=fake_hits,
            ):
                retrieve_memory_context(
                    store, 'q', limit=3,
                    searcher=object(), query_embedding=[0.0],
                    include_dormant=False,
                )
        self.assertEqual(sorted(captured), ['limit'])
        self.assertEqual(captured['limit'], 3)

    def test_lexical_fallback_is_labeled_degraded(self):
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(_config(Path(td)))
            store.remember("fallback fact about widgets", now=now)
            context = retrieve_memory_context(store, 'fallback widgets', limit=5)
        self.assertEqual(context['ranking_pipeline'], 'memory_lexical_fallback')
        self.assertEqual(context['score_kind'], 'lexical_overlap')
        self.assertTrue(context['degraded'])
        self.assertEqual(context['degradation_reason'], 'searcher_unavailable')
        for item in context['items']:
            self.assertEqual(item['score_kind'], 'lexical_overlap')

    def test_dropped_items_carry_reason_for_log_reconstruction(self):
        # Disposition substrate: every hit the store-side stage rejects
        # appears in `dropped` with its disposition, so a query-log read
        # reconstructs the exclusion without re-running retrieval. The
        # hybrid stack has no lifecycle state, so post-hydration records the
        # exclusions. Gate on the seeded clock; wall time dormants every row.
        from unittest.mock import patch
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(_config(Path(td)))
            ids = []
            for i in range(3):
                ids.append(store.remember(f"widget fact number {i}", now=now).record.id)
            # Dormancy is derived from the record's own events at read time,
            # so the sleeping record is one CREATED long enough ago for its
            # deadline to have passed, not a fresh record with a back-dated
            # deadline stamped on it.
            sleeping = store.remember(
                "dormant widget fact stays out", now=now - timedelta(days=40),
            ).record
            hybrid = [(sleeping.id, 0.95), *((mid, 0.9) for mid in ids)]
            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                return_value=self._hybrid_hits(store, hybrid),
            ):
                context = retrieve_memory_context(
                    store, 'widget fact', limit=2,
                    searcher=object(), query_embedding=[0.0],
                    include_dormant=False, now=now,
                )
        self.assertEqual(len(context['items']), 2)
        reasons = {d['memory_id']: d['drop_reason'] for d in context['dropped']}
        self.assertEqual(reasons.get(sleeping.id), 'dormant')
        self.assertEqual(context['filtered_reasons'], {'dormant': 1})
        self.assertIn('over_limit', reasons.values())

    def test_retrieval_is_read_only_and_earns_no_lifecycle_credit(self):
        # Retrieval carries no write intent: delivering context must not
        # renew the delivered records. Only the trusted post-flush delivery
        # acknowledgement may commit lifecycle credit.
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(_config(Path(td)))
            ids = []
            for i in range(3):
                rec = store.remember(f"gadget fact number {i}", now=now).record
                ids.append(rec.id)
            before = {
                mid: (
                    store.get(mid).dormant_at,
                    store.get(mid).dormancy_basis_event_id,
                    store.get(mid).auto_long_until,
                )
                for mid in ids
            }
            context = retrieve_memory_context(store, 'gadget fact', limit=2)
            self.assertTrue(context['items'])
            for mid in ids:
                record = store.get(mid)
                after = (
                    record.dormant_at,
                    record.dormancy_basis_event_id,
                    record.auto_long_until,
                )
                self.assertEqual(after, before[mid], mid)

    def test_pending_projection_rows_survive_a_full_hybrid_window(self):
        # A projection backlog must never starve an acknowledged write: when
        # hybrid hits alone fill the window, the primary TAIL is trimmed and
        # the pending row keeps a delivered slot (append position, labeled).
        from unittest.mock import patch
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(_config(Path(td)))
            ids = []
            for i in range(3):
                rec = store.remember(f"anchor fact number {i}", now=now).record
                ids.append(rec.id)
            pending_rec = store.remember("anchor fact just acknowledged", now=now).record
            store.pending_projection_records = (
                lambda *, limit=None: [store.get(pending_rec.id)]
            )
            hybrid_order = [(ids[0], 0.9), (ids[1], 0.8), (ids[2], 0.7)]
            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                return_value=self._hybrid_hits(store, hybrid_order),
            ):
                context = retrieve_memory_context(
                    store, 'anchor fact', limit=3,
                    searcher=object(), query_embedding=[0.0],
                )
        delivered = [item['memory_id'] for item in context['items']]
        self.assertEqual(delivered, [ids[0], ids[1], pending_rec.id])
        self.assertEqual([item['rank'] for item in context['items']], [1, 2, 3])
        self.assertTrue(context['items'][-1].get('pending_projection'))
        reasons = {d['memory_id']: d['drop_reason'] for d in context['dropped']}
        self.assertEqual(reasons.get(ids[2]), 'over_limit')
        self.assertNotIn(pending_rec.id, reasons)

    def test_a_pending_backlog_cannot_evict_the_ranked_channel(self):
        # The reservation protects acknowledged writes; it does not outrank
        # scored evidence. While comparable indexed results exist, a backlog
        # may take at most `limit - 1` slots, so one slot always carries the
        # relevance order. The earlier behavior here gave the whole window to
        # pending rows, turning a recall into unscored writes whenever the
        # outbox reached the window size.
        from unittest.mock import patch
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(_config(Path(td)))
            hit_rec = store.remember("beacon fact indexed", now=now).record
            pending_ids = []
            for i in range(3):
                rec = store.remember(f"beacon fact acknowledged {i}", now=now).record
                pending_ids.append(rec.id)
            store.pending_projection_records = (
                lambda *, limit=None: [store.get(mid) for mid in pending_ids]
            )
            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                return_value=self._hybrid_hits(store, [(hit_rec.id, 0.9)]),
            ):
                context = retrieve_memory_context(
                    store, 'beacon fact', limit=2,
                    searcher=object(), query_embedding=[0.0],
                )
        delivered = [item['memory_id'] for item in context['items']]
        # Ranked hit keeps its slot; the NEWEST acknowledged write takes the
        # other (the outbox reads oldest-first).
        self.assertEqual(delivered, [hit_rec.id, pending_ids[2]])
        reasons = {d['memory_id']: d['drop_reason'] for d in context['dropped']}
        self.assertEqual(reasons.get(pending_ids[0]), 'over_limit')
        self.assertEqual(reasons.get(pending_ids[1]), 'over_limit')
        self.assertNotIn(hit_rec.id, reasons)

    def test_pending_alone_may_use_the_whole_window(self):
        # With no comparable indexed evidence there is no order to protect,
        # so the reservation is free to fill the window — newest first.
        from unittest.mock import patch
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(_config(Path(td)))
            pending_ids = []
            for i in range(3):
                rec = store.remember(f"beacon fact acknowledged {i}", now=now).record
                pending_ids.append(rec.id)
            store.pending_projection_records = (
                lambda *, limit=None: [store.get(mid) for mid in pending_ids]
            )
            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                return_value=[],
            ):
                context = retrieve_memory_context(
                    store, 'beacon fact', limit=2,
                    searcher=object(), query_embedding=[0.0],
                )
        delivered = [item['memory_id'] for item in context['items']]
        self.assertEqual(delivered, [pending_ids[1], pending_ids[2]])
        reasons = {d['memory_id']: d['drop_reason'] for d in context['dropped']}
        self.assertEqual(reasons.get(pending_ids[0]), 'over_limit')


class PrefetchedChannelAvailabilityTests(unittest.TestCase):
    """A prefetched memory channel must distinguish EMPTY from ABSENT.

    The fused caller supplies hits it already scored. An empty list means the
    channel ran and nothing was relevant; None means the index carries no
    projected memory rows, so the lexical scorer over the store is the only
    way any record surfaces. Collapsing both to "empty" reported a fresh or
    isolated store as a healthy hybrid result with zero degradation while its
    records stayed invisible.
    """

    def _store_with_one_record(self, td, now):
        store = MemoryStore(_config(Path(td)))
        store.remember(
            "Refresh rebuilds a new index generation beside the served one.",
            now=now,
        )
        return store

    def test_absent_projection_falls_back_to_the_lexical_scorer(self):
        now = datetime(2026, 7, 27, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = self._store_with_one_record(td, now)

            context = retrieve_memory_context(
                store, "index generation refresh", limit=5,
                prefetched_hits=None, prefetched=True,
            )

            self.assertEqual(context["ranking_pipeline"], "memory_lexical_fallback")
            self.assertEqual(context["degradation_reason"], "no_memory_index_rows")
            self.assertTrue(context["items"], "store records must still surface")

    def test_empty_prefetch_is_a_real_zero_result_not_a_fallback(self):
        now = datetime(2026, 7, 27, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = self._store_with_one_record(td, now)

            context = retrieve_memory_context(
                store, "utterly unrelated vocabulary", limit=5,
                prefetched_hits=[], prefetched=True,
            )

            self.assertEqual(context["ranking_pipeline"], "memory_hybrid")
            self.assertIsNone(context["degradation_reason"])

    def test_prefetched_hits_are_carried_without_a_second_retrieval(self):
        now = datetime(2026, 7, 27, tzinfo=UTC)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = self._store_with_one_record(td, now)
            record = store.list_records()[0]

            context = retrieve_memory_context(
                store, "anything at all", limit=5,
                prefetched_hits=[MemorySearchHit(
                    record=record, score=0.77, reasons=["hybrid=0.7700"],
                )],
                prefetched=True,
            )

            self.assertEqual(context["ranking_pipeline"], "memory_hybrid")
            self.assertIsNone(context["degradation_reason"])
            self.assertEqual(
                [item["memory_id"] for item in context["items"]], [record.id],
            )


if __name__ == "__main__":
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
