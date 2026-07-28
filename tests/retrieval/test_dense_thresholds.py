"""Embedder-specific dense floors: gte gets its calibrated values; any other
(default/override) embedder keeps the bge-safe floors so it can't be silently
mis-floored (a 0.64 early-exit would drop bge's legitimately-lower cosines)."""
from __future__ import annotations

import inspect
import os
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.retrieval.searcher import (  # noqa: E402
    _DEFAULT_DENSE_THRESHOLDS,
    _PARAPHRASE_DENSE_MIN,
    _RERANKER_EARLY_EXIT_THRESHOLD,
    SemanticSearcher,
    _dense_thresholds_for,
)


class DenseThresholdResolutionTests(unittest.TestCase):
    def test_gte_gets_calibrated_floors(self):
        ee, pm = _dense_thresholds_for("Alibaba-NLP/gte-modernbert-base")
        self.assertEqual((ee, pm), (0.64, 0.75))

    def test_default_keeps_bge_safe_floors(self):
        # The shipped default constants are the bge floors (0.30/0.30); an
        # unmapped embedder must fall back to them, not gte's.
        self.assertEqual(_DEFAULT_DENSE_THRESHOLDS,
                         (_RERANKER_EARLY_EXIT_THRESHOLD, _PARAPHRASE_DENSE_MIN))
        self.assertEqual(_dense_thresholds_for("BAAI/bge-base-en-v1.5"),
                         _DEFAULT_DENSE_THRESHOLDS)
        self.assertEqual(_dense_thresholds_for("daecore/bge-base-lora"),
                         _DEFAULT_DENSE_THRESHOLDS)

    def test_gte_floors_match_measured_distribution(self):
        # Guard the calibration intent on the held-out evaluation measurements:
        #  - early-exit < has-relevant p1 (~0.66) so it never drops a real hit;
        #  - paraphrase floor ~= has-relevant median (0.75): route dense-only
        #    only when dense is clearly confident (a lower floor over-routed and
        #    was marginally worse overall on the evaluation set).
        ee, pm = _dense_thresholds_for("Alibaba-NLP/gte-modernbert-base")
        self.assertLess(ee, 0.66)
        self.assertGreater(pm, ee)
        self.assertAlmostEqual(pm, 0.75, places=2)


class DenseThresholdWiringTests(unittest.TestCase):
    """The resolved floors must be WIRED, not just computed. __init__ stamps
    per-model values onto the instance and the two decision sites read those
    instance attrs. A revert of either consumer to the bge module constant
    neuters the reranker early-exit + paraphrase router on the DEFAULT (gte)
    path with no other test failing (empirically reproduced) — these pin it.
    """

    # _load() no-ops on a missing path, so constructing here loads no
    # embedder/index; only the floor resolution in __init__ runs.
    _MISSING = str(Path(__file__).resolve().parent / "no-such-index-for-wiring.db")

    def test_init_stamps_per_model_floors_on_the_instance(self):
        gte = SemanticSearcher(self._MISSING,
                               embedder_model="Alibaba-NLP/gte-modernbert-base")
        bge = SemanticSearcher(self._MISSING,
                               embedder_model="BAAI/bge-base-en-v1.5")
        self.assertEqual((gte._early_exit_threshold, gte._paraphrase_dense_min),
                         (0.64, 0.75))
        self.assertEqual((bge._early_exit_threshold, bge._paraphrase_dense_min),
                         (0.30, 0.30))
        self.assertNotEqual(gte._early_exit_threshold, bge._early_exit_threshold)
        self.assertNotEqual(gte._paraphrase_dense_min, bge._paraphrase_dense_min)

    def test_paraphrase_router_reads_instance_floor_not_constant(self):
        s = SemanticSearcher(self._MISSING,
                             embedder_model="Alibaba-NLP/gte-modernbert-base")
        # Sentinel floor ABOVE the dense score: the router must NOT fire. If the
        # consumer read the module constant (0.30) instead of self, 0.80 > 0.30
        # would fire it and fall through to _build_results (self.conn is None).
        # Reading self._paraphrase_dense_min (0.99) returns None at the guard.
        s._paraphrase_dense_min = 0.99
        prev = os.environ.get("DAECORE_PARAPHRASE_ROUTE")
        os.environ["DAECORE_PARAPHRASE_ROUTE"] = "1"
        try:
            out = s._apply_paraphrase_router(
                primary_bm25_pairs=[(1, -10.0)],   # > -15 weak threshold
                primary_dense_pairs=[(1, 0.80)],   # < 0.99 sentinel, > 0.30 const
                allowed_rowids=None,
                dense_score_by_rowid={1: 0.80},
                top_k=5,
                dense_threshold=0.30,
            )
        finally:
            if prev is None:
                os.environ.pop("DAECORE_PARAPHRASE_ROUTE", None)
            else:
                os.environ["DAECORE_PARAPHRASE_ROUTE"] = prev
        self.assertIsNone(
            out,
            "router must read self._paraphrase_dense_min (0.99), not the "
            "module constant (0.30)",
        )

    def test_both_consumers_reference_the_instance_floor(self):
        # Source guard: directly catches a revert of either decision site back
        # to the module constant (which passes every other retrieval test).
        # The early-exit decision now lives in one helper both search paths
        # call, so the guard follows it there — the invariant is that the
        # embedder-calibrated instance floor is what the decision reads, not
        # which function happens to host it.
        para_src = inspect.getsource(SemanticSearcher._paraphrase_route_fires)
        self.assertIn("self._paraphrase_dense_min", para_src)
        early_exit_src = inspect.getsource(SemanticSearcher._dense_early_exit)
        self.assertIn("self._early_exit_threshold", early_exit_src)

    def test_both_search_paths_share_one_paraphrase_decision(self):
        # The router decision reads global lane output, so it belongs to the
        # query. The fused path discarded those pairs and silently lost the
        # routing a corpus-only recall still applied.
        for owner in (
            SemanticSearcher._apply_paraphrase_router,
            SemanticSearcher.fused_channel_search,
        ):
            self.assertIn("_paraphrase_route_fires", inspect.getsource(owner))

    def test_both_search_paths_share_one_early_exit_decision(self):
        # A second implementation is how the two paths drift apart: the fused
        # pass shipped without any early exit at all, so a hopeless query paid
        # the cross-encoder there while the single-channel path short-circuited.
        for owner in (
            SemanticSearcher._apply_rerank_path,
            SemanticSearcher.fused_channel_search,
        ):
            self.assertIn("_dense_early_exit", inspect.getsource(owner))


if __name__ == "__main__":
    unittest.main()
