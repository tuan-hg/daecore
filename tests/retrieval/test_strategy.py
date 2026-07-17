"""RTR-008 — select_index_strategy + describe_strategy unit tests."""
from __future__ import annotations

import unittest

from daecore.retrieval.strategy import (
    TIER1_SCALE_PROBE_CHUNKS,
    assess_index_scale,
    describe_strategy,
    select_index_strategy,
)


class SelectIndexStrategyTests(unittest.TestCase):
    def test_zero_chunks_returns_tier1(self):
        self.assertEqual(select_index_strategy(0), 'tier1_cached_bulk')

    def test_at_scale_probe_size_returns_only_shipped_strategy(self):
        self.assertEqual(
            select_index_strategy(TIER1_SCALE_PROBE_CHUNKS),
            'tier1_cached_bulk',
        )

    def test_one_below_probe_size_returns_tier1(self):
        self.assertEqual(
            select_index_strategy(TIER1_SCALE_PROBE_CHUNKS - 1),
            'tier1_cached_bulk',
        )

    def test_one_above_unproven_probe_size_does_not_invent_a_strategy(self):
        self.assertEqual(
            select_index_strategy(TIER1_SCALE_PROBE_CHUNKS + 1),
            'tier1_cached_bulk',
        )

    def test_far_above_probe_size_still_reports_the_only_shipped_strategy(self):
        self.assertEqual(
            select_index_strategy(TIER1_SCALE_PROBE_CHUNKS * 10),
            'tier1_cached_bulk',
        )


class DescribeStrategyTests(unittest.TestCase):
    def test_tier1_returns_non_empty_string(self):
        result = describe_strategy('tier1_cached_bulk')
        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)


class AssessIndexScaleTests(unittest.TestCase):
    def test_below_probe_workload_has_no_operator_notice(self):
        assessment = assess_index_scale(TIER1_SCALE_PROBE_CHUNKS - 1)

        self.assertEqual(assessment.status, 'within_probe_range')
        self.assertIsNone(assessment.notice)

    def test_probe_workload_requires_evidence_without_claiming_failure(self):
        assessment = assess_index_scale(TIER1_SCALE_PROBE_CHUNKS)

        self.assertEqual(assessment.status, 'evidence_required')
        self.assertIn('exact scan', assessment.notice.lower())
        self.assertIn('not validated', assessment.notice.lower())

    def test_tier1_description_mentions_batch(self):
        result = describe_strategy('tier1_cached_bulk')
        self.assertIn('batch', result.lower())

    def test_tier1_description_does_not_claim_an_unmeasured_100k_ceiling(self):
        result = describe_strategy('tier1_cached_bulk')
        self.assertIn('measurement-gated', result.lower())
        self.assertNotIn('50ms', result.lower())

    def test_unknown_key_returns_non_empty_fallback(self):
        result = describe_strategy('unknown-key')
        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

    def test_unknown_key_fallback_differs_from_tier1(self):
        tier1 = describe_strategy('tier1_cached_bulk')
        fallback = describe_strategy('unknown-key')
        self.assertNotEqual(fallback, tier1)

    def test_empty_string_key_returns_non_empty_fallback(self):
        result = describe_strategy('')
        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)
