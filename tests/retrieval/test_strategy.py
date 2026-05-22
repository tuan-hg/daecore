"""RTR-008 — select_index_strategy + describe_strategy unit tests."""
from __future__ import annotations

import unittest

from daecore.retrieval.strategy import (
    TIER1_MAX_CHUNKS,
    describe_strategy,
    select_index_strategy,
)


class SelectIndexStrategyTests(unittest.TestCase):
    def test_zero_chunks_returns_tier1(self):
        self.assertEqual(select_index_strategy(0), 'tier1_cached_bulk')

    def test_at_tier1_max_returns_tier1(self):
        self.assertEqual(select_index_strategy(TIER1_MAX_CHUNKS), 'tier1_cached_bulk')

    def test_one_below_max_returns_tier1(self):
        self.assertEqual(select_index_strategy(TIER1_MAX_CHUNKS - 1), 'tier1_cached_bulk')

    def test_one_above_max_raises_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            select_index_strategy(TIER1_MAX_CHUNKS + 1)

    def test_far_above_max_raises_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            select_index_strategy(TIER1_MAX_CHUNKS * 10)

    def test_not_implemented_message_contains_chunk_count(self):
        chunk_count = TIER1_MAX_CHUNKS + 1
        with self.assertRaisesRegex(NotImplementedError, str(chunk_count)):
            select_index_strategy(chunk_count)


class DescribeStrategyTests(unittest.TestCase):
    def test_tier1_returns_non_empty_string(self):
        result = describe_strategy('tier1_cached_bulk')
        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

    def test_tier1_description_mentions_batch(self):
        result = describe_strategy('tier1_cached_bulk')
        self.assertIn('batch', result.lower())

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
