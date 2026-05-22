"""Tests for daecore.retrieval — query_variant_pairs and matches_substring_for.

Covers all three branches of query_variant_pairs:
  - empty-variants path (blank/whitespace query_text)
  - single-variant path (normal short query)
  - multi-variant path (patched query_variants returning 3 items)

And the full behaviour of matches_substring_for.
"""
import unittest
from unittest.mock import patch

from daecore import storage
from daecore.retrieval import matches_substring_for, query_variant_pairs


class _RecordingEmbedder:
    """Fake embedder that records every text passed to .embed()."""

    def __init__(self):
        self.calls: list[str] = []

    def embed(self, texts):
        batch = list(texts)
        self.calls.extend(batch)
        return [[0.1] * 768 for _ in batch]


class QueryVariantPairsTests(unittest.TestCase):
    """query_variant_pairs — all three code paths."""

    def setUp(self):
        self.embedder = _RecordingEmbedder()
        self.original_embedding = [0.9] * 768

    # ------------------------------------------------------------------
    # Branch 1: query_variants returns [] (empty / whitespace query_text)
    # Lines 22-23 of retrieval.py: returns [(query_text, query_embedding)]
    # ------------------------------------------------------------------
    def test_empty_query_returns_original_pair_without_embed_call(self):
        result = query_variant_pairs(self.embedder, "", self.original_embedding)

        self.assertEqual(result, [("", self.original_embedding)])
        self.assertEqual(
            self.embedder.calls,
            [],
            "embed() must NOT be called when query_variants returns []",
        )

    def test_whitespace_query_returns_original_pair_without_embed_call(self):
        result = query_variant_pairs(self.embedder, "   ", self.original_embedding)

        self.assertEqual(result, [("   ", self.original_embedding)])
        self.assertEqual(self.embedder.calls, [])

    # ------------------------------------------------------------------
    # Branch 2: query_variants returns exactly 1 variant
    # Lines 24-25 of retrieval.py: returns [(variants[0], query_embedding)]
    # ------------------------------------------------------------------
    def test_single_variant_reuses_caller_embedding_without_embed_call(self):
        # A plain short query with no split boundary produces a single variant.
        with patch("daecore.retrieval.facade.query_variants", return_value=["retries"]):
            result = query_variant_pairs(
                self.embedder, "retries", self.original_embedding
            )

        self.assertEqual(len(result), 1)
        variant_text, variant_emb = result[0]
        self.assertEqual(variant_text, "retries")
        self.assertIs(
            variant_emb,
            self.original_embedding,
            "Single-variant must reuse the caller-provided embedding unchanged",
        )
        self.assertEqual(
            self.embedder.calls,
            [],
            "embed() must NOT be called for a single-variant query",
        )

    # ------------------------------------------------------------------
    # Branch 3: query_variants returns multiple variants
    # Lines 26-32 of retrieval.py: first pair reuses caller embedding;
    # follow-up variants are embedded with EMBED_QUERY_PREFIX prepended.
    # ------------------------------------------------------------------
    def test_multi_variant_first_pair_reuses_caller_embedding(self):
        with patch(
            "daecore.retrieval.facade.query_variants",
            return_value=["q1", "q2", "q3"],
        ):
            result = query_variant_pairs(
                self.embedder, "q1? q2? q3?", self.original_embedding
            )

        first_text, first_emb = result[0]
        self.assertEqual(first_text, "q1")
        self.assertIs(
            first_emb,
            self.original_embedding,
            "First pair must reuse the caller-provided embedding",
        )

    def test_multi_variant_followups_embedded_with_prefix(self):
        with patch(
            "daecore.retrieval.facade.query_variants",
            return_value=["q1", "q2", "q3"],
        ):
            query_variant_pairs(
                self.embedder, "q1? q2? q3?", self.original_embedding
            )

        # embed() receives exactly the follow-up variants with the prefix prepended.
        expected_embedded_texts = [
            storage.EMBED_QUERY_PREFIX + "q2",
            storage.EMBED_QUERY_PREFIX + "q3",
        ]
        self.assertEqual(
            self.embedder.calls,
            expected_embedded_texts,
            "Follow-up variants must be embedded with EMBED_QUERY_PREFIX prepended",
        )

    def test_multi_variant_result_length_and_followup_texts(self):
        with patch(
            "daecore.retrieval.facade.query_variants",
            return_value=["q1", "q2", "q3"],
        ):
            result = query_variant_pairs(
                self.embedder, "q1? q2? q3?", self.original_embedding
            )

        self.assertEqual(len(result), 3)
        self.assertEqual(result[1][0], "q2")
        self.assertEqual(result[2][0], "q3")
        # Follow-up embeddings come from the embedder (list of 768 floats).
        self.assertEqual(result[1][1], [0.1] * 768)
        self.assertEqual(result[2][1], [0.1] * 768)

    def test_multi_variant_prefix_not_applied_to_first_variant(self):
        """The first variant is never passed to embed() — prefix is irrelevant for it."""
        with patch(
            "daecore.retrieval.facade.query_variants",
            return_value=["q1", "q2"],
        ):
            query_variant_pairs(self.embedder, "q1? q2?", self.original_embedding)

        # Only "q2" (with prefix) should appear in embed calls, never "q1".
        self.assertNotIn("q1", self.embedder.calls)
        self.assertNotIn(storage.EMBED_QUERY_PREFIX + "q1", self.embedder.calls)


class MatchesSubstringForTests(unittest.TestCase):
    """matches_substring_for — signature is (content: str | None) -> str.

    Returns the first line of the first paragraph, stripped, capped at 120 chars.

    NOTE: The audit plan's skeleton assumed an index parameter for in-range /
    out-of-range slice behaviour. The actual production signature takes a single
    content string with no index — see retrieval.py lines 35-42. Tests below
    pin the real behaviour.
    """

    def test_none_returns_empty_string(self):
        self.assertEqual(matches_substring_for(None), "")

    def test_empty_string_returns_empty_string(self):
        self.assertEqual(matches_substring_for(""), "")

    def test_whitespace_only_returns_empty_string(self):
        self.assertEqual(matches_substring_for("   \n  "), "")

    def test_single_line_under_120_returned_trimmed(self):
        self.assertEqual(matches_substring_for("  hello world  "), "hello world")

    def test_multiline_first_paragraph_returns_first_line_only(self):
        content = "line one\nline two\nline three"
        self.assertEqual(matches_substring_for(content), "line one")

    def test_multiple_paragraphs_returns_first_line_of_first_paragraph(self):
        content = "para one line one\npara one line two\n\npara two line one"
        self.assertEqual(matches_substring_for(content), "para one line one")

    def test_content_over_120_chars_truncated_to_120(self):
        long_line = "x" * 200
        result = matches_substring_for(long_line)
        self.assertEqual(len(result), 120)
        self.assertEqual(result, "x" * 120)

    def test_exactly_120_chars_not_truncated(self):
        line = "a" * 120
        self.assertEqual(matches_substring_for(line), line)

    def test_121_chars_truncated_to_120(self):
        line = "a" * 121
        result = matches_substring_for(line)
        self.assertEqual(len(result), 120)


if __name__ == "__main__":
    unittest.main()
