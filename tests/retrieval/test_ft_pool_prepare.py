"""Unit tests for ft_pool_prepare.resolve_chunk — pure function, no DB."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------

_CHUNKS = [
    {
        "id": "aaa",
        "source_path": "docs/agents/logs/lessons.md",
        "content": "TRAP: verify:changed without a jest:impact stage silently green-lights DI drift",
    },
    {
        "id": "bbb",
        "source_path": "docs/agents/logs/lessons.md",
        "content": "PATTERN: always run db migrate before smoke tests",
    },
    {
        "id": "ccc",
        "source_path": "docs/decisions/adr-0012.md",
        "content": "DECISION: use idempotent jobId on enqueue failure throw 5xx WITHOUT deleting the receipt row",
    },
    {
        "id": "ddd",
        "source_path": "docs/decisions/adr-0012.md",
        # Longer version of the same content — shortest should win.
        "content": "DECISION: use idempotent jobId on enqueue failure throw 5xx WITHOUT deleting the receipt row; additional context here",
    },
]


class ResolveChunkTests(unittest.TestCase):
    def _resolve(self, source_file, substring):
        from ft_pool_prepare import resolve_chunk
        return resolve_chunk(_CHUNKS, source_file, substring)

    def test_exact_endswith_match(self):
        result = self._resolve("docs/agents/logs/lessons.md", "jest:impact stage silently")
        self.assertIsNotNone(result)
        self.assertEqual(result["id"], "aaa")

    def test_reverse_endswith_match(self):
        # source_file is a shorter suffix of the stored source_path.
        result = self._resolve("logs/lessons.md", "PATTERN: always run db migrate")
        self.assertIsNotNone(result)
        self.assertEqual(result["id"], "bbb")

    def test_basename_match(self):
        # Only basenames agree — path prefixes differ.
        result = self._resolve("other/path/adr-0012.md", "idempotent jobId")
        self.assertIsNotNone(result)
        # Should return the SHORTEST chunk that matches.
        self.assertEqual(result["id"], "ccc")

    def test_shortest_chunk_wins_when_multiple_match(self):
        # Both ccc and ddd match; ccc is shorter.
        result = self._resolve("adr-0012.md", "WITHOUT deleting the receipt row")
        self.assertIsNotNone(result)
        self.assertEqual(result["id"], "ccc")

    def test_no_match_returns_none(self):
        result = self._resolve("docs/agents/logs/lessons.md", "this substring does not exist")
        self.assertIsNone(result)

    def test_wrong_source_path_returns_none(self):
        # Substring exists in a chunk, but from a different file.
        result = self._resolve("completely/different/file.md", "TRAP: verify:changed")
        self.assertIsNone(result)

    def test_empty_chunks_list(self):
        from ft_pool_prepare import resolve_chunk
        result = resolve_chunk([], "docs/agents/logs/lessons.md", "TRAP")
        self.assertIsNone(result)

    def test_empty_substring_matches_first_path_match(self):
        # An empty substring is always "in" any content string — returns the
        # shortest chunk for the matching path.
        result = self._resolve("docs/agents/logs/lessons.md", "")
        self.assertIsNotNone(result)
        # The two lessons.md chunks are aaa (len 78) and bbb (len 46).
        self.assertEqual(result["id"], "bbb")


if __name__ == "__main__":
    unittest.main()
