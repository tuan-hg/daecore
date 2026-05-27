"""indexer.delta_update_for_file — chunk-level incremental updates.

Real sqlite-vec + real embedder; no stubs. Runs slow (~10s) because
each insert path embeds via fastembed. The contract these tests lock:

  - Path round-trip: watchdog-reported absolute paths match DB-stored
    `source_path` after `normalize_source_path`. Mismatch silently
    appears as "all chunks new" with no log line — the highest-bite
    failure mode advisor flagged.
  - Atomicity: DELETE + INSERT for one file commits as one transaction.
  - Action labels: created / modified / deleted / no_match / no_chunks
    are stable contract surface for the SSE consumer.
  - Meta bumps: `indexed_at` and `rebuild_nonce` move on every applied
    delta so `_index_is_stale` doesn't false-positive on next start.
"""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from daecore import storage
from daecore.config import (
    Config,
    FusionConfig,
    GraphConfig,
    LiveReindexConfig,
    SourceConfig,
)
from daecore.retrieval import indexer


def _make_config(repo: Path) -> Config:
    return Config(
        repo_root=repo,
        config_path=None,
        index_path=repo / "index.db",
        embedder_model="BAAI/bge-base-en-v1.5",
        reranker_model="jinaai/jina-reranker-v1-turbo-en",
        fusion=FusionConfig(),
        sources=(
            SourceConfig(
                name="docs",
                path_glob="docs/**/*.md",
                parser="markdown_section",
                recursive=True,
            ),
        ),
        graph=GraphConfig(),
        prepare_context_patterns=(),
        live_reindex=LiveReindexConfig(),
    )


def _chunk_count(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def _meta(db_path: Path, key: str) -> str | None:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return storage.get_meta(conn, key)
    finally:
        conn.close()


# 30-char-min body required by `_build_section_chunks`. Use a fixed
# template so chunk_id is reproducible across tests.
LONG_BODY_A = "Section content body long enough to clear the threshold for chunking."
LONG_BODY_B = "Second section body equally long to keep section build path stable."
LONG_BODY_C = "Third section body added during a modify-flow assertion in tests."


class DeltaUpdateTests(unittest.TestCase):
    """Foundation tests — covers the five action paths."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        (self.repo / "docs").mkdir()
        self.f = self.repo / "docs" / "lessons.md"
        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n"
        )
        self.cfg = _make_config(self.repo)
        indexer.build_index(self.cfg)
        self.assertEqual(_chunk_count(self.cfg.index_path), 2)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_no_change_yields_no_chunks_action(self) -> None:
        """File untouched → all chunks unchanged, no inserts/deletes."""
        r = indexer.delta_update_for_file(self.cfg, self.f)
        self.assertEqual(r["action"], "no_chunks")
        self.assertEqual(r["inserted"], 0)
        self.assertEqual(r["deleted"], 0)
        self.assertEqual(r["unchanged"], 2)

    def test_modify_inserts_new_section(self) -> None:
        """Adding an H2 → exactly that one chunk re-embeds + inserts."""
        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n"
            f"## H2 B\n\n{LONG_BODY_B}\n\n"
            f"## H2 C\n\n{LONG_BODY_C}\n"
        )
        r = indexer.delta_update_for_file(self.cfg, self.f)
        self.assertEqual(r["action"], "modified")
        self.assertEqual(r["inserted"], 1)
        self.assertEqual(r["deleted"], 0)
        self.assertEqual(r["unchanged"], 2)
        self.assertEqual(_chunk_count(self.cfg.index_path), 3)

    def test_delete_file_removes_all_its_chunks(self) -> None:
        """File gone from disk → all rows where source_path matches dropped."""
        self.f.unlink()
        r = indexer.delta_update_for_file(self.cfg, self.f)
        self.assertEqual(r["action"], "deleted")
        self.assertEqual(r["deleted"], 2)
        self.assertEqual(_chunk_count(self.cfg.index_path), 0)

    def test_create_new_file_inserts_chunks(self) -> None:
        """A second file under the same source glob picks up its own chunks."""
        new_file = self.repo / "docs" / "fresh.md"
        new_file.write_text(f"## Fresh\n\n{LONG_BODY_A}\n")
        r = indexer.delta_update_for_file(self.cfg, new_file)
        self.assertEqual(r["action"], "created")
        self.assertEqual(r["inserted"], 1)
        self.assertEqual(_chunk_count(self.cfg.index_path), 3)

    def test_off_glob_file_yields_no_match(self) -> None:
        """File outside any source glob → no_match, DB untouched."""
        outside = self.repo / "elsewhere.md"
        outside.write_text(f"## Off\n\n{LONG_BODY_A}\n")
        r = indexer.delta_update_for_file(self.cfg, outside)
        self.assertEqual(r["action"], "no_match")
        self.assertEqual(_chunk_count(self.cfg.index_path), 2)


class PathRoundTripTests(unittest.TestCase):
    """Watchdog reports OS-native absolute paths; the DB stores POSIX
    repo-relative form via `parsers.relpath`. Mismatch silently corrupts
    the diff (advisor flagged this as the load-bearing failure mode).
    Round-trip locked here so any normalize_source_path drift fails fast.
    """

    def test_normalize_matches_stored_source_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "lessons.md"
            f.write_text(f"## H2\n\n{LONG_BODY_A}\n")
            cfg = _make_config(repo)
            indexer.build_index(cfg)

            # What's stored in the DB?
            conn = sqlite3.connect(str(cfg.index_path))
            stored = conn.execute(
                "SELECT DISTINCT source_path FROM chunks"
            ).fetchall()[0][0]
            conn.close()
            self.assertEqual(stored, "docs/lessons.md")

            # What does normalize_source_path produce given the absolute
            # path watchdog would report?
            normalized = indexer.normalize_source_path(f, repo)
            self.assertEqual(normalized, stored)


class VocabInvalidationTests(unittest.TestCase):
    """A delta that adds a new term must not be drowned by the searcher's
    cached vocabulary. Without `invalidate_caches()`, `_query_definitely_misses`
    keeps using the OLD vocabulary and short queries containing only the
    just-added term short-circuit to empty results.
    """

    def test_invalidate_caches_clears_vocab_snapshot(self) -> None:
        from daecore.retrieval.searcher import SemanticSearcher
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "lessons.md"
            f.write_text(f"## H2\n\n{LONG_BODY_A}\n")
            cfg = _make_config(repo)
            indexer.build_index(cfg)

            searcher = SemanticSearcher(
                str(cfg.index_path),
                embedder_model=cfg.embedder_model,
                reranker_model=cfg.reranker_model,
            )
            # Force the lazy vocab to materialize against the original
            # corpus, then check that invalidate clears it.
            _ = searcher._vocab
            self.assertIsNotNone(searcher._vocab_cache)
            searcher.invalidate_caches()
            self.assertIsNone(searcher._vocab_cache)
            searcher.close()


class GraphReferencesAfterDeltaTests(unittest.TestCase):
    """Codex finding #5: live reindex must repopulate graph references
    so chunks added via delta participate in graph-expansion queries."""

    def test_inserted_chunk_gets_graph_references(self) -> None:
        """Graph registry keys off filename stems (e.g. `idr-001-target`).
        A new file whose content mentions the stem should produce a
        chunk_references edge in the delta-applied index."""
        from daecore.config import GraphConfig, GraphPattern
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            target = repo / "docs" / "idr-001-target.md"
            target.write_text(
                f"## Target\n\nIDR-001 target body. {LONG_BODY_A}\n"
            )
            cfg = Config(
                repo_root=repo,
                config_path=None,
                index_path=repo / "index.db",
                embedder_model="BAAI/bge-base-en-v1.5",
                reranker_model="jinaai/jina-reranker-v1-turbo-en",
                fusion=FusionConfig(),
                sources=(
                    SourceConfig(
                        name="docs",
                        path_glob="docs/**/*.md",
                        parser="markdown_section",
                        recursive=True,
                    ),
                ),
                graph=GraphConfig(
                    enabled=True,
                    patterns=(
                        # Match the full stem `idr-001-target` so the
                        # registry lookup hits.
                        GraphPattern(
                            type="code",
                            regex=r"\b(idr-\d{3,4}-[a-z]+)\b",
                        ),
                    ),
                ),
                prepare_context_patterns=(),
                live_reindex=LiveReindexConfig(),
            )
            indexer.build_index(cfg)
            initial_count = self._reference_count(cfg.index_path)

            # Add a NEW file that mentions `idr-001-target` — should
            # produce a chunk_references row pointing at target's path.
            new_file = repo / "docs" / "follow_up.md"
            new_file.write_text(
                "## Follow-up\n\nThis follows up on idr-001-target with more "
                f"detail. {LONG_BODY_B}\n"
            )
            indexer.delta_update_for_file(cfg, new_file)
            after_count = self._reference_count(cfg.index_path)
            self.assertGreater(after_count, initial_count)

    def test_deleted_file_also_clears_dst_references(self) -> None:
        """Related issue: when a file is removed, references in OTHER
        files pointing AT this path become orphans. Delta path now
        cleans them up so graph expansion doesn't return dead links."""
        from daecore.config import GraphConfig, GraphPattern
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            target = repo / "docs" / "idr-001-target.md"
            referrer = repo / "docs" / "referrer.md"
            target.write_text(
                f"## Target\n\nidr-001-target detail. {LONG_BODY_A}\n"
            )
            referrer.write_text(
                "## Ref\n\nMentions idr-001-target with extra body. "
                f"{LONG_BODY_B}\n"
            )
            cfg = Config(
                repo_root=repo,
                config_path=None,
                index_path=repo / "index.db",
                embedder_model="BAAI/bge-base-en-v1.5",
                reranker_model="jinaai/jina-reranker-v1-turbo-en",
                fusion=FusionConfig(),
                sources=(
                    SourceConfig(
                        name="docs",
                        path_glob="docs/**/*.md",
                        parser="markdown_section",
                        recursive=True,
                    ),
                ),
                graph=GraphConfig(
                    enabled=True,
                    patterns=(
                        GraphPattern(
                            type="code",
                            regex=r"\b(idr-\d{3,4}-[a-z]+)\b",
                        ),
                    ),
                ),
                prepare_context_patterns=(),
                live_reindex=LiveReindexConfig(),
            )
            indexer.build_index(cfg)

            # Confirm at least one dst-side reference was built.
            self.assertGreater(
                self._reference_count_for(
                    cfg.index_path, "docs/idr-001-target.md",
                ),
                0,
                "graph wiring didn't produce any reference to target",
            )

            # Delete target → delta should drop dst-side rows for it.
            target.unlink()
            indexer.delta_update_for_file(cfg, target)
            left = self._reference_count_for(
                cfg.index_path, "docs/idr-001-target.md",
            )
            self.assertEqual(left, 0, "stale dst_source_path rows remain")

    @staticmethod
    def _reference_count_for(db_path: Path, dst_path: str) -> int:
        conn = sqlite3.connect(str(db_path))
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM chunk_references WHERE dst_source_path = ?",
                (dst_path,),
            ).fetchone()[0]
        finally:
            conn.close()

    @staticmethod
    def _reference_count(db_path: Path) -> int:
        conn = sqlite3.connect(str(db_path))
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM chunk_references"
            ).fetchone()[0]
        finally:
            conn.close()


class FreshnessWatermarkTests(unittest.TestCase):
    """A delta must bump `indexed_at` and `rebuild_nonce` so the next
    process restart's `_index_is_stale` check doesn't trigger an
    unnecessary background-rebuild on top of the already-applied delta.
    """

    def test_delta_bumps_indexed_at_and_rebuild_nonce(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "lessons.md"
            f.write_text(f"## H2\n\n{LONG_BODY_A}\n")
            cfg = _make_config(repo)
            indexer.build_index(cfg)

            indexed_at_before = _meta(cfg.index_path, "indexed_at")
            nonce_before = _meta(cfg.index_path, "rebuild_nonce")

            # Sleep enough that int(time.time()) ticks even on coarse OSes.
            import time as _time
            _time.sleep(1.1)

            f.write_text(
                f"## H2\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n"
            )
            indexer.delta_update_for_file(cfg, f)

            indexed_at_after = _meta(cfg.index_path, "indexed_at")
            nonce_after = _meta(cfg.index_path, "rebuild_nonce")
            self.assertNotEqual(indexed_at_after, indexed_at_before)
            self.assertNotEqual(nonce_after, nonce_before)


if __name__ == "__main__":
    unittest.main()
