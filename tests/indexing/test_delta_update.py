"""indexer.delta_update_for_file — chunk-level incremental updates.

Real sqlite-vec + real embedder; no stubs. Runs slow (~10s) because
each insert path embeds via fastembed. The contract these tests lock:

  - Path round-trip: watchdog-reported absolute paths match DB-stored
    `source_path` after `normalize_source_path`. Mismatch silently
    appears as "all chunks new" with no log line, which is the
    highest-impact failure mode covered here.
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
from unittest import mock

from daecore import storage
from daecore.config import (
    Config,
    FusionConfig,
    GraphConfig,
    LiveReindexConfig,
    SourceConfig,
)
from daecore.retrieval import indexer
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)

_WSID = "ws-a"

# Regression guard: `delta_update_for_file` must resolve the generation pointer
# before its exists-gate (indexer.py ~L1600). Under the generational layout the
# bare index.db is retired, so a raw gate would make every delta a silent no-op.
# Fixed in src; these tests keep production's exact call shape as the guard.


def _make_config(repo: Path) -> Config:
    # `workspace_id=_WSID`: the seed builds through the SOLE global core,
    # which tags chunks with this id; subsequent
    # delta_update_for_file calls scope their existing-row lookup by the same
    # workspace_id, so the delta matches the seeded rows.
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
                parser="auto",
                recursive=True,
            ),
        ),
        graph=GraphConfig(),
        live_reindex=LiveReindexConfig(),
        workspace_id=_WSID,
    )


def _seed(cfg: Config) -> dict:
    """Seed `cfg`'s index through the SOLE build core.

    The single-repo build core was deleted; `build_index`/`build_global_index`
    loop over registered workspaces and re-resolve each from disk. These delta
    tests build their Config in-memory, so register ONE workspace and patch the
    resolver to return `cfg` verbatim. The build targets `cfg.index_path`, so
    `_chunk_count(cfg.index_path)` readers are unchanged; chunks are tagged
    `cfg.workspace_id` so the delta path (also scoped by that id) matches them.
    """
    if load_registry() is None or load_registry().get(cfg.workspace_id) is None:
        register_workspace(
            WorkspaceEntry(
                workspace_id=cfg.workspace_id,
                display_name=cfg.workspace_id,
                root_path=str(cfg.repo_root),
                sources_origin="toml",
                added_at="2026-06-20T00:00:00Z",
            )
        )
    with mock.patch.object(indexer, "_resolve_workspace_config", return_value=cfg):
        return indexer.build_global_index(cfg, load_registry())


def _chunk_count(db_path: Path) -> int:
    # Seeds go through the generational build (index.db.gen-NNNN + pointer
    # flip) and fresh installs are encrypted. The storage boundary resolves
    # both contracts before opening the served generation.
    conn = storage.open_db(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def _meta(db_path: Path, key: str) -> str | None:
    conn = storage.open_db(db_path)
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
        _seed(self.cfg)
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
    the diff, so this locks the load-bearing round trip.
    Round-trip locked here so any normalize_source_path drift fails fast.
    """

    def test_normalize_matches_stored_source_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "lessons.md"
            f.write_text(f"## H2\n\n{LONG_BODY_A}\n")
            cfg = _make_config(repo)
            _seed(cfg)

            # What's stored in the DB?
            conn = storage.open_db(cfg.index_path)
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
            _seed(cfg)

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
    """Live reindex must repopulate graph references for delta-added chunks."""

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
                        parser="auto",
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
                live_reindex=LiveReindexConfig(),
                workspace_id=_WSID,
            )
            _seed(cfg)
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
                        parser="auto",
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
                live_reindex=LiveReindexConfig(),
                workspace_id=_WSID,
            )
            _seed(cfg)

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
        conn = storage.open_db(db_path)
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM chunk_references WHERE dst_source_path = ?",
                (dst_path,),
            ).fetchone()[0]
        finally:
            conn.close()

    @staticmethod
    def _reference_count(db_path: Path) -> int:
        conn = storage.open_db(db_path)
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM chunk_references"
            ).fetchone()[0]
        finally:
            conn.close()


class FrontmatterOnlyEditRestampsUnchangedChunksTests(unittest.TestCase):
    """A frontmatter-only edit (date:/authority:, identical body) changes no
    chunk content, so the H2 section chunks survive as `unchanged` (no inserts).
    The delta path must still re-stamp their facet + corpus_date columns from
    the NEW frontmatter — otherwise the index is marked fresh while carrying
    stale metadata and never auto-repairs until a full rebuild. This is the seam
    the chunk-level delta tests above missed (they only asserted on inserts).
    """

    _BODY = (
        "## Note\n\nThis section body is long enough to clear the chunking "
        "threshold and stays byte-identical across the frontmatter edit.\n"
    )

    def _doc(self, date: str, authority: str) -> str:
        return f"---\ndate: {date}\nauthority: {authority}\n---\n\n{self._BODY}"

    def _h2_row(self, db_path: Path) -> sqlite3.Row:
        conn = storage.open_db(db_path)
        try:
            # The H2 'Note' section chunk — stable across the frontmatter edit.
            return conn.execute(
                "SELECT id, corpus_date, authority FROM chunks "
                "WHERE section_path = '## Note'"
            ).fetchone()
        finally:
            conn.close()

    def test_frontmatter_only_edit_restamps_unchanged_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            f.write_text(self._doc("2024-01-01", "local"), encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)

            before = self._h2_row(cfg.index_path)
            self.assertEqual(before["corpus_date"], "2024-01-01")
            self.assertEqual(before["authority"], "local")
            h2_id = before["id"]

            # Edit ONLY the frontmatter; the H2 body is byte-identical, so the
            # H2 chunk id does not change -> it is an `unchanged` chunk.
            f.write_text(self._doc("2026-05-31", "canonical"), encoding="utf-8")
            result = indexer.delta_update_for_file(cfg, f)

            # The H2 chunk was not re-inserted (its content is unchanged); the
            # only inserts/deletes are the preamble chunk that carries the
            # frontmatter text.
            self.assertGreaterEqual(result["unchanged"], 1)

            after = self._h2_row(cfg.index_path)
            self.assertEqual(after["id"], h2_id, "H2 chunk id must be stable")
            # The load-bearing assertions: the surviving chunk now carries the
            # NEW frontmatter-derived corpus_date and authority, not the stale.
            self.assertEqual(after["corpus_date"], "2026-05-31")
            self.assertEqual(after["authority"], "canonical")

    def test_authority_flip_signals_facets_restamped(self) -> None:
        # A facet-FILTER column flip (authority local->canonical) on an
        # otherwise-unchanged chunk must set `facets_restamped` so the watcher
        # invalidates the searcher's facet-rowid cache. Use a sub-30-char
        # frontmatter so it is not itself a chunk -> zero inserts/deletes.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            small = "---\nauthority: local\n---\n\n"
            f.write_text(small + self._BODY, encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)

            f.write_text(
                "---\nauthority: canonical\n---\n\n" + self._BODY,
                encoding="utf-8",
            )
            result = indexer.delta_update_for_file(cfg, f)
            self.assertEqual(result["inserted"], 0)
            self.assertEqual(result["deleted"], 0)
            self.assertGreaterEqual(result["unchanged"], 1)
            self.assertTrue(result["facets_restamped"])

    def test_byte_identical_rewrite_does_not_signal_restamp(self) -> None:
        # A no-op editor save (identical bytes) re-stamps the same values, so
        # no facet-filter column moved -> facets_restamped stays False, sparing
        # an unnecessary vocab-cache invalidation on every file touch.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            doc = "---\nauthority: local\n---\n\n" + self._BODY
            f.write_text(doc, encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)

            f.write_text(doc, encoding="utf-8")  # identical
            result = indexer.delta_update_for_file(cfg, f)
            self.assertEqual(result["inserted"], 0)
            self.assertEqual(result["deleted"], 0)
            self.assertFalse(result["facets_restamped"])

    def test_index_not_marked_fresh_while_facets_stale(self) -> None:
        # After the frontmatter edit + delta, an _index_is_stale check must not
        # find the just-updated chunk carrying stale metadata. We assert the
        # stamped value directly (the re-stamp ran inside the same transaction
        # that bumped indexed_at), so a "fresh" index is also a correct one.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            f.write_text(self._doc("2024-01-01", "local"), encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)

            f.write_text(self._doc("2026-05-31", "canonical"), encoding="utf-8")
            indexer.delta_update_for_file(cfg, f)

            # indexed_at moved (index considered fresh) AND the facet is current.
            self.assertIsNotNone(_meta(cfg.index_path, "indexed_at"))
            after = self._h2_row(cfg.index_path)
            self.assertEqual(after["corpus_date"], "2026-05-31")
            self.assertEqual(after["authority"], "canonical")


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
            _seed(cfg)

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


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation."""
    yield
