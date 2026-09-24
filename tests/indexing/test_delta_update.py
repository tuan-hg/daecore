"""indexer.delta_update_for_file — chunk-level incremental updates.

Encrypted vector storage with a deterministic release-model test double. The model
delivery contract is tested separately; this module locks delta behavior:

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

import os
import sqlite3
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from daecore import storage
from daecore.config import Config, LiveReindexConfig, SourceConfig
from daecore.config.schema import ArchiveConfig
from daecore.retrieval import indexer
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)
from tests._helpers.model_stubs import model_free_release_stack

_WSID = "ws-a"

# Deltas must resolve the generation pointer before their existence gate;
# the bare index.db is retired under the generational layout.


def _make_config(repo: Path) -> Config:
    # The global seed and later delta share one workspace identity.
    return Config(
        repo_root=repo,
        config_path=None,
        index_path=repo / "index.db",
        embedder_model=storage.DEFAULT_EMBED_MODEL,
        reranker_model=storage.DEFAULT_RERANKER_MODEL,
        sources=(
            SourceConfig(
                name="docs",
                path_glob="docs/**/*.md",
                parser="auto",
                recursive=True,
            ),
        ),
        live_reindex=LiveReindexConfig(),
        workspace_id=_WSID,
    )


@pytest.fixture(autouse=True)
def _model_free_delta_boundary(monkeypatch):
    """Keep delta tests offline while preserving the release model identity."""
    with model_free_release_stack(monkeypatch=monkeypatch):
        yield


def _seed(cfg: Config) -> dict:
    """Seed one in-memory workspace config through the global build core."""
    if load_registry() is None or load_registry().get(cfg.workspace_id) is None:
        register_workspace(
            WorkspaceEntry(
                workspace_id=cfg.workspace_id,
                display_name=cfg.workspace_id,
                root_path=str(cfg.repo_root),
                added_at="2026-06-20T00:00:00Z",
            )
        )
        # A registered workspace makes the home "established": the authority
        # file must exist with the matching stanza (the resolver is patched
        # here, so an empty stanza carries the contract).
        from tests._authority_fixtures import sync_authority_with_registry
        sync_authority_with_registry()
    with mock.patch.object(indexer, "_resolve_workspace_config", return_value=cfg):
        return indexer.build_global_index(cfg, load_registry())


def _chunk_count(db_path: Path) -> int:
    # Resolve the encrypted, generation-addressed serving index.
    conn = storage.open_db(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def _meta(db_path: Path, key: str) -> str | None:
    # open_db installs its own (sqlcipher-compatible) row factory; the stdlib
    # sqlite3.Row cannot wrap a sqlcipher cursor.
    conn = storage.open_db(db_path)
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

    def test_startup_change_sweep_includes_a_file_deleted_while_offline(self) -> None:
        """A daemon replacement cannot strand rows deleted during downtime."""
        self.f.unlink()

        changed = indexer.files_changed_since_indexed(self.cfg).paths

        self.assertIn(self.f.resolve(), changed)

    def test_startup_change_sweep_replays_both_sides_of_an_offline_rename(self) -> None:
        """A rename preserves mtime, so inventory identity must find the new path."""
        moved = self.repo / "docs" / "renamed.md"
        original_mtime = self.f.stat().st_mtime_ns
        self.f.rename(moved)
        self.assertEqual(moved.stat().st_mtime_ns, original_mtime)

        changed = indexer.files_changed_since_indexed(self.cfg).paths

        self.assertIn(self.f.resolve(), changed)
        self.assertIn(moved.resolve(), changed)

    def test_startup_change_sweep_does_not_rebase_another_workspace(self) -> None:
        """Another workspace's missing path belongs under its own root."""
        conn = storage.open_db(self.cfg.index_path)
        try:
            conn.execute(
                "UPDATE chunks SET workspace_id = 'ws-b', "
                "source_path = 'foreign/missing.md' "
                "WHERE rowid = (SELECT MIN(rowid) FROM chunks)"
            )
            conn.commit()
        finally:
            conn.close()

        changed = indexer.files_changed_since_indexed(self.cfg).paths

        self.assertNotIn((self.repo / "foreign" / "missing.md").resolve(), changed)

    def test_startup_change_sweep_with_unknown_scope_returns_no_index_inventory(self) -> None:
        conn = storage.open_db(self.cfg.index_path)
        try:
            conn.execute(
                "UPDATE chunks SET workspace_id = 'ws-b', "
                "source_path = 'foreign/missing.md' "
                "WHERE rowid = (SELECT MIN(rowid) FROM chunks)"
            )
            conn.commit()
        finally:
            conn.close()

        changed = indexer.files_changed_since_indexed(
            replace(self.cfg, workspace_id=None),
        ).paths

        self.assertNotIn((self.repo / "foreign" / "missing.md").resolve(), changed)

    def test_startup_change_sweep_reports_its_substages(self) -> None:
        report = indexer.files_changed_since_indexed(self.cfg)

        self.assertEqual(report.enumerated, 1)
        self.assertEqual(
            set(report.substages), {"enumeration_ms", "stat_ms", "compare_ms"},
        )
        self.assertTrue(all(value >= 0.0 for value in report.substages.values()))

    def test_startup_change_sweep_remembers_a_parsed_zero_chunk_file(self) -> None:
        """A file that projects to no chunks is not re-detected as new each start."""
        empty = self.repo / "docs" / "heading-only.md"
        empty.write_text("# Heading only\n")
        r = indexer.delta_update_for_file(self.cfg, empty)
        self.assertEqual(r["inserted"], 0)
        self.assertEqual(_chunk_count(self.cfg.index_path), 2)

        for _ in range(2):
            report = indexer.files_changed_since_indexed(self.cfg)
            self.assertNotIn(empty.resolve(), report.paths)

    def test_startup_change_sweep_reattempts_an_unsettled_parse(self) -> None:
        """An unreadable, malformed, or unsupported parse is not settled.

        Unsupported belongs with the transient verdicts: a size limit or a
        missing optional parser extra is a property of the installation, and
        the file must be re-attempted once that changes.
        """
        empty = self.repo / "docs" / "heading-only.md"
        empty.write_text("# Heading only\n")
        indexer.delta_update_for_file(self.cfg, empty)
        self.assertNotIn(empty.resolve(), indexer.files_changed_since_indexed(self.cfg).paths)

        for disposition in ("unreadable", "malformed", "unsupported"):
            conn = storage.open_db(self.cfg.index_path)
            try:
                conn.execute(
                    "UPDATE ingestion_report_entries SET parser_disposition = ? "
                    "WHERE entry_kind = 'parser' AND source_path = ?",
                    (disposition, "docs/heading-only.md"),
                )
                conn.commit()
            finally:
                conn.close()

            self.assertIn(
                empty.resolve(),
                indexer.files_changed_since_indexed(self.cfg).paths,
                disposition,
            )

    def test_startup_change_sweep_keeps_mtime_replay_when_the_inventory_is_unreadable(self) -> None:
        """An index whose inventory cannot be read still replays edits.

        The shared seeded index stays intact; the unreadable inventory (an
        older generation without the parser-entry table, a locked read) is
        simulated at the inventory seam.
        """
        edited = self.f
        future = time.time() + 120
        os.utime(edited, (future, future))

        with mock.patch.object(
            indexer, "_indexed_source_paths",
            side_effect=sqlite3.OperationalError("no such table"),
        ):
            report = indexer.files_changed_since_indexed(self.cfg)

        # The edit replays through the watermark; nothing is called new or
        # deleted on the strength of an inventory that could not be read, and
        # the report says which read it went without.
        self.assertEqual([p.resolve() for p in report.paths], [edited.resolve()])
        self.assertEqual(report.degraded, ('inventory',))

    def test_startup_change_sweep_replays_a_deleted_zero_chunk_file_once(self) -> None:
        """Deleting a remembered zero-chunk file is replayed, then forgotten."""
        empty = self.repo / "docs" / "heading-only.md"
        empty.write_text("# Heading only\n")
        indexer.delta_update_for_file(self.cfg, empty)
        empty.unlink()

        first = indexer.files_changed_since_indexed(self.cfg)
        self.assertIn(empty.resolve(), first.paths)
        r = indexer.delta_update_for_file(self.cfg, empty)
        self.assertEqual(r["action"], "deleted")
        second = indexer.files_changed_since_indexed(self.cfg)
        self.assertNotIn(empty.resolve(), second.paths)

    def test_delta_flags_unchanged_content_against_the_previous_parse(self) -> None:
        """An mtime-only touch is flagged; a real edit and a new file are not."""
        touched = indexer.delta_update_for_file(self.cfg, self.f)
        self.assertIs(touched["content_unchanged"], True)

        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n\n"
            f"## H2 C\n\n{LONG_BODY_C}\n"
        )
        edited = indexer.delta_update_for_file(self.cfg, self.f)
        self.assertIs(edited["content_unchanged"], False)

        fresh = self.repo / "docs" / "fresh.md"
        fresh.write_text(f"## Fresh\n\n{LONG_BODY_A}\n")
        created = indexer.delta_update_for_file(self.cfg, fresh)
        self.assertIs(created["content_unchanged"], False)

        self.f.unlink()
        deleted = indexer.delta_update_for_file(self.cfg, self.f)
        self.assertIsNone(deleted["content_unchanged"])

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

    def _doc(self, date: str, *, sealed: bool = False) -> str:
        status = "status: sealed\n" if sealed else ""
        return f"---\ndate: {date}\n{status}---\n\n{self._BODY}"

    def _h2_row(self, db_path: Path):
        conn = storage.open_db(db_path)
        try:
            # The H2 'Note' section chunk — stable across the frontmatter edit.
            return conn.execute(
                "SELECT id, corpus_date, corpus_state FROM chunks "
                "WHERE section_path = '## Note'"
            ).fetchone()
        finally:
            conn.close()

    def test_frontmatter_only_edit_restamps_unchanged_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            f.write_text(self._doc("2024-01-01"), encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)

            before = self._h2_row(cfg.index_path)
            self.assertEqual(before["corpus_date"], "2024-01-01")
            self.assertEqual(before["corpus_state"], "live")
            h2_id = before["id"]

            # Edit ONLY the frontmatter; the H2 body is byte-identical, so the
            # H2 chunk id does not change -> it is an `unchanged` chunk.
            f.write_text(self._doc("2026-05-31", sealed=True), encoding="utf-8")
            result = indexer.delta_update_for_file(cfg, f)

            # The H2 chunk was not re-inserted (its content is unchanged); the
            # only inserts/deletes are the preamble chunk that carries the
            # frontmatter text.
            self.assertGreaterEqual(result["unchanged"], 1)

            after = self._h2_row(cfg.index_path)
            self.assertEqual(after["id"], h2_id, "H2 chunk id must be stable")
            # The load-bearing assertions: the surviving chunk now carries the
            # NEW frontmatter-derived corpus_date and corpus_state, not the stale.
            self.assertEqual(after["corpus_date"], "2026-05-31")
            self.assertEqual(after["corpus_state"], "sealed")

            # A source-only header edit can also restore the same passage.
            f.write_text(self._doc("2026-05-31"), encoding="utf-8")
            result = indexer.delta_update_for_file(cfg, f)
            restored = self._h2_row(cfg.index_path)
            self.assertEqual(restored['id'], h2_id)
            self.assertEqual(restored['corpus_state'], 'live')
            self.assertTrue(result['facets_restamped'])

    def test_corpus_state_flip_signals_facets_restamped(self) -> None:
        # A facet-FILTER column flip (corpus_state live->sealed) on an
        # otherwise-unchanged chunk must set `facets_restamped` so the watcher
        # invalidates the searcher's facet-rowid cache. The seal arrives via
        # config (`sealed_globs`) with byte-identical file content, so the
        # delta sees zero inserts/deletes — only the facet column moved.
        import dataclasses

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            f.write_text(self._BODY, encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)

            sealed_cfg = dataclasses.replace(
                cfg,
                sources=tuple(
                    dataclasses.replace(src, sealed_globs=("docs/note.md",))
                    for src in cfg.sources
                ),
            )
            result = indexer.delta_update_for_file(sealed_cfg, f)
            self.assertEqual(result["inserted"], 0)
            self.assertEqual(result["deleted"], 0)
            self.assertGreaterEqual(result["unchanged"], 1)
            self.assertTrue(result["facets_restamped"])

            # Workspace exceptions also apply to declared sources, even when
            # their explicit sealing rule remains in place and bytes do not change.
            restored_cfg = dataclasses.replace(
                sealed_cfg, archive=ArchiveConfig(live_globs=('docs/note.md',)),
            )
            restored = indexer.delta_update_for_file(restored_cfg, f)
            self.assertEqual(restored['inserted'], 0)
            self.assertEqual(restored['deleted'], 0)
            self.assertTrue(restored['facets_restamped'])
            self.assertEqual(self._h2_row(cfg.index_path)['corpus_state'], 'live')

    def test_byte_identical_rewrite_does_not_signal_restamp(self) -> None:
        # A no-op editor save (identical bytes) re-stamps the same values, so
        # no facet-filter column moved -> facets_restamped stays False, sparing
        # an unnecessary vocab-cache invalidation on every file touch.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            doc = "---\ndate: 2024-01-01\n---\n\n" + self._BODY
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
            f.write_text(self._doc("2024-01-01"), encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)
            nonce_before = _meta(cfg.index_path, 'rebuild_nonce')

            f.write_text(self._doc("2026-05-31", sealed=True), encoding="utf-8")
            indexer.delta_update_for_file(cfg, f)

            # Publication remains valid, its invalidation marker advances, and
            # the surviving passage carries the current facets.
            self.assertIsNotNone(_meta(cfg.index_path, "indexed_at"))
            nonce_after = _meta(cfg.index_path, 'rebuild_nonce')
            self.assertIsNotNone(nonce_after)
            self.assertNotEqual(nonce_after, nonce_before)
            after = self._h2_row(cfg.index_path)
            self.assertEqual(after["corpus_date"], "2026-05-31")
            self.assertEqual(after["corpus_state"], "sealed")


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


class UnchangedProjectionShortCircuitTests(unittest.TestCase):
    """The watcher's bytes check answers a projected file whose bytes did not
    change without a delta, so a read-triggered or touched file costs no
    admission, no classification, and no index write."""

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

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_touched_file_is_answered_without_a_delta(self) -> None:
        nonce_before = _meta(self.cfg.index_path, "rebuild_nonce")
        os.utime(self.f, None)  # the mtime moves, the bytes do not

        result = indexer.unchanged_source_projection(self.cfg, self.f)

        self.assertIsNotNone(result)
        self.assertEqual(result["action"], "no_chunks")
        self.assertIs(result["content_unchanged"], True)
        self.assertEqual(result["unchanged"], 2)
        self.assertEqual(result["chunk_count"], 2)
        self.assertEqual((result["inserted"], result["deleted"]), (0, 0))
        self.assertEqual(result["source_path"], "docs/lessons.md")
        self.assertEqual(_meta(self.cfg.index_path, "rebuild_nonce"), nonce_before)

    def test_changed_new_and_deleted_files_fall_through_to_the_delta(self) -> None:
        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 C\n\n{LONG_BODY_C}\n"
        )
        self.assertIsNone(indexer.unchanged_source_projection(self.cfg, self.f))

        fresh = self.repo / "docs" / "fresh.md"
        fresh.write_text(f"## Fresh\n\n{LONG_BODY_A}\n")
        self.assertIsNone(indexer.unchanged_source_projection(self.cfg, fresh))

        self.f.unlink()
        self.assertIsNone(indexer.unchanged_source_projection(self.cfg, self.f))

    def test_an_unreadable_index_is_not_an_answer(self) -> None:
        cfg = replace(self.cfg, index_path=self.repo / "nowhere" / "index.db")
        self.assertIsNone(indexer.unchanged_source_projection(cfg, self.f))

    def test_a_file_another_source_now_owns_falls_through(self) -> None:
        """A renamed or reordered `[[sources]]` block re-projects its file
        under the new owner even when the bytes did not change."""
        renamed = replace(
            self.cfg, sources=(replace(self.cfg.sources[0], name="renamed"),),
        )
        self.assertIsNone(indexer.unchanged_source_projection(renamed, self.f))
        self.assertIsNotNone(indexer.unchanged_source_projection(self.cfg, self.f))

    def test_the_answer_never_takes_a_write_handle(self) -> None:
        with mock.patch.object(
            storage, "open_db", side_effect=AssertionError("write handle"),
        ):
            self.assertIsNotNone(indexer.unchanged_source_projection(self.cfg, self.f))

    def test_a_stale_embedding_identity_is_left_to_the_delta(self) -> None:
        """The delta refuses an index whose embedding identity moved and the
        watcher pauses on that refusal; a replay must not hide the drift."""
        with mock.patch.object(
            indexer, "_embed_compat_mismatch", return_value="contract moved",
        ):
            self.assertIsNone(indexer.unchanged_source_projection(self.cfg, self.f))


class _CountingClassifier:
    """A classifier that records every section it is asked to stamp."""

    version = "stub@1"
    tau_version = "stub-tau"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def classify_batch(self, texts, *, on_progress=None):
        from daecore.inference.classifier import FacetStamps

        self.seen.extend(texts)
        return [
            FacetStamps(
                content_types=("mechanism",),
                posteriors={"mechanism": 0.7},
                classifier_version=self.version,
                tau_version=self.tau_version,
            )
            for _ in texts
        ]


class DeltaStampReuseTests(unittest.TestCase):
    """An edit re-classifies only the sections whose content changed; the
    sections that survived keep the stamps the index already holds."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        (self.repo / "docs").mkdir()
        self.f = self.repo / "docs" / "lessons.md"
        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n"
        )
        self.cfg = _make_config(self.repo)
        self.classifier = _CountingClassifier()
        with mock.patch.object(
            indexer, "_load_ingest_classifier", return_value=self.classifier,
        ):
            _seed(self.cfg)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _stamped_versions(self) -> set[str | None]:
        conn = storage.open_db(self.cfg.index_path)
        try:
            rows = conn.execute(
                "SELECT classifier_version FROM chunks WHERE source_path = ?",
                ("docs/lessons.md",),
            ).fetchall()
        finally:
            conn.close()
        return {row[0] for row in rows}

    def test_only_the_new_section_reaches_the_classifier(self) -> None:
        self.assertEqual(len(self.classifier.seen), 2, "seed stamps both sections")
        self.assertEqual(self._stamped_versions(), {"stub@1"})
        self.classifier.seen.clear()

        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n\n"
            f"## H2 C\n\n{LONG_BODY_C}\n"
        )
        with mock.patch.object(
            indexer, "_load_ingest_classifier", return_value=self.classifier,
        ):
            result = indexer.delta_update_for_file(self.cfg, self.f)

        self.assertEqual(result["inserted"], 1)
        self.assertEqual(result["unchanged"], 2)
        self.assertEqual(len(self.classifier.seen), 1)
        self.assertIn(LONG_BODY_C, self.classifier.seen[0])
        self.assertEqual(self._stamped_versions(), {"stub@1"})
        self.assertEqual(_chunk_count(self.cfg.index_path), 3)

    def test_a_touched_file_never_reaches_the_classifier(self) -> None:
        self.classifier.seen.clear()
        os.utime(self.f, None)
        with mock.patch.object(
            indexer, "_load_ingest_classifier", return_value=self.classifier,
        ):
            result = indexer.delta_update_for_file(self.cfg, self.f)
        self.assertEqual(result["action"], "no_chunks")
        self.assertEqual(self.classifier.seen, [])


if __name__ == "__main__":
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation."""
    yield
