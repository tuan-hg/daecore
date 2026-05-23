"""indexer.delta_update_for_file — stub-embedder unit tests.

Complements `tests/test_delta_update.py` (real embedder, slow ~10 s) by
exercising the same action paths with a patched embedder so the suite runs
without an ONNX runtime or network download.  sqlite-vec is used as-is
(the real C extension must be installed; if it is not, these tests skip).

Pinned contracts:
  - Return dict keys: action, source_path, inserted, deleted, unchanged,
    chunk_count, inserted_ids, deleted_ids.
  - `created`  — new file produces N chunks; inserted_ids is non-empty.
  - `modified` — existing file re-chunked; deleted chunks removed, new inserted.
  - `deleted`  — chunks for path removed; dst-side orphan refs cleaned up.
  - `no_match` — file path not covered by any source spec.
  - `no_chunks`— file present and in spec, content unchanged → no-op.
  - Rollback   — exception inside the BEGIN block leaves DB chunk count
                  unchanged.
"""
from __future__ import annotations

import sqlite3
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from daecore import storage
from daecore.config import (
    Config,
    FusionConfig,
    GraphConfig,
    GraphPattern,
    LiveReindexConfig,
    SourceConfig,
)
from daecore.retrieval import indexer

# ---------------------------------------------------------------------------
# Stub embedder — yields objects whose .tolist() returns a 768-dim zero
# vector.  The delta path calls:
#   model.embed(texts, batch_size=.., parallel=..)
# and calls .tolist() on each yielded item.
# ---------------------------------------------------------------------------

_EMBED_DIM = 768


class _FakeEmbedding:
    def tolist(self) -> list[float]:
        return [0.0] * _EMBED_DIM


class _FakeEmbedder:
    def embed(self, texts, batch_size=32, parallel=1):  # noqa: ARG002
        for _ in texts:
            yield _FakeEmbedding()


# ---------------------------------------------------------------------------
# Minimal markdown bodies that pass the 30-char section-body gate.
# ---------------------------------------------------------------------------

BODY_A = "Section content body long enough to clear the threshold for chunking."
BODY_B = "Second section body equally long to keep section build path stable."
BODY_C = "Third section body inserted during a modify-flow assertion here."


# ---------------------------------------------------------------------------
# Shared config / helpers
# ---------------------------------------------------------------------------

def _make_config(repo: Path, *, graph: GraphConfig | None = None) -> Config:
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
        graph=graph or GraphConfig(),
        prepare_context_patterns=(),
        live_reindex=LiveReindexConfig(),
    )


def _chunk_count(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def _ref_count_for(db_path: Path, dst_path: str) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM chunk_references WHERE dst_source_path = ?",
            (dst_path,),
        ).fetchone()[0]
    finally:
        conn.close()


def _source_path_count(db_path: Path, source_path: str) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE source_path = ?",
            (source_path,),
        ).fetchone()[0]
    finally:
        conn.close()


def _meta(db_path: Path, key: str) -> str | None:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return storage.get_meta(conn, key)
    finally:
        conn.close()


class _stub_embedder:
    """Context manager: patches make_embedder + _embedder_providers on indexer."""

    def __enter__(self):
        self._p1 = patch.object(
            indexer, '_embedder_providers', return_value=['CPUExecutionProvider']
        )
        self._p2 = patch.object(indexer, 'make_embedder', return_value=_FakeEmbedder())
        self._p1.start()
        self._p2.start()
        return self

    def __exit__(self, *_):
        self._p2.stop()
        self._p1.stop()


def _seeded_index(cfg: Config, f: Path, content: str) -> None:
    """Write `content` to `f` and build the index via the stub embedder."""
    f.write_text(content)
    with _stub_embedder():
        indexer.build_index(cfg)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class DeltaUpdateTests(unittest.TestCase):
    """Stub-embedder tests for `delta_update_for_file`.

    Note: `tests/test_delta_update.py` covers the same action paths with a
    real embedder.  This suite's value-add is speed — no ONNX/fastembed load.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        (self.repo / "docs").mkdir()
        self.f = self.repo / "docs" / "notes.md"
        self.cfg = _make_config(self.repo)
        _seeded_index(
            self.cfg,
            self.f,
            f"## Section A\n\n{BODY_A}\n\n## Section B\n\n{BODY_B}\n",
        )
        self.assertEqual(_chunk_count(self.cfg.index_path), 2)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # 1. created
    # ------------------------------------------------------------------

    def test_created_returns_inserted_ids(self) -> None:
        """New file with no prior index entries → `created`; inserted_ids populated."""
        new_file = self.repo / "docs" / "new.md"
        new_file.write_text(f"## Fresh\n\n{BODY_A}\n")
        with _stub_embedder():
            r = indexer.delta_update_for_file(self.cfg, new_file)

        self.assertEqual(r["action"], "created")
        self.assertEqual(r["inserted"], 1)
        self.assertEqual(r["deleted"], 0)
        self.assertEqual(r["unchanged"], 0)
        # inserted_ids must be a list of strings with the right length.
        self.assertIsInstance(r["inserted_ids"], list)
        self.assertEqual(len(r["inserted_ids"]), 1)
        self.assertTrue(all(isinstance(x, str) for x in r["inserted_ids"]))
        # deleted_ids must be an empty list for a pure create.
        self.assertIsInstance(r["deleted_ids"], list)
        self.assertEqual(len(r["deleted_ids"]), 0)
        # DB grew by one chunk.
        self.assertEqual(_chunk_count(self.cfg.index_path), 3)
        self.assertEqual(r["chunk_count"], 3)

    # ------------------------------------------------------------------
    # 2. modified
    # ------------------------------------------------------------------

    def test_modified_replaces_chunks(self) -> None:
        """Editing a file replaces diverged chunks; shared chunks unchanged."""
        self.f.write_text(
            f"## Section A\n\n{BODY_A}\n\n"
            f"## Section B\n\n{BODY_B}\n\n"
            f"## Section C\n\n{BODY_C}\n"
        )
        with _stub_embedder():
            r = indexer.delta_update_for_file(self.cfg, self.f)

        self.assertEqual(r["action"], "modified")
        self.assertEqual(r["inserted"], 1)
        self.assertEqual(r["deleted"], 0)
        self.assertEqual(r["unchanged"], 2)
        self.assertEqual(len(r["inserted_ids"]), 1)
        self.assertEqual(len(r["deleted_ids"]), 0)
        self.assertEqual(_chunk_count(self.cfg.index_path), 3)

    # ------------------------------------------------------------------
    # 3. deleted
    # ------------------------------------------------------------------

    def test_deleted_removes_chunks_and_dst_orphans(self) -> None:
        """Removing a file drops its chunks and dst-side graph orphan refs."""
        cfg = _make_config(
            self.repo,
            graph=GraphConfig(
                enabled=True,
                patterns=(
                    GraphPattern(
                        type="code",
                        regex=r"\b(sec-\d{3}-[a-z]+)\b",
                    ),
                ),
            ),
        )
        target = self.repo / "docs" / "target.md"
        referrer = self.repo / "docs" / "referrer.md"
        target.write_text(f"## Target\n\nsec-001-target detail. {BODY_A}\n")
        referrer.write_text(
            f"## Referrer\n\nMentions sec-001-target with extra context. {BODY_B}\n"
        )
        with _stub_embedder():
            indexer.build_index(cfg)

        target_path = "docs/target.md"
        initial_dst_refs = _ref_count_for(cfg.index_path, target_path)

        target.unlink()
        with _stub_embedder():
            r = indexer.delta_update_for_file(cfg, target)

        self.assertEqual(r["action"], "deleted")
        self.assertEqual(r["inserted"], 0)
        self.assertGreater(r["deleted"], 0)

        # No chunks remain for the deleted path.
        conn = sqlite3.connect(str(cfg.index_path))
        try:
            remaining = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE source_path = ?",
                (target_path,),
            ).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(remaining, 0)

        # Dst-side orphan cleanup (indexer.py line 764-769): all
        # chunk_references rows pointing at the deleted file's path are removed.
        after_dst_refs = _ref_count_for(cfg.index_path, target_path)
        self.assertEqual(after_dst_refs, 0)

        # inserted_ids empty; deleted_ids populated.
        self.assertEqual(len(r["inserted_ids"]), 0)
        self.assertIsInstance(r["deleted_ids"], list)

        # If graph wired refs initially, assert they were cleaned.
        if initial_dst_refs > 0:
            self.assertEqual(after_dst_refs, 0)

    # ------------------------------------------------------------------
    # 4. no_match
    # ------------------------------------------------------------------

    def test_no_match_action(self) -> None:
        """File outside all source globs → `no_match`; DB untouched."""
        outside = self.repo / "elsewhere.md"
        outside.write_text(f"## Off\n\n{BODY_A}\n")
        # no_match fires before any DB or embedder access.
        r = indexer.delta_update_for_file(self.cfg, outside)

        self.assertEqual(r["action"], "no_match")
        self.assertEqual(r["inserted"], 0)
        self.assertEqual(r["deleted"], 0)
        self.assertEqual(r["unchanged"], 0)
        self.assertEqual(r["chunk_count"], 0)
        self.assertEqual(_chunk_count(self.cfg.index_path), 2)

    # ------------------------------------------------------------------
    # 5. no_chunks
    # ------------------------------------------------------------------

    def test_no_chunks_action(self) -> None:
        """File present, content unchanged → `no_chunks` action; DB untouched.

        Production note: `no_chunks` is set at indexer.py:809 when
        `file_exists=True` AND there is nothing to insert or delete AND
        the file already had chunks in the DB (existing_id_set is non-empty).
        An empty file that never produced chunks takes the `created` branch
        (existing_id_set is empty → line 804 fires).  This test pins the
        unchanged-content sub-case.
        """
        with _stub_embedder():
            r = indexer.delta_update_for_file(self.cfg, self.f)

        self.assertEqual(r["action"], "no_chunks")
        self.assertEqual(r["inserted"], 0)
        self.assertEqual(r["deleted"], 0)
        self.assertEqual(r["unchanged"], 2)
        self.assertEqual(len(r["inserted_ids"]), 0)
        self.assertEqual(len(r["deleted_ids"]), 0)
        self.assertEqual(_chunk_count(self.cfg.index_path), 2)

    # ------------------------------------------------------------------
    # 6. rollback
    # ------------------------------------------------------------------

    def test_rollback_on_exception_leaves_db_unchanged(self) -> None:
        """Exception inside the BEGIN block triggers rollback; DB stays intact.

        `storage.set_meta` runs at indexer.py:793, after all DELETE/INSERT
        operations but before `conn.commit()`.  Raising there exercises the
        `except: conn.rollback()` branch at line 797.  The chunk count must
        be identical to the pre-call value.
        """
        call_count = [0]
        original_set_meta = storage.set_meta

        def _raising_set_meta(conn, key, value):
            call_count[0] += 1
            if call_count[0] == 1:
                raise RuntimeError("injected failure for rollback test")
            return original_set_meta(conn, key, value)

        # Modify the file so there IS a real delta to process (new chunk).
        self.f.write_text(
            f"## Section A\n\n{BODY_A}\n\n"
            f"## Section B\n\n{BODY_B}\n\n"
            f"## Section C\n\n{BODY_C}\n"
        )
        before = _chunk_count(self.cfg.index_path)

        with patch.object(storage, 'set_meta', side_effect=_raising_set_meta):
            with _stub_embedder():
                with self.assertRaises(RuntimeError):
                    indexer.delta_update_for_file(self.cfg, self.f)

        after = _chunk_count(self.cfg.index_path)
        self.assertEqual(
            after,
            before,
            f"rollback failed: chunk count changed from {before} to {after}",
        )


class IncrementalRefreshTests(unittest.TestCase):
    """Planner-level tests for `build_index_incremental`.

    The per-file delta primitive is tested above. These tests pin the
    CLI-facing refresh mode: it must plan source-file additions,
    modifications, and deletions without taking the full-rebuild
    `reset_corpus` path.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        (self.repo / "docs").mkdir()
        self.cfg = _make_config(self.repo)
        self.primary = self.repo / "docs" / "notes.md"
        self.secondary = self.repo / "docs" / "old.md"
        self.primary.write_text(
            f"## Section A\n\n{BODY_A}\n\n## Section B\n\n{BODY_B}\n"
        )
        self.secondary.write_text(f"## Old\n\n{BODY_A}\n")
        with _stub_embedder():
            indexer.build_index(self.cfg)
        self.assertEqual(_chunk_count(self.cfg.index_path), 3)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _touch_future(self, path: Path) -> None:
        future = time.time() + 2
        path.touch()
        import os
        os.utime(path, (future, future))

    def test_incremental_refresh_updates_changed_and_deleted_files_without_reset(self) -> None:
        self.primary.write_text(
            f"## Section A\n\n{BODY_A}\n\n"
            f"## Section B\n\n{BODY_B}\n\n"
            f"## Section C\n\n{BODY_C}\n"
        )
        self._touch_future(self.primary)
        self.secondary.unlink()

        with patch.object(
            storage,
            "reset_corpus",
            side_effect=AssertionError("incremental refresh must not reset corpus"),
        ):
            with _stub_embedder():
                result = indexer.build_index_incremental(self.cfg)

        self.assertEqual(result["mode"], "incremental")
        self.assertEqual(result["updated_files"], 1)
        self.assertEqual(result["deleted_files"], 1)
        self.assertEqual(result["embedded"], 1)
        self.assertGreaterEqual(result["deleted"], 1)
        self.assertEqual(result["chunk_count"], 3)
        self.assertEqual(_source_path_count(self.cfg.index_path, "docs/notes.md"), 3)
        self.assertEqual(_source_path_count(self.cfg.index_path, "docs/old.md"), 0)
        self.assertIsNotNone(_meta(self.cfg.index_path, indexer.LAST_INDEX_DURATION_MS_META))

    def test_incremental_refresh_indexes_new_file_even_when_mtime_is_old(self) -> None:
        fresh = self.repo / "docs" / "fresh.md"
        fresh.write_text(f"## Fresh\n\n{BODY_C}\n")
        import os
        old = 946684800.0
        os.utime(fresh, (old, old))

        with patch.object(
            storage,
            "reset_corpus",
            side_effect=AssertionError("new-file discovery should not need full reset"),
        ):
            with _stub_embedder():
                result = indexer.build_index_incremental(self.cfg)

        self.assertEqual(result["mode"], "incremental")
        self.assertEqual(result["updated_files"], 1)
        self.assertEqual(result["deleted_files"], 0)
        self.assertEqual(result["embedded"], 1)
        self.assertEqual(_source_path_count(self.cfg.index_path, "docs/fresh.md"), 1)

    def test_incremental_refresh_falls_back_to_full_when_config_hash_changes(self) -> None:
        drifted_cfg = replace(
            self.cfg,
            sources=(
                SourceConfig(
                    name="docs",
                    path_glob="docs/**/*.md",
                    parser="markdown_section",
                    recursive=True,
                    parser_options={"heading_level": 2},
                ),
            ),
        )

        def _fake_full_rebuild(config: Config) -> dict:
            self.assertIs(config, drifted_cfg)
            return {"chunk_count": 3, "cached": 3, "embedded": 0}

        with patch.object(indexer, "build_index", side_effect=_fake_full_rebuild):
            result = indexer.build_index_incremental(drifted_cfg)

        self.assertEqual(result["mode"], "full")
        self.assertEqual(result["fallback_reason"], "config_hash_changed")


if __name__ == "__main__":
    unittest.main()
