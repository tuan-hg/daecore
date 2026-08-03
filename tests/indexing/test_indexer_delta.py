"""indexer.delta_update_for_file — stub-embedder unit tests.

Complements `tests/test_delta_update.py` (real embedder, slow ~10 s) by
exercising the same action paths with a patched embedder so the suite runs
without an ONNX runtime or network download.  sqlite-vec is used as-is
(the real C extension must be installed; if it is not, these tests skip).

Pinned contracts:
  - Return dict keys: action, source_path, inserted, deleted, unchanged,
    chunk_count, inserted_ids, deleted_ids, and parse_outcome when parsing ran.
  - `created`  — new file produces N chunks; inserted_ids is non-empty.
  - `modified` — existing file re-chunked; deleted chunks removed, new inserted.
  - `deleted`  — chunks for path removed; dst-side orphan refs cleaned up.
  - `no_match` — file path not covered by any source spec.
  - `no_chunks`— file present and in spec, content unchanged → no-op.
  - Rollback   — exception inside the BEGIN block leaves DB chunk count
                  unchanged.
"""
from __future__ import annotations

import hashlib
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
    LiveReindexConfig,
    SourceConfig,
)
from daecore.retrieval import indexer

# ---------------------------------------------------------------------------
# Stub embedder — yields numeric vectors through the same iterable contract as
# the production embedder.
# ---------------------------------------------------------------------------

_EMBED_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=32, parallel=1):  # noqa: ARG002
        for _ in texts:
            yield [0.0] * _EMBED_DIM


# ---------------------------------------------------------------------------
# Minimal markdown bodies that pass the 30-char section-body gate.
# ---------------------------------------------------------------------------

BODY_A = "Section content body long enough to clear the threshold for chunking."
BODY_B = "Second section body equally long to keep section build path stable."
BODY_C = "Third section body inserted during a modify-flow assertion here."


# ---------------------------------------------------------------------------
# Shared config / helpers
# ---------------------------------------------------------------------------

_WSID = "ws-a"

# Regression guard: `delta_update_for_file` must resolve the generation pointer
# before its exists-gate (indexer.py ~L1600). Under the generational layout the
# bare index.db is retired by prune_generations, so a raw gate would make every
# delta a silent no-op until the next full refresh. Fixed in src; this suite
# keeps production's exact call shape as the guard.


def _make_config(repo: Path) -> Config:
    # `workspace_id=_WSID`: `_seeded_index` builds through the SOLE global core,
    # which tags chunks with this id; the subsequent
    # delta_update_for_file calls scope by the same id so they match.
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
        live_reindex=LiveReindexConfig(),
        workspace_id=_WSID,
    )


# Seeds go through the generational build (index.db.gen-NNNN + pointer flip)
# and fresh installs encrypt, so every read/write helper opens through the
# storage boundary — it resolves both the pointer and the installation-global
# index key. A raw sqlite3.connect on the logical base path would create an
# empty plaintext sibling (or fail to read the encrypted generation).

def _chunk_count(db_path: Path) -> int:
    conn = storage.open_db(str(db_path))
    try:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def _source_path_count(db_path: Path, source_path: str) -> int:
    conn = storage.open_db(str(db_path))
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE source_path = ?",
            (source_path,),
        ).fetchone()[0]
    finally:
        conn.close()


def _meta(db_path: Path, key: str) -> str | None:
    conn = storage.open_db(str(db_path))
    try:
        return storage.get_meta(conn, key)
    finally:
        conn.close()


def _set_watermark(db_path: Path, epoch: float) -> None:
    """Force the index freshness watermark to a fixed value.

    Discovery (`files_modified_since_indexed`) keys off `indexed_at_micro`
    first, then `indexed_at` (see `_indexed_at_threshold`). Both are set so
    a test can place the watermark decades in the past, well below file
    mtimes it also fixes — making mid-batch-failure re-discovery
    deterministic regardless of the real wall clock.
    """
    conn = storage.open_db(str(db_path))
    try:
        storage.set_meta(conn, "indexed_at", str(int(epoch)))
        storage.set_meta(conn, "indexed_at_micro", repr(float(epoch)))
        conn.commit()
    finally:
        conn.close()


def _facet_snapshot(db_path: Path) -> dict[str, tuple]:
    """{chunk_id: (content, deterministic facet/coordinate columns)} for
    delta-vs-full parity.

    Compares the full chunk identity AND every deterministic facet/coordinate
    column the searcher consults — not just chunk counts — so a delta that
    lands the right rows with the wrong stamps still fails the parity
    assertion. Occurrence identities and build-clock stamps (observed_at,
    served_from, revision_occurrence_id, ...) legitimately differ between a
    delta-updated index and a fresh full build, so they stay out of the
    snapshot.
    """
    conn = storage.open_db(str(db_path))
    try:
        rows = conn.execute(
            "SELECT id, content, content_type, origin, origin_subtype, "
            "corpus_state, facet_confidence, zone, corpus_date FROM chunks"
        ).fetchall()
    finally:
        conn.close()
    return {
        r["id"]: (
            r["content"], r["content_type"], r["origin"],
            r["origin_subtype"], r["corpus_state"], r["facet_confidence"],
            r["zone"], r["corpus_date"],
        )
        for r in rows
    }


class _stub_embedder:
    """Context manager: neutralize the indexer's heavy/non-deterministic ingest
    models -- the embedder (make_embedder + _embedder_providers) AND the
    comprehension classifier.

    The classifier stamps `facet_confidence` from a BATCHED forward pass whose
    per-text result depends on batch composition (dynamic padding). A full build
    classifies every chunk in one batch; a delta classifies only the changed
    file's chunks -- so the SAME chunk lands a tiny float-different confidence on
    the two paths, breaking the delta-vs-full parity assertions on exact
    equality. Forcing the classifier off makes facet stamping deterministically
    NULL on both paths, isolating the parity tests to chunk + deterministic-facet
    identity (their actual intent). The unit suite is meant to run model-free
    (tests/conftest.py pops the classifier env, but `cc.load_default()` can still
    find a fallback bundle, so disable it here at the seam)."""

    def __enter__(self):
        self._p1 = patch.object(
            indexer, '_embedder_providers', return_value=['CPUExecutionProvider']
        )
        self._p2 = patch.object(indexer, 'make_embedder', return_value=_FakeEmbedder())
        self._p3 = patch.object(indexer, '_load_ingest_classifier', return_value=None)
        self._p1.start()
        self._p2.start()
        self._p3.start()
        return self

    def __exit__(self, *_):
        self._p3.stop()
        self._p2.stop()
        self._p1.stop()


def _seed_via_global_core(cfg: Config) -> dict:
    """Build `cfg` through the SOLE global build core.

    The single-repo build core was deleted; the global core loops over
    registered workspaces and re-resolves each from disk. These tests build
    their Config in-memory, so register ONE workspace and patch the resolver to
    return `cfg` verbatim. Builds into `cfg.index_path`; chunks are tagged
    `cfg.workspace_id` so the delta path (scoped by that id) matches. Call inside
    a `_stub_embedder()` context.
    """
    from daecore.workspace.registry import (
        WorkspaceEntry,
        load_registry,
        register_workspace,
    )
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
    with patch.object(indexer, "_resolve_workspace_config", return_value=cfg):
        return indexer.build_global_index(cfg, load_registry())


def _seeded_index(cfg: Config, f: Path, content: str) -> None:
    """Write `content` to `f` and build the index via the stub embedder."""
    f.write_text(content)
    with _stub_embedder():
        _seed_via_global_core(cfg)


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
        # The build core's memory projection leaves its encrypted store
        # connection to garbage collection; on Windows the open handle blocks
        # TemporaryDirectory cleanup, so collect before removing the tree.
        import gc
        gc.collect()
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

    def test_deleted_removes_chunks(self) -> None:
        """Removing a file drops every chunk owned by that source path."""
        cfg = _make_config(self.repo)
        target = self.repo / "docs" / "target.md"
        referrer = self.repo / "docs" / "referrer.md"
        target.write_text(f"## Target\n\nsec-001-target detail. {BODY_A}\n")
        referrer.write_text(
            f"## Referrer\n\nMentions sec-001-target with extra context. {BODY_B}\n"
        )
        with _stub_embedder():
            _seed_via_global_core(cfg)

        target_path = "docs/target.md"
        target.unlink()
        with _stub_embedder():
            r = indexer.delta_update_for_file(cfg, target)

        self.assertEqual(r["action"], "deleted")
        self.assertEqual(r["inserted"], 0)
        self.assertGreater(r["deleted"], 0)

        # No chunks remain for the deleted path.
        conn = storage.open_db(str(cfg.index_path))
        try:
            remaining = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE source_path = ?",
                (target_path,),
            ).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(remaining, 0)

        # inserted_ids empty; deleted_ids populated.
        self.assertEqual(len(r["inserted_ids"]), 0)
        self.assertIsInstance(r["deleted_ids"], list)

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

    def test_malformed_structured_file_returns_parse_outcome_evidence(self) -> None:
        malformed = self.repo / "docs" / "broken.csv"
        malformed.write_text('id,detail\n1,"unterminated\n', encoding="utf-8")
        csv_cfg = replace(
            self.cfg,
            sources=(
                SourceConfig(
                    name="tables",
                    path_glob="docs/**/*.csv",
                    parser="auto",
                    recursive=True,
                ),
            ),
        )

        with _stub_embedder():
            result = indexer.delta_update_for_file(csv_cfg, malformed)

        self.assertEqual(result["action"], "created")
        self.assertEqual(result["inserted"], 0)
        self.assertEqual(result["parse_outcome"]["disposition"], "malformed")
        self.assertEqual(result["parse_outcome"]["reason"], "csv_malformed")
        self.assertEqual(
            result["parse_outcome"]["input_content_hash"],
            hashlib.sha256(malformed.read_bytes()).hexdigest(),
        )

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


class DeltaDurabilityTests(unittest.TestCase):
    """Delta-path durability: a delta must converge on the same index a full
    rebuild produces, even across a mid-batch failure or a duplicate chunk_id.
    """

    # Fixed timestamps decades in the past, separated so file mtimes sit just
    # above the seeded watermark. A correct deferred bump leaves the watermark
    # here on failure (mtimes stay above it → re-discovery works); a buggy
    # per-file bump jumps the watermark to ~now (≈1.78e9), overshooting these
    # mtimes so the unprocessed file is skipped on retry. Decade-wide gaps
    # remove all sub-second clock flakiness.
    _PAST_WATERMARK = 1_000_000_000.0  # ~2001-09-09
    _PAST_MTIME = 1_000_000_500.0      # same era, just after the watermark

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        (self.repo / "docs").mkdir()
        self.cfg = _make_config(self.repo)
        # Two indexed files so an incremental batch spans more than one delta.
        self.a = self.repo / "docs" / "a.md"
        self.b = self.repo / "docs" / "b.md"
        self.a.write_text(f"## Alpha\n\n{BODY_A}\n")
        self.b.write_text(f"## Beta\n\n{BODY_B}\n")
        with _stub_embedder():
            _seed_via_global_core(self.cfg)
        self.assertEqual(_chunk_count(self.cfg.index_path), 2)

    def tearDown(self) -> None:
        # See DeltaUpdateTests.tearDown: drop the build's collectable store
        # handle before removing the tree (Windows unlink-while-open).
        import gc
        gc.collect()
        self._tmp.cleanup()

    def _full_build_snapshot(self) -> dict[str, tuple]:
        """Build the current on-disk corpus from scratch in a sibling index
        and return its facet snapshot — the parity oracle.
        """
        sibling = self.repo / "full.db"
        full_cfg = replace(self.cfg, index_path=sibling)
        with _stub_embedder():
            _seed_via_global_core(full_cfg)
        snap = _facet_snapshot(sibling)
        # The build installs a generation + pointer; the bare sibling path may
        # never exist. Sweep every artifact of the sibling index.
        for leftover in self.repo.glob("full.db*"):
            leftover.unlink(missing_ok=True)
        return snap

    # ------------------------------------------------------------------
    # FIX 1 — the single-file watcher path still advances the watermark
    # ------------------------------------------------------------------

    def test_single_file_delta_bumps_watermark_by_default(self) -> None:
        """A direct `delta_update_for_file` (watcher path, default args) must
        still advance the freshness watermark per file.

        `rebuild_nonce` is a fresh uuid4 on every bump, so it differs whenever
        the bump fired — robust to same-second `indexed_at` collisions.
        """
        before_nonce = _meta(self.cfg.index_path, "rebuild_nonce")
        self.a.write_text(f"## Alpha\n\n{BODY_A}\n\n## Gamma\n\n{BODY_C}\n")
        with _stub_embedder():
            indexer.delta_update_for_file(self.cfg, self.a)
        after_nonce = _meta(self.cfg.index_path, "rebuild_nonce")
        self.assertNotEqual(
            before_nonce,
            after_nonce,
            "single-file delta must bump the freshness watermark (rebuild_nonce)",
        )

    def test_bump_index_watermark_advances_meta_under_generational_layout(self) -> None:
        """`_bump_index_watermark` (the batched-refresh finalizer, distinct from
        the per-file bump above) must resolve the pointer before its exists-gate.
        A generational build retires the bare index.db, so a raw
        `Path(config.index_path).exists()` gate is False and the freshness meta
        (indexed_at / rebuild_nonce) silently never advances after a batched
        incremental refresh — staleness detection and nonce-keyed cache
        invalidation then read forever-stale meta.
        """
        self.assertFalse(
            Path(self.cfg.index_path).exists(),
            "precondition: the generational build leaves no bare index.db",
        )
        before = _meta(self.cfg.index_path, "rebuild_nonce")
        indexer._bump_index_watermark(self.cfg)
        after = _meta(self.cfg.index_path, "rebuild_nonce")
        self.assertNotEqual(
            before, after,
            "_bump_index_watermark must advance the watermark on the resolved index",
        )

    # ------------------------------------------------------------------
    # FIX 2 — a duplicate chunk_id must dedupe like a full build, not roll back
    # ------------------------------------------------------------------

    def test_duplicate_chunk_id_dedupes_like_full_build(self) -> None:
        """An edit whose parse yields a duplicate chunk_id (two identical H2
        sections) must succeed and produce a full-build-identical index.

        Mutation (no dedupe): both duplicate chunks reach `to_insert`; the
        second `insert_chunk` hits the FTS5/vec0 rowid uniqueness constraint
        and rolls the delta back — where a full build of the same corpus
        collapses them and succeeds. The control assertion below proves the
        corpus genuinely produces a colliding chunk_id.
        """
        dup_body = "Duplicate section body long enough to clear the chunking gate here."
        # Control: confirm the corpus genuinely yields a colliding chunk_id, so
        # this test is non-vacuous (a parser that disambiguated would void it).
        # FLAGGED (Rule B): "markdown_section" no longer registered; "auto" dispatches
        # to parse_sections for this H2 content, producing the same duplicate chunk_ids.
        from daecore.parsers import get as get_parser
        self.a.write_text(f"## Dup\n\n{dup_body}\n\n## Dup\n\n{dup_body}\n")
        parsed = list(get_parser("auto")(self.a, "docs", {}, self.repo))
        ids = [
            storage.chunk_id(c["content"], c.get("source_path", ""), c.get("section_path"))
            for c in parsed
        ]
        self.assertLess(
            len(set(ids)), len(ids),
            "test corpus must produce a duplicate chunk_id for this to be meaningful",
        )

        with _stub_embedder():
            r = indexer.delta_update_for_file(self.cfg, self.a)
        # Delta succeeded (no rollback). Only the deduped single chunk inserts.
        self.assertEqual(r["action"], "modified")
        self.assertEqual(_source_path_count(self.cfg.index_path, "docs/a.md"), 1)

        delta_snap = _facet_snapshot(self.cfg.index_path)
        full_snap = self._full_build_snapshot()
        self.assertEqual(
            delta_snap,
            full_snap,
            "delta with a duplicate chunk_id must equal a full rebuild of the "
            "identical corpus (both dedupe first-write-wins)",
        )


class WorkspaceAwareDeltaTests(unittest.TestCase):
    """A live per-chunk delta in the shared global index must be workspace-scoped.

    Two absorbed workspaces can carry an identically-named file at the same
    relative path (`docs/notes.md`). In the shared `~/.daecore/index.db` their
    chunks are distinguished only by the workspace-namespaced `chunk_id` + the
    `workspace_id` column. A delta on workspace A's file must touch ONLY A's
    rows: it must compute workspace-scoped chunk ids (so the SELECT of existing
    rows hits A's, not B's) and scope its DELETE by `(source_path AND
    workspace_id)` so B's same-relative-path chunk survives untouched.
    """

    _WS_A = "ws-alpha"
    _WS_B = "ws-beta"

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        # One shared global index; two workspace roots each with docs/notes.md.
        self.shared_index = self.root / "shared.db"
        self.repo_a = self.root / "alpha"
        self.repo_b = self.root / "beta"
        (self.repo_a / "docs").mkdir(parents=True)
        (self.repo_b / "docs").mkdir(parents=True)
        self.file_a = self.repo_a / "docs" / "notes.md"
        self.file_b = self.repo_b / "docs" / "notes.md"
        # Distinct bodies so a cross-workspace clobber is observable in content,
        # not just counts.
        self.file_a.write_text(f"## Alpha A\n\n{BODY_A}\n")
        self.file_b.write_text(f"## Beta B\n\n{BODY_B}\n")
        self._seed_shared_index()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _cfg_for(self, repo: Path, workspace_id: str) -> Config:
        """Per-workspace config pointed at the SHARED global index, tagged with
        the workspace id and marked global (mirrors `_resolve_workspace_config`).
        """
        return replace(
            _make_config(repo),
            index_path=self.shared_index,
            workspace_id=workspace_id,
            is_global=True,
        )

    def _seed_shared_index(self) -> None:
        """Build the shared index directly: insert each workspace's single chunk
        with its workspace-namespaced id + workspace_id column. Avoids depending
        on the global build core; this is a focused delta-path unit. Fixtures go
        through the shared projected-chunk helper because the writer accepts
        only fully projected rows.
        """
        from tests._helpers.chunks import make_chunk, project_chunks

        conn = storage.open_db(str(self.shared_index))
        try:
            storage.init_schema(conn, embed_dim=_EMBED_DIM)
            for _repo, wsid, body, head in (
                (self.repo_a, self._WS_A, BODY_A, "Alpha A"),
                (self.repo_b, self._WS_B, BODY_B, "Beta B"),
            ):
                chunk = make_chunk(
                    f"## {head}\n\n{body}",
                    source="docs",
                    source_path="docs/notes.md",
                    section_path=head,
                    workspace_id=wsid,
                )
                project_chunks([chunk], source_name="docs")
                storage.insert_chunk(
                    conn, chunk=chunk, embedding=[0.0] * _EMBED_DIM,
                    now_epoch=int(time.time()),
                )
            conn.commit()
        finally:
            conn.close()
        self.assertEqual(_chunk_count(self.shared_index), 2)

    def _ws_rows(self, workspace_id: str) -> list[tuple[str, str]]:
        conn = storage.open_db(str(self.shared_index))
        try:
            return [
                (r["id"], r["content"])
                for r in conn.execute(
                    "SELECT id, content FROM chunks "
                    "WHERE source_path = ? AND workspace_id = ?",
                    ("docs/notes.md", workspace_id),
                ).fetchall()
            ]
        finally:
            conn.close()

    def test_modify_in_workspace_a_leaves_workspace_b_untouched(self) -> None:
        # Snapshot B's row before the delta on A.
        b_before = self._ws_rows(self._WS_B)
        self.assertEqual(len(b_before), 1)

        # Edit A's file: replace its single section so the delta both deletes the
        # old A chunk and inserts a new one. If the DELETE/SELECT were
        # workspace-blind, B's same-relative-path row would be collateral.
        self.file_a.write_text(f"## Alpha A2\n\n{BODY_C}\n")
        with _stub_embedder():
            r = indexer.delta_update_for_file(
                self._cfg_for(self.repo_a, self._WS_A), self.file_a,
            )

        self.assertEqual(r["action"], "modified")
        # A has exactly its one new chunk.
        a_rows = self._ws_rows(self._WS_A)
        self.assertEqual(len(a_rows), 1)
        self.assertIn("Alpha A2", a_rows[0][1])
        # B is byte-for-byte untouched.
        b_after = self._ws_rows(self._WS_B)
        self.assertEqual(b_after, b_before)
        # And the inserted chunk carries A's workspace id (so recall scopes it).
        self.assertEqual(_chunk_count(self.shared_index), 2)

    def test_delete_in_workspace_a_leaves_workspace_b_untouched(self) -> None:
        b_before = self._ws_rows(self._WS_B)
        self.assertEqual(len(b_before), 1)

        # Remove A's file -> delete A's chunk only.
        self.file_a.unlink()
        with _stub_embedder():
            r = indexer.delta_update_for_file(
                self._cfg_for(self.repo_a, self._WS_A), self.file_a,
            )

        self.assertEqual(r["action"], "deleted")
        self.assertEqual(self._ws_rows(self._WS_A), [])
        # B's same-relative-path chunk survives.
        self.assertEqual(self._ws_rows(self._WS_B), b_before)
        self.assertEqual(_chunk_count(self.shared_index), 1)


if __name__ == "__main__":
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation."""
    yield
