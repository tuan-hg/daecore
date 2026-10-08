"""delta.delta_update_for_file — stub-embedder unit tests.

Complements `tests/test_delta_update.py` (real embedder, slow ~10 s) by
exercising the same action paths with a patched embedder so the suite runs
without an ONNX runtime or network download.  vector storage is used as-is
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
import re
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from daecore.config import Config, LiveReindexConfig, SourceConfig
from daecore.retrieval import delta, workspace_resolution
from daecore.retrieval.build import global_build
from daecore.storage.index import chunk_projection, connections, metadata, model_policy
from daecore.storage.index import ingestion_reports as _ingestion_reports
from tests._helpers.model_stubs import model_free_release_stack as _stub_embedder

_EMBED_DIM = 768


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
# before its exists-gate. Under the generational layout the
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
        embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        reranker_model=model_policy.DEFAULT_RERANKER_MODEL,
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
    conn = connections.open_db(str(db_path))
    try:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def _source_path_count(db_path: Path, source_path: str) -> int:
    conn = connections.open_db(str(db_path))
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE source_path = ?",
            (source_path,),
        ).fetchone()[0]
    finally:
        conn.close()


def _meta(db_path: Path, key: str) -> str | None:
    conn = connections.open_db(str(db_path))
    try:
        return metadata.get_meta(conn, key)
    finally:
        conn.close()


def _set_watermark(db_path: Path, epoch: float) -> None:
    """Force the index freshness watermark to a fixed value.

    The freshness watermark (`indexed_at_threshold`) is `indexed_at_micro`
    first, then `indexed_at`. Both are set so
    a test can place the watermark decades in the past, well below file
    mtimes it also fixes — making mid-batch-failure re-discovery
    deterministic regardless of the real wall clock.
    """
    conn = connections.open_db(str(db_path))
    try:
        metadata.set_meta(conn, "indexed_at", str(int(epoch)))
        metadata.set_meta(conn, "indexed_at_micro", repr(float(epoch)))
        conn.commit()
    finally:
        conn.close()


def _facet_snapshot(db_path: Path) -> dict[str, tuple]:
    """{chunk_id: (content, deterministic facet/coordinate columns)} for
    delta-vs-full parity.

    Compares the full chunk identity AND every deterministic facet/coordinate
    column the searcher consults — not just chunk counts — so a delta that
    lands the right rows with the wrong stamps still fails the parity
    assertion. Occurrence identities and build-clock stamps (updated_at,
    revision_occurrence_id, ...) legitimately differ between a delta-updated
    index and a fresh full build, so they stay out of the snapshot.
    """
    conn = connections.open_db(str(db_path))
    try:
        rows = conn.execute(
            "SELECT id, content_ref, content_type, origin, origin_subtype, "
            "corpus_state, facet_confidence, corpus_date FROM chunks"
        ).fetchall()
        from daecore.storage.index.payloads import hydrate_text_rows

        rows = hydrate_text_rows(conn, rows)
    finally:
        conn.close()
    return {
        r["id"]: (
            r["content"], r["content_type"], r["origin"],
            r["origin_subtype"], r["corpus_state"], r["facet_confidence"],
            r["corpus_date"],
        )
        for r in rows
    }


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
                added_at="2026-06-20T00:00:00Z",
            )
        )
        # A registered workspace makes the home "established": the authority
        # file must exist with the matching stanza (the resolver is patched
        # here, so an empty stanza carries the contract).
        from tests._authority_fixtures import sync_authority_with_registry
        sync_authority_with_registry()
    with patch.object(workspace_resolution, "resolve_workspace_config", return_value=cfg):
        return global_build.build_global_index(cfg, load_registry())


def _seeded_index(cfg: Config, f: Path, content: str) -> None:
    """Write `content` to `f` and build the index via the stub embedder."""
    f.write_text(content)
    with _stub_embedder():
        _seed_via_global_core(cfg)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class DeltaUpdateTests:
    """Stub-embedder tests for `delta_update_for_file`.

    Note: `tests/test_delta_update.py` covers the same action paths with a
    real embedder.  This suite's value-add is speed — no ONNX/fastembed load.
    """

    def setup_method(self) -> None:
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
        assert _chunk_count(self.cfg.index_path) == 2

    def teardown_method(self) -> None:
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
            r = delta.delta_update_for_file(self.cfg, new_file)

        assert r["action"] == "created"
        assert r["inserted"] == 1
        assert r["deleted"] == 0
        assert r["unchanged"] == 0
        # inserted_ids must be a list of strings with the right length.
        assert isinstance(r["inserted_ids"], list)
        assert len(r["inserted_ids"]) == 1
        assert all(isinstance(x, str) for x in r["inserted_ids"])
        # deleted_ids must be an empty list for a pure create.
        assert isinstance(r["deleted_ids"], list)
        assert len(r["deleted_ids"]) == 0
        # DB grew by one chunk.
        assert _chunk_count(self.cfg.index_path) == 3
        assert r["chunk_count"] == 3

    # ------------------------------------------------------------------
    # 2. modified
    # ------------------------------------------------------------------

    def test_modified_replaces_chunks(self) -> None:
        """Editing a file replaces diverged chunks; shared chunks unchanged."""
        conn = connections.open_db(str(self.cfg.index_path))
        try:
            report_before = _ingestion_reports.verify_ingestion_report(
                conn, _WSID
            ).report_sha256
        finally:
            conn.close()
        self.f.write_text(
            f"## Section A\n\n{BODY_A}\n\n"
            f"## Section B\n\n{BODY_B}\n\n"
            f"## Section C\n\n{BODY_C}\n"
        )
        with _stub_embedder():
            r = delta.delta_update_for_file(self.cfg, self.f)

        assert r["action"] == "modified"
        assert r["inserted"] == 1
        assert r["deleted"] == 0
        assert r["unchanged"] == 2
        assert len(r["inserted_ids"]) == 1
        assert len(r["deleted_ids"]) == 0
        assert _chunk_count(self.cfg.index_path) == 3
        conn = connections.open_db(str(self.cfg.index_path))
        try:
            report_after = _ingestion_reports.verify_ingestion_report(conn, _WSID)
            parser_rows = _ingestion_reports.read_ingestion_report_entries(
                conn,
                workspace_id=_WSID,
                entry_kind="parser",
                source_path="docs/notes.md",
            )
        finally:
            conn.close()
        assert report_after.report_sha256 != report_before
        assert len(parser_rows) == 1
        assert parser_rows[0].chunk_count == 3

    def test_delta_report_update_does_not_scan_unrelated_evidence(self) -> None:
        """One changed path must not trigger full report-row recomputation."""
        self.f.write_text(
            f"## Section A\n\n{BODY_A}\n\n"
            f"## Section B\n\n{BODY_B}\n\n"
            f"## Section C\n\n{BODY_C}\n",
            encoding="utf-8",
        )
        statements = []
        open_db = connections.open_db

        def traced_open(*args, **kwargs):
            conn = open_db(*args, **kwargs)
            conn.set_trace_callback(statements.append)
            return conn

        with _stub_embedder(), patch.object(connections, 'open_db', traced_open):
            result = delta.delta_update_for_file(self.cfg, self.f)

        reads = [
            ' '.join(sql.lower().split()) for sql in statements
            if sql.lstrip().lower().startswith('select') and 'ingestion_report_entries' in sql
        ]
        assert reads, 'the changed path must still be checked'
        for sql in reads:
            where = sql.partition('where')[2]
            where = re.split(r'\b(?:order\s+by|group\s+by|limit)\b', where)[0]
            assert re.search(r'\bsource_path\s*(?:=|in\b)', where), sql
        assert result["action"] == "modified"
        conn = connections.open_db(str(self.cfg.index_path))
        try:
            assert _ingestion_reports.verify_ingestion_report(conn, _WSID).complete
        finally:
            conn.close()

    def test_discovered_edit_requires_readmission_before_delta(self) -> None:
        """A watcher cannot apply bytes that the stored admission never approved."""

        discovered_source = replace(
            self.cfg.sources[0],
            origin="discovered",
            origin_subtype="convention",
        )
        discovered_cfg = replace(
            self.cfg,
            sources=(discovered_source,),
            admission_report=None,
        )
        before = _facet_snapshot(self.cfg.index_path)
        self.f.write_text(f"## Changed\n\n{BODY_C}\n", encoding="utf-8")

        with _stub_embedder(), pytest.raises(_ingestion_reports.IngestionReportIntegrityError):
            delta.delta_update_for_file(discovered_cfg, self.f)

        assert _facet_snapshot(self.cfg.index_path) == before
        conn = connections.open_db(str(self.cfg.index_path))
        try:
            assert _ingestion_reports.verify_ingestion_report(conn, _WSID).complete
        finally:
            conn.close()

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
        conn = connections.open_db(str(cfg.index_path))
        try:
            target_ids = [
                str(row['id'])
                for row in conn.execute(
                    "SELECT id FROM chunks WHERE source_path = ? ORDER BY id",
                    (target_path,),
                ).fetchall()
            ]
            surviving_id = str(conn.execute(
                "SELECT id FROM chunks WHERE source_path = ? ORDER BY id LIMIT 1",
                ("docs/referrer.md",),
            ).fetchone()['id'])
        finally:
            conn.close()
        assert target_ids

        from datetime import UTC, datetime

        from daecore.memory.store import MemoryStore
        from daecore.time_utils import format_time

        at = datetime.now(UTC)
        history = MemoryStore(cfg)
        try:
            history.record_return(
                response_id='receipt-delta-corpus-only',
                occurrence={
                    'schema_version': 1,
                    'occurrence_id': 'occ-delta-corpus-only',
                    'created_at': format_time(at),
                    'query': 'deleted source only',
                },
                links=[{
                    'memory_id': target_ids[0],
                    'revision_identity': None,
                    'kind': 'source_projection',
                    'final_rank': 1,
                    'score_kind': 'hybrid_fused',
                }],
                now=at,
            )
            history.record_return(
                response_id='receipt-delta-corpus-shared',
                occurrence={
                    'schema_version': 1,
                    'occurrence_id': 'occ-delta-corpus-shared',
                    'created_at': format_time(at),
                    'query': 'deleted and surviving sources',
                },
                links=[
                    {
                        'memory_id': target_ids[0],
                        'revision_identity': None,
                        'kind': 'source_projection',
                        'final_rank': 1,
                        'score_kind': 'hybrid_fused',
                    },
                    {
                        'memory_id': surviving_id,
                        'revision_identity': None,
                        'kind': 'source_projection',
                        'final_rank': 2,
                        'score_kind': 'hybrid_fused',
                    },
                ],
                now=at,
            )
        finally:
            history.close()

        target.unlink()
        with _stub_embedder():
            r = delta.delta_update_for_file(cfg, target)

        assert r["action"] == "deleted"
        assert r["inserted"] == 0
        assert r["deleted"] > 0

        # No chunks remain for the deleted path.
        conn = connections.open_db(str(cfg.index_path))
        try:
            remaining = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE source_path = ?",
                (target_path,),
            ).fetchone()[0]
            report = _ingestion_reports.verify_ingestion_report(conn, _WSID)
            deleted_evidence = _ingestion_reports.read_ingestion_report_entries(
                conn,
                workspace_id=_WSID,
                source_path=target_path,
            )
        finally:
            conn.close()
        assert remaining == 0
        assert report.complete
        assert deleted_evidence == []

        # inserted_ids empty; deleted_ids populated.
        assert len(r["inserted_ids"]) == 0
        assert isinstance(r["deleted_ids"], list)

        # The index commit journals exact withdrawal work; it never reaches
        # across the authority boundary into the canonical store.
        history = MemoryStore(cfg, create=False)
        try:
            assert history.delivered_query('occ-delta-corpus-only') is not None
        finally:
            history.close()
        from tests._helpers.query_withdrawal import (
            drain_query_withdrawals,
            pending_query_withdrawal_ids,
        )

        assert set(r['deleted_ids']) <= pending_query_withdrawal_ids(cfg)
        assert drain_query_withdrawals(cfg) == 1

        history = MemoryStore(cfg, create=False)
        try:
            assert history.delivered_query('occ-delta-corpus-only') is None
            shared = history.delivered_query('occ-delta-corpus-shared')
            assert shared is not None
            assert ([link['memory_id'] for link in shared['links']]) == [surviving_id]
        finally:
            history.close()

    # ------------------------------------------------------------------
    # 4. no_match
    # ------------------------------------------------------------------

    def test_no_match_action(self) -> None:
        """File outside all source globs → `no_match`; DB untouched."""
        outside = self.repo / "elsewhere.md"
        outside.write_text(f"## Off\n\n{BODY_A}\n")
        # no_match fires before any DB or embedder access.
        r = delta.delta_update_for_file(self.cfg, outside)

        assert r["action"] == "no_match"
        assert r["inserted"] == 0
        assert r["deleted"] == 0
        assert r["unchanged"] == 0
        assert r["chunk_count"] == 0
        assert _chunk_count(self.cfg.index_path) == 2

    # ------------------------------------------------------------------
    # 5. no_chunks
    # ------------------------------------------------------------------

    def test_no_chunks_action(self) -> None:
        """File present, content unchanged → `no_chunks` action; DB untouched.

        Production note: `delta_update_for_file` sets `no_chunks` when
        `file_exists=True` AND there is nothing to insert or delete AND
        the file already had chunks in the DB (existing_id_set is non-empty).
        An empty file that never produced chunks takes the `created` branch
        (existing_id_set is empty).  This test pins the
        unchanged-content sub-case.
        """
        with _stub_embedder():
            r = delta.delta_update_for_file(self.cfg, self.f)

        assert r["action"] == "no_chunks"
        assert r["inserted"] == 0
        assert r["deleted"] == 0
        assert r["unchanged"] == 2
        assert len(r["inserted_ids"]) == 0
        assert len(r["deleted_ids"]) == 0
        assert _chunk_count(self.cfg.index_path) == 2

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
            result = delta.delta_update_for_file(csv_cfg, malformed)

        assert result["action"] == "created"
        assert result["inserted"] == 0
        assert result["parse_outcome"]["disposition"] == "malformed"
        assert result["parse_outcome"]["reason"] == "csv_malformed"
        assert result["parse_outcome"]["input_content_hash"] == hashlib.sha256(malformed.read_bytes()).hexdigest()

    # ------------------------------------------------------------------
    # 6. rollback
    # ------------------------------------------------------------------

    def test_rollback_on_exception_leaves_db_unchanged(self) -> None:
        """Exception inside the BEGIN block triggers rollback; DB stays intact.

        `metadata.set_meta` runs in `delta_update_for_file` after all DELETE/INSERT
        operations but before `conn.commit()`.  Raising there exercises its
        `except: conn.rollback()` branch.  The chunk count must
        be identical to the pre-call value.
        """
        call_count = [0]
        original_set_meta = metadata.set_meta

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

        with patch.object(metadata, 'set_meta', side_effect=_raising_set_meta):
            with _stub_embedder():
                with pytest.raises(RuntimeError):
                    delta.delta_update_for_file(self.cfg, self.f)

        after = _chunk_count(self.cfg.index_path)
        assert after == before, f"rollback failed: chunk count changed from {before} to {after}"


class DeltaDurabilityTests:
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

    def setup_method(self) -> None:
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
        assert _chunk_count(self.cfg.index_path) == 2

    def teardown_method(self) -> None:
        # See DeltaUpdateTests.teardown_method: drop the build's collectable store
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
            if leftover.is_dir():
                import shutil

                shutil.rmtree(leftover)
            else:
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
            delta.delta_update_for_file(self.cfg, self.a)
        after_nonce = _meta(self.cfg.index_path, "rebuild_nonce")
        assert before_nonce != after_nonce, "single-file delta must bump the freshness watermark (rebuild_nonce)"

    def test_bump_index_watermark_advances_meta_under_generational_layout(self) -> None:
        """`_bump_index_watermark` (the batched-refresh finalizer, distinct from
        the per-file bump above) must resolve the pointer before its exists-gate.
        A generational build retires the bare index.db, so a raw
        `Path(config.index_path).exists()` gate is False and the freshness meta
        (indexed_at / rebuild_nonce) silently never advances after a batched
        incremental refresh — staleness detection and nonce-keyed cache
        invalidation then read forever-stale meta.
        """
        assert not Path(self.cfg.index_path).exists(), "precondition: the generational build leaves no bare index.db"
        before = _meta(self.cfg.index_path, "rebuild_nonce")
        delta._bump_index_watermark(self.cfg)
        after = _meta(self.cfg.index_path, "rebuild_nonce")
        assert before != after, "_bump_index_watermark must advance the watermark on the resolved index"

    # ------------------------------------------------------------------
    # FIX 2 — repeated atoms must retain the same occurrence identity as a full build
    # ------------------------------------------------------------------

    def test_repeated_atoms_match_full_build_occurrence_identity(self) -> None:
        """Byte-identical sibling sections remain distinct on both build paths."""
        dup_body = "Duplicate section body long enough to clear the chunking gate here."
        # Control: the parser's legacy content key still collides here. The
        # production projection must distinguish the two section occurrences.
        from daecore.parsers import get as get_parser
        self.a.write_text(f"## Dup\n\n{dup_body}\n\n## Dup\n\n{dup_body}\n")
        parsed = list(get_parser("auto")(self.a, "docs", {}, self.repo))
        ids = [
            chunk_projection.chunk_id(c["content"], c.get("source_path", ""), c.get("section_path"))
            for c in parsed
        ]
        assert len(set(ids)) < len(ids), "test corpus must produce a duplicate chunk_id for this to be meaningful"

        with _stub_embedder():
            r = delta.delta_update_for_file(self.cfg, self.a)
        # Atom ordinals distinguish both siblings before vector/FTS insertion.
        assert r["action"] == "modified"
        assert _source_path_count(self.cfg.index_path, "docs/a.md") == 2

        delta_snap = _facet_snapshot(self.cfg.index_path)
        full_snap = self._full_build_snapshot()
        assert delta_snap == full_snap, "delta and full builds must assign the same identities to repeated atoms"


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation. Autouse, so it is
    active before each class's setup_method seeds its index."""
    yield
