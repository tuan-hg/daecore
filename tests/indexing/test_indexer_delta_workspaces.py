"""Workspace isolation for deltas against a shared global index."""
from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path

import pytest

from daecore.config import Config
from daecore.retrieval import delta
from daecore.retrieval.build import ingestion_report as build_report
from daecore.retrieval.build import source as build_source
from daecore.storage.index import chunk_projection, connections, ingestion_reports
from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
from tests._helpers.execution_profile import stamp_embedding_execution
from tests._helpers.model_stubs import model_free_release_stack as _stub_embedder
from tests.indexing.test_indexer_delta import (
    _EMBED_DIM,
    BODY_A,
    BODY_B,
    BODY_C,
    _chunk_count,
    _make_config,
)


class WorkspaceAwareDeltaTests:
    """A per-file delta may affect only the owning workspace's rows."""

    _WS_A = "ws-alpha"
    _WS_B = "ws-beta"

    def setup_method(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.shared_index = self.root / "shared.db"
        self.repo_a = self.root / "alpha"
        self.repo_b = self.root / "beta"
        (self.repo_a / "docs").mkdir(parents=True)
        (self.repo_b / "docs").mkdir(parents=True)
        self.file_a = self.repo_a / "docs" / "notes.md"
        self.file_b = self.repo_b / "docs" / "notes.md"
        self.file_a.write_text(f"## Alpha A\n\n{BODY_A}\n")
        self.file_b.write_text(f"## Beta B\n\n{BODY_B}\n")
        self._seed_shared_index()
    def teardown_method(self) -> None:
        self._tmp.cleanup()

    def _cfg_for(self, repo: Path, workspace_id: str) -> Config:
        return replace(
            _make_config(repo),
            index_path=self.shared_index,
            workspace_id=workspace_id,
            is_global=True,
        )

    def _seed_shared_index(self) -> None:
        from tests._helpers.chunks import make_chunk, project_chunks

        conn = connections.open_db(str(self.shared_index))
        try:
            chunk_projection.init_schema(conn, embed_dim=_EMBED_DIM)
            stamp_build_contract_meta(conn, character_geometry())
            stamp_embedding_execution(conn)
            for repo, workspace_id, body, heading in (
                (self.repo_a, self._WS_A, BODY_A, "Alpha A"),
                (self.repo_b, self._WS_B, BODY_B, "Beta B"),
            ):
                config = self._cfg_for(repo, workspace_id)
                source = config.sources[0]
                source_file = repo / "docs" / "notes.md"
                parsed, outcome = build_source.parse_source_path(
                    source,
                    source_file,
                    repo,
                )
                ingestion_reports.begin_ingestion_report(
                    conn,
                    **build_report.ingestion_report_header(config),
                )
                ingestion_reports.upsert_ingestion_entries(
                    conn,
                    build_report.ingestion_entries_for_parse(
                        config,
                        source,
                        source_file,
                        outcome,
                        parsed,
                    ),
                )
                chunk = make_chunk(
                    f"## {heading}\n\n{body}",
                    source="docs",
                    source_path="docs/notes.md",
                    section_path=heading,
                    workspace_id=workspace_id,
                )
                project_chunks([chunk], source_name="docs")
                chunk_projection.insert_chunk(
                    conn,
                    chunk=chunk,
                    embedding=[0.0] * _EMBED_DIM,
                    now_epoch=int(time.time()),
                )
                ingestion_reports.finalize_ingestion_report(conn, workspace_id)
            conn.commit()
        finally:
            conn.close()
        assert _chunk_count(self.shared_index) == 2

    def _ws_rows(self, workspace_id: str) -> list[tuple[str, str]]:
        conn = connections.open_db(str(self.shared_index))
        try:
            from daecore.storage.index.payloads import hydrate_text_rows

            rows = hydrate_text_rows(conn, conn.execute(
                    "SELECT id, content_ref FROM chunks "
                    "WHERE source_path = ? AND workspace_id = ?",
                    ("docs/notes.md", workspace_id),
                ).fetchall())
            return [(row['id'], row['content']) for row in rows]
        finally:
            conn.close()
    def test_a_deletion_without_a_workspace_refuses_and_keeps_every_row(self, monkeypatch) -> None:
        # Unscoped, the path lookup would match both workspaces' rows, so the
        # update refuses before reading any of them.
        before = {ws: self._ws_rows(ws) for ws in (self._WS_A, self._WS_B)}
        self.file_a.unlink()
        unscoped = replace(self._cfg_for(self.repo_a, self._WS_A), workspace_id=None)
        with monkeypatch.context() as patched:
            patched.setattr(
                connections, "open_db",
                lambda *_args, **_kwargs: pytest.fail("the refusal must precede any index read"),
            )
            with _stub_embedder(), pytest.raises(ValueError, match="require a workspace id"):
                delta.delta_update_for_file(unscoped, self.file_a)

        assert {ws: self._ws_rows(ws) for ws in (self._WS_A, self._WS_B)} == before

    def test_modify_in_workspace_a_leaves_workspace_b_untouched(self) -> None:
        b_before = self._ws_rows(self._WS_B)
        assert len(b_before) == 1
        self.file_a.write_text(f"## Alpha A2\n\n{BODY_C}\n")

        with _stub_embedder():
            result = delta.delta_update_for_file(
                self._cfg_for(self.repo_a, self._WS_A),
                self.file_a,
            )

        assert result["action"] == "modified"
        a_rows = self._ws_rows(self._WS_A)
        assert len(a_rows) == 1
        assert "Alpha A2" in a_rows[0][1]
        assert self._ws_rows(self._WS_B) == b_before
        assert _chunk_count(self.shared_index) == 2

    def test_delete_in_workspace_a_leaves_workspace_b_untouched(self) -> None:
        b_before = self._ws_rows(self._WS_B)
        assert len(b_before) == 1
        self.file_a.unlink()

        with _stub_embedder():
            result = delta.delta_update_for_file(
                self._cfg_for(self.repo_a, self._WS_A),
                self.file_a,
            )

        assert result["action"] == "deleted"
        assert self._ws_rows(self._WS_A) == []
        assert self._ws_rows(self._WS_B) == b_before
        assert _chunk_count(self.shared_index) == 1


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation. Autouse, so it is
    active before each class's setup_method seeds its index."""
    yield
