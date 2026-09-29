"""The facets stage seal must refuse while any corpus row is unprocessed.

Without this guard a work-set bug (rows the sweep iterator never yielded)
would seal anyway, pass candidate assessment, and then fail
`finalize_build_state` on every subsequent refresh — an adopted candidate
with no self-repair path. Refusing at the seal keeps the fault at its cause
and the candidate resumable.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore import storage
from daecore.retrieval.build import facets
from daecore.retrieval.build.contract import SourceRevision
from daecore.retrieval.build.rows import begin_row_staging, stage_chunk_batch
from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    initialize_build_state,
    read_stage,
)
from tests._helpers.build_contract import make_build_semantic_contract
from tests._helpers.chunks import make_chunk, project_chunks


def test_classify_sweep_refuses_to_seal_with_unprocessed_rows(
    tmp_path: Path, monkeypatch,
) -> None:
    conn = storage.open_db(tmp_path / "candidate.db")
    try:
        storage.init_schema(conn, embed_dim=3)
        initialize_build_state(
            conn,
            contract=make_build_semantic_contract(),
            source_revision=SourceRevision.from_items([]),
            build_id="build-1",
            started_at="2026-08-07T12:00:00Z",
        )
        chunk = make_chunk(
            "unprocessed body",
            source="docs",
            source_path="doc.md",
            section_path=None,
            workspace_id="ws",
        )
        project_chunks([chunk], source_name="docs")
        chunk.pop("content_type", None)
        chunk.pop("content_types", None)
        begin_row_staging(conn)
        stage_chunk_batch(conn, [chunk], now_epoch=1)

        # Simulate a work-set bug: the sweep iterator yields nothing while a
        # NULL row exists.
        monkeypatch.setattr(
            facets, "_iter_unprocessed_batches", lambda _conn: (row for row in ()),
        )

        with pytest.raises(BuildStateIntegrityError, match="refusing to seal"):
            facets.classify_missing_facets(
                conn,
                root_config=None,
                workspaces=(),
                contract=make_build_semantic_contract(),
                classifier=None,
                checkpoint_cadence=None,
                run_classify=None,
            )
        assert read_stage(conn, "facets") is None
    finally:
        conn.close()
