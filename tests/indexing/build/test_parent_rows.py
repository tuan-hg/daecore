from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from daecore import storage
from daecore.chunking import HybridChunkGeometry
from daecore.retrieval.build import source as build_source
from daecore.retrieval.build.candidate import CandidateCompatibility, assess_candidate
from daecore.retrieval.build.contract import SourceRevision
from daecore.retrieval.build.rows import (
    begin_row_staging,
    finalize_row_staging,
    stage_chunk_batch,
)
from daecore.retrieval.build.state import initialize_build_state, read_stage
from tests._helpers.build_contract import make_build_semantic_contract
from tests._helpers.chunks import make_chunk, project_chunks


@dataclass(frozen=True)
class _CharacterCounter:
    identity: str = "character-counter-v1"

    def count_total(self, text: str) -> int:
        return len(text)


def _candidate(path: Path):
    conn = storage.open_db(path)
    storage.init_schema(conn, embed_dim=3)
    initialize_build_state(
        conn,
        contract=make_build_semantic_contract(),
        source_revision=SourceRevision.from_items([]),
        build_id="build-1",
        started_at="2026-08-05T00:00:00Z",
    )
    return conn


def _project(content: str):
    canonical = project_chunks(
        [
            make_chunk(
                content,
                source="docs",
                source_path="guide.md",
                workspace_id="ws",
            )
        ],
        source_name="docs",
    )
    return HybridChunkGeometry(
        counter=_CharacterCounter(),
        max_total_tokens=8,
    ).project(canonical)


def test_row_stage_seals_and_reconciles_overflow_parents_with_passages(
    tmp_path: Path,
) -> None:
    """Leaving parents outside row membership would permit orphaned child rows."""

    path = tmp_path / "candidate.db"
    conn = _candidate(path)
    try:
        overflow = _project("abcdefghijk")
        begin_row_staging(conn)
        stage_chunk_batch(
            conn,
            overflow.passages,
            overflow_parents=overflow.overflow_parents,
            now_epoch=1,
        )
        finalize_row_staging(conn)

        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM chunk_parents").fetchone()[0] == 1
        assert read_stage(conn, "rows").item_count == 3
        assessment = assess_candidate(
            path,
            expected_contract=make_build_semantic_contract(),
            expected_source_revision=SourceRevision.from_items([]),
        )
        assert assessment.compatibility is CandidateCompatibility.EXACT

        conn.execute("DELETE FROM build_stages WHERE stage = 'rows'")
        conn.commit()
        fitting = _project("short")
        begin_row_staging(conn)
        stage_chunk_batch(
            conn,
            fitting.passages,
            overflow_parents=fitting.overflow_parents,
            now_epoch=2,
        )
        finalize_row_staging(conn)

        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM chunk_parents").fetchone()[0] == 0
        assert read_stage(conn, "rows").item_count == 1
    finally:
        conn.close()


def test_workspace_windows_apply_canonical_geometry_after_parser_evidence(
    monkeypatch,
    tmp_path: Path,
) -> None:
    source_file = tmp_path / "notes.txt"
    source_file.write_text("abcdefghijk", encoding="utf-8")
    source = SimpleNamespace(name="notes", parser="auto")
    config = SimpleNamespace(
        repo_root=tmp_path,
        sources=(source,),
        discovery_content_snapshot_store=None,
        workspace_id="ws-test",
    )
    parsed = []
    projected = []

    class _Projector:
        @staticmethod
        def project_source(chunks, _source):
            projected.extend(dict(chunk) for chunk in chunks)

    monkeypatch.setattr(build_source, "_planned_paths", lambda *_: (source_file,))
    monkeypatch.setattr(
        "daecore.retrieval.indexer._parse_source_path",
        lambda *_args: (
            [{"content": "abcdefghijk", "source_path": "notes.txt"}],
            SimpleNamespace(),
        ),
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer._scan_and_filter_auto_chunks",
        lambda chunks: chunks,
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer._enrich_chunks_after_parse",
        lambda _config, chunks, **_kwargs: chunks,
    )

    windows = list(
        build_source.iter_workspace_chunk_windows(
            config,
            include_auto=True,
            enrich=True,
            max_groups=10,
            projector=_Projector(),
            geometry=HybridChunkGeometry(
                counter=_CharacterCounter(),
                max_total_tokens=8,
            ),
            on_parsed=lambda _source, _path, _outcome, chunks: parsed.extend(
                dict(chunk) for chunk in chunks
            ),
        )
    )

    assert [chunk["content"] for chunk in parsed] == ["abcdefghijk"]
    assert [chunk["content"] for chunk in projected] == ["abcdefgh", "ijk"]
    assert [chunk["content"] for window in windows for chunk in window] == [
        "abcdefgh",
        "ijk",
    ]


def test_row_stage_retains_equal_overflow_atoms_at_distinct_positions(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidate.db"
    conn = _candidate(path)
    try:
        content = "same passage material " * 30
        canonical = project_chunks(
            [
                make_chunk(content, source="docs", source_path="events.md"),
                make_chunk(content, source="docs", source_path="events.md"),
            ],
            source_name="docs",
        )
        projection = HybridChunkGeometry(
            counter=_CharacterCounter(),
            max_total_tokens=100,
        ).project(canonical)

        begin_row_staging(conn)
        stage_chunk_batch(
            conn,
            projection.passages,
            overflow_parents=projection.overflow_parents,
            now_epoch=1,
        )

        assert conn.execute("SELECT COUNT(*) FROM chunk_parents").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == len(
            projection.passages
        )
    finally:
        conn.close()
