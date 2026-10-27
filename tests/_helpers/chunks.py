"""Fully projected corpus-chunk fixtures for the current writer contract.

The chunk writer accepts only fully projected rows, so every corpus fixture
must run through the same ``CorpusProjector`` stamping the indexer uses.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

# Independent physical fixture for tests that deliberately omit other tables.
# Healthy integration fixtures should use chunk_projection.init_schema instead.
VECTOR_REFERENCE_DDL = (
    'CREATE TABLE IF NOT EXISTS vec_chunks ('
    'rowid INTEGER PRIMARY KEY, embedding_ref BLOB NOT NULL '
    "CHECK(typeof(embedding_ref)='blob' AND length(embedding_ref)=32))"
)


def make_chunk(content: str = "fixture content", **overrides: Any) -> dict[str, Any]:
    """One raw pre-projection chunk dict with sane workspace defaults."""

    base: dict[str, Any] = {
        "source": "lessons",
        "source_path": "docs/agents/logs/lessons.md",
        "section_path": "## A Section",
        "content": content,
        "date": None,
        "type": "TRAP",
        "title": None,
        "workspace_id": "ws-test",
    }
    base.update(overrides)
    return base


def project_chunks(
    chunks: list[dict[str, Any]],
    *,
    source_name: str = "lessons",
    source_path: str = "docs",
) -> list[dict[str, Any]]:
    """Stamp the full projection identity the way the indexer does."""

    from daecore.classifier_inputs import input_digest, section_input
    from daecore.config import SourceConfig
    from daecore.retrieval.build.source import group_logical_sections
    from daecore.retrieval.projection import CorpusProjector
    from daecore.storage.index.schema import PROJECTION_VERSION

    for group in group_logical_sections(chunks):
        digest = input_digest(section_input(group))
        for chunk in group:
            chunk["classifier_input_digest"] = digest

    stamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    CorpusProjector(
        projection_version=PROJECTION_VERSION,
        updated_at=stamp,
    ).project_source(chunks, SourceConfig(name=source_name, path=source_path))
    return chunks


def projected_chunk(content: str = "fixture content", **overrides: Any) -> dict[str, Any]:
    """One chunk already carrying the complete projection identity."""

    return project_chunks([make_chunk(content, **overrides)])[0]


def write_source_document(conn, *, workspace_id: str, source_path: str, text: str,
                          corpus_state: str = "live") -> None:
    """Record the document a real build writes beside a source's passages."""

    import hashlib

    from daecore.documents.outline import outline_document
    from daecore.storage.index import document_writers

    document_writers.write_document(conn, document_writers.IndexedDocument(
        workspace_id=workspace_id,
        source_path=source_path,
        corpus_state=corpus_state,
        input_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        outline=outline_document(text, markdown=source_path.endswith(".md")),
    ))


__all__ = ["make_chunk", "project_chunks", "projected_chunk", "write_source_document"]
