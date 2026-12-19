"""Fully projected corpus-chunk fixtures for the current writer contract.

The chunk writer accepts only fully projected rows, so every corpus fixture is
stamped with the identities a build gives a stored passage, by the same recipes.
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
    """Stamp the full projection identity the way a build does.

    Each chunk takes its place among its file's chunks in the order given, in section instance 0 unless it names
    another. A file's document is its chunks' text joined, which names its revision as a build names it by the
    document's text, so the passages of one section instance share the digest of their text joined, the section's
    text in that document, unless a chunk names its own.
    """

    from daecore.chunk_identity import passage_content_hash, section_passage_target, sha256_text
    from daecore.classifier.inputs import input_digest
    from daecore.config import SourceConfig
    from daecore.storage.index.schema import corpus_revision_identity, stable_atom_identity

    source = SourceConfig(name=source_name, path=source_path)
    stamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    files: dict[tuple, list[dict[str, Any]]] = {}
    for chunk in chunks:
        files.setdefault((chunk.get("workspace_id"), chunk.get("source_path")), []).append(chunk)
    sections: dict[tuple, list[dict[str, Any]]] = {}
    for (workspace_id, path), members in files.items():
        revision = corpus_revision_identity(
            workspace_id=workspace_id, source_path=str(path),
            normalized_source_content="\n\n".join(str(chunk["content"]) for chunk in members),
            occurrence_boundary=stamp,
        )
        ordinals: dict[str, int] = {}
        for position, chunk in enumerate(members):
            chunk.setdefault("position", position)
            chunk.setdefault("section_occurrence", 0)
            section = chunk.get("section_path")
            ordinal = ordinals.get(section or "", 0)
            ordinals[section or ""] = ordinal + 1
            chunk.update(
                qrel_target_id=section_passage_target(
                    workspace_id=str(workspace_id), source_path=str(path),
                    section_path=tuple(section.split(" > ")) if section else (),
                    section_occurrence=chunk["section_occurrence"], text_sha256=sha256_text(chunk["content"]),
                ),
                source_uid=revision.source_uid,
                revision_occurrence_id=revision.revision_occurrence_id,
                content_revision_id=revision.content_revision_id,
                content_blob_id=revision.content_blob_id,
                atom_identity=stable_atom_identity(revision.source_uid, section, ordinal),
                passage_content_hash=passage_content_hash(chunk["content"]),
                origin=source.origin,
                origin_subtype=source.origin_subtype,
                source="discovered" if source.origin == "discovered" else source.name,
                corpus_state="live",
                correction_revision_identity=None,
                updated_at=stamp,
            )
            sections.setdefault((workspace_id, path, section, chunk["section_occurrence"]), []).append(chunk)
    for group in sections.values():
        ordered = sorted(group, key=lambda chunk: chunk["position"])
        digest = input_digest("\n\n".join(dict.fromkeys(str(chunk["content"]) for chunk in ordered)))
        for chunk in group:
            # A test that names a digest, such as a malformed one the writer must refuse, keeps it.
            chunk.setdefault("classifier_input_digest", digest)
    return chunks


def projected_chunk(content: str = "fixture content", **overrides: Any) -> dict[str, Any]:
    """One chunk already carrying the complete projection identity."""

    return project_chunks([make_chunk(content, **overrides)])[0]


def source_map(text: str, words: str, *, at: int = 0) -> list[list[int]] | None:
    """The source map a build stores for a passage whose own words, from character ``at`` of its content, are
    ``words``: one run placing them where they occur in ``text``; None unless they occur there exactly once."""
    start = text.find(words)
    if not words or start < 0 or text.find(words, start + 1) >= 0:
        return None
    return [[at, at + len(words), start, start + len(words)]]


def write_records_document(conn, *, workspace_id: str, source_path: str, records=('{"id": 1}',)) -> None:
    """Record a data file such as JSON, which is stored as records and keeps no text to quote."""

    import hashlib

    from daecore.storage.index.document_writers import IndexedDocument, write_document

    write_document(conn, IndexedDocument(
        workspace_id=workspace_id, source_path=source_path, corpus_state="live",
        input_sha256=hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest(),
        outline=None, record_units=tuple(records),
    ))


def write_source_document(conn, *, workspace_id: str, source_path: str, text: str) -> None:
    """Record the document a real build writes beside a source's passages.

    Each of the file's stored passages that has no source map yet gets the one a build would store for it, where
    its own words occur once in the document's text.
    """

    import hashlib
    import json

    from daecore.documents.outline import outline_document
    from daecore.storage.index import document_writers
    from daecore.storage.index.payloads import hydrate_text_rows

    outline = outline_document(text, markdown=source_path.endswith(".md"))
    document_writers.write_document(conn, document_writers.IndexedDocument(
        workspace_id=workspace_id,
        source_path=source_path,
        corpus_state="live",
        input_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        outline=outline,
    ))
    passages = hydrate_text_rows(conn, conn.execute(
        "SELECT id, content_ref, header_length FROM chunks WHERE workspace_id IS ? AND source_path = ? "
        "AND memory_id IS NULL AND source_map IS NULL", (workspace_id, source_path),
    ).fetchall())
    for passage in passages:
        runs = source_map(outline.text, passage["content"][passage["header_length"]:], at=passage["header_length"])
        if runs is not None:
            conn.execute("UPDATE chunks SET source_map = ? WHERE id = ?", (json.dumps(runs), passage["id"]))


__all__ = ["make_chunk", "project_chunks", "projected_chunk", "source_map", "write_source_document"]
