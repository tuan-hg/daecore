"""Current corpus-to-index projection semantics.

This module owns semantic row stamping. ``daecore.storage`` owns SQL shape and
sidecar writes; parsers own source text extraction. Keeping the boundary here
prevents full, scoped, and replay builds from inventing their own coordinate or
identity rules.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from daecore.chunk_identity import (
    passage_content_hash,
    stable_qrel_target_id,
)
from daecore.documents.identity import normalize_path
from daecore.storage.index.schema import (
    CorpusRevisionIdentity,
    corpus_revision_identity,
    normalized_source_projection,
    stable_atom_identity,
    stable_source_uid,
)


class CorpusProjectionError(ValueError):
    """Source rows cannot be projected without fabricating an identity."""


@dataclass(frozen=True)
class PreviousSourceRevision:
    source_uid: str
    content_revision_id: str
    revision_occurrence_id: str
    updated_at: str


def read_previous_source_revisions(conn, *, file: tuple[str, str] | None = None) -> dict[str, PreviousSourceRevision]:
    """Read one internally consistent current revision per logical source.

    The served generation may still be the installed previous layout, which
    names the same first-seen instant ``observed_at`` and keeps withdrawn
    revisions behind ``served_to``. Either layout carries an unchanged source's
    revision and first-seen time into the rebuild, so a schema change never
    reports the whole corpus as newly changed. ``file``, a workspace and a path,
    reads that one file's revisions by their key instead of the whole index.
    """

    # Inspect the readable columns, including generated identities. Rebuilds
    # preserve revision history independently of its physical storage layout.
    columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_xinfo(chunks)").fetchall()
    }
    identities = {"source_uid", "content_revision_id", "revision_occurrence_id", "memory_id"}
    if identities | {"updated_at", "written_at"} <= columns:
        first_seen, current = "updated_at", ""
    elif identities | {"observed_at", "served_to"} <= columns:
        first_seen, current = "observed_at", " AND served_to IS NULL"
    else:
        return {}
    revisions: dict[str, PreviousSourceRevision] = {}
    keyed = " AND workspace_id = ? AND source_path = ?" if file is not None else ""
    rows = conn.execute(
        "SELECT DISTINCT source_uid, content_revision_id, "
        f"revision_occurrence_id, {first_seen} "
        f"FROM chunks WHERE memory_id IS NULL{current}{keyed}",
        tuple(file or ()),
    ).fetchall()
    for row in rows:
        revision = PreviousSourceRevision(*(str(value) for value in row))
        prior = revisions.get(revision.source_uid)
        if prior is not None and prior != revision:
            raise CorpusProjectionError(
                f"source {revision.source_uid!r} has multiple served revisions"
            )
        revisions[revision.source_uid] = revision
    return revisions


class CorpusProjector:
    """Stamp complete parser outputs using one build-wide projection contract."""

    def __init__(
        self,
        *,
        updated_at: str,
        previous_revisions: dict[str, PreviousSourceRevision] | None = None,
    ) -> None:
        if not updated_at.strip():
            raise ValueError("the projection time must not be empty")
        self._updated_at = updated_at
        self._previous = dict(previous_revisions or {})

    def project_source(self, chunks: list[dict], source) -> list[dict]:
        """Stamp one complete source revision in parser emission order."""

        if not chunks:
            return chunks
        workspace_ids = {str(chunk.get("workspace_id") or "") for chunk in chunks}
        source_paths = {normalize_path(str(chunk.get("source_path") or "")) for chunk in chunks}
        source_names = {str(chunk.get("source") or "") for chunk in chunks}
        if len(workspace_ids) != 1 or "" in workspace_ids:
            raise CorpusProjectionError("one source projection requires one workspace id")
        if len(source_paths) != 1 or "" in source_paths:
            raise CorpusProjectionError("one source projection requires one source path")
        if source_names != {str(source.name)}:
            raise CorpusProjectionError("parser source identity does not match its config")

        workspace_id = next(iter(workspace_ids))
        source_path = next(iter(source_paths))
        source_uid = stable_source_uid(workspace_id, source_path)
        normalized = normalized_source_projection(chunks)
        tentative = corpus_revision_identity(
            workspace_id=workspace_id,
            source_path=source_path,
            normalized_source_content=normalized,
            occurrence_boundary=self._updated_at,
        )
        previous = self._previous.get(source_uid)
        # One verdict drives revision identity AND its first-seen time: they
        # must never disagree, or an unchanged source gets restamped (or a
        # changed one keeps a stale time).
        unchanged_revision = (
            previous is not None
            and previous.content_revision_id == tentative.content_revision_id
        )
        revision = (
            CorpusRevisionIdentity(
                source_uid=source_uid,
                revision_occurrence_id=previous.revision_occurrence_id,
                content_revision_id=tentative.content_revision_id,
                content_blob_id=tentative.content_blob_id,
            )
            if unchanged_revision
            else tentative
        )
        updated_at = previous.updated_at if unchanged_revision else self._updated_at

        section_ordinals: dict[str, int] = {}
        for chunk in chunks:
            section = str(chunk.get("section_path") or "")
            ordinal = section_ordinals.get(section, 0)
            section_ordinals[section] = ordinal + 1
            atom_identity = stable_atom_identity(source_uid, section, ordinal)
            content_hash = passage_content_hash(str(chunk.get("content") or ""))
            chunk.update(
                qrel_target_id=stable_qrel_target_id(
                    source_uid=source_uid,
                    revision_occurrence_id=revision.revision_occurrence_id,
                    atom_identity=atom_identity,
                    passage_hash=content_hash,
                ),
                source_uid=source_uid,
                revision_occurrence_id=revision.revision_occurrence_id,
                content_revision_id=revision.content_revision_id,
                content_blob_id=revision.content_blob_id,
                atom_identity=atom_identity,
                passage_content_hash=content_hash,
                origin=source.origin,
                origin_subtype=source.origin_subtype,
                source='discovered' if source.origin == 'discovered' else source.name,
                corpus_state="live",
                correction_revision_identity=None,
                updated_at=updated_at,
            )
        return chunks


def project_sources(
    projector: CorpusProjector,
    chunks: Iterable[dict],
    sources: Iterable[object],
) -> list[dict]:
    """Project a mixed chunk list by its resolved source and path."""

    source_by_name = {str(source.name): source for source in sources}
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for chunk in chunks:
        key = (
            str(chunk.get("workspace_id") or ""),
            str(chunk.get("source") or ""),
            normalize_path(str(chunk.get("source_path") or "")),
        )
        groups.setdefault(key, []).append(chunk)
    projected: list[dict] = []
    for key, source_chunks in groups.items():
        source_name = key[1]
        try:
            source = source_by_name[source_name]
        except KeyError as exc:
            raise CorpusProjectionError(
                f"chunk source {source_name!r} has no resolved source config"
            ) from exc
        projected.extend(projector.project_source(source_chunks, source))
    return projected


__all__ = [
    "CorpusProjectionError",
    "CorpusProjector",
    "PreviousSourceRevision",
    "project_sources",
    "read_previous_source_revisions",
]
