"""Current corpus-to-index projection semantics.

This module owns semantic row stamping. ``daecore.storage`` owns SQL shape and
sidecar writes; parsers own source text extraction. Keeping the boundary here
prevents full, scoped, and replay builds from inventing their own coordinate or
identity rules.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable
from dataclasses import dataclass

from daecore.config.schema import ArchiveConfig
from daecore.storage.schema import (
    CorpusRevisionIdentity,
    corpus_revision_identity,
    normalize_path,
    normalized_source_projection,
    passage_content_hash,
    stable_atom_identity,
    stable_qrel_target_id,
    stable_source_uid,
)

_DEFAULT_ARCHIVE = ArchiveConfig()


class CorpusProjectionError(ValueError):
    """Source rows cannot be projected without fabricating an identity."""


@dataclass(frozen=True)
class PreviousSourceRevision:
    source_uid: str
    content_revision_id: str
    revision_occurrence_id: str
    observed_at: str
    served_from: str


def detect_corpus_state(
    source_path: str,
    *,
    document_sealed: bool = False,
    source_sealed: bool = False,
    sealed_globs: tuple[str, ...] = (),
    archive: ArchiveConfig = _DEFAULT_ARCHIVE,
) -> tuple[str, str | None]:
    """Apply operator policy before automatic document-sealing rules.

    A keep-live exception wins over every sealing rule but never admits an
    excluded file. Glob paths are workspace-relative and case-sensitive;
    automatic archive folder names ignore case. An absent parser declaration
    supplies no reason to hide a document.
    """

    normalized = normalize_path(source_path)
    if any(fnmatch.fnmatchcase(normalized, pattern.replace('\\', '/')) for pattern in archive.live_globs):
        return "live", None
    if source_sealed:
        return "sealed", "source"
    if any(
        fnmatch.fnmatchcase(normalized, pattern.replace("\\", "/"))
        for pattern in (*archive.sealed_globs, *sealed_globs)
    ):
        return "sealed", "source_glob"
    if any(part.lower() in ('archive', 'archived') for part in normalized.split("/")[:-1]):
        return "sealed", "path_segment"
    if document_sealed:
        return "sealed", "banner"
    return "live", None


def read_previous_source_revisions(conn) -> dict[str, PreviousSourceRevision]:
    """Read one internally consistent current revision per logical source."""

    # Inspect the readable columns, including generated identities. Rebuilds
    # preserve revision history independently of its physical storage layout.
    columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_xinfo(chunks)").fetchall()
    }
    required = {"source_uid", "content_revision_id", "revision_occurrence_id",
                "observed_at", "served_from", "memory_id", "served_to"}
    if not required <= columns:
        return {}
    revisions: dict[str, PreviousSourceRevision] = {}
    rows = conn.execute(
        "SELECT DISTINCT source_uid, content_revision_id, "
        "revision_occurrence_id, observed_at, served_from "
        "FROM chunks WHERE memory_id IS NULL AND served_to IS NULL"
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
        projection_version: str,
        observed_at: str,
        served_from: str,
        previous_revisions: dict[str, PreviousSourceRevision] | None = None,
    ) -> None:
        if not projection_version.strip():
            raise ValueError("projection_version must not be empty")
        if not observed_at.strip() or not served_from.strip():
            raise ValueError("projection timestamps must not be empty")
        self._projection_version = projection_version
        self._observed_at = observed_at
        self._served_from = served_from
        self._previous = dict(previous_revisions or {})

    def project_source(self, chunks: list[dict], source, *, archive: ArchiveConfig = _DEFAULT_ARCHIVE) -> list[dict]:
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
            occurrence_boundary=self._served_from,
        )
        previous = self._previous.get(source_uid)
        # One verdict drives revision identity AND both timestamps: they must
        # never disagree, or an unchanged source gets restamped (or a changed
        # one keeps stale observed_at/served_from).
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
        observed_at = previous.observed_at if unchanged_revision else self._observed_at
        served_from = previous.served_from if unchanged_revision else self._served_from

        corpus_state, state_reason = detect_corpus_state(
            source_path,
            document_sealed=all(
                (chunk.get('metadata') or {}).get('parser_trace', {}).get('document_sealed') is True
                for chunk in chunks
            ),
            source_sealed=bool(source.sealed),
            sealed_globs=tuple(source.sealed_globs),
            archive=archive,
        )
        section_ordinals: dict[str, int] = {}
        for chunk in chunks:
            section = str(chunk.get("section_path") or "")
            ordinal = section_ordinals.get(section, 0)
            section_ordinals[section] = ordinal + 1
            atom_identity = stable_atom_identity(source_uid, section, ordinal)
            content_hash = passage_content_hash(str(chunk.get("content") or ""))
            source_authored_at = chunk.get("corpus_date") or chunk.get("date")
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
                projection_version=self._projection_version,
                origin=source.origin,
                origin_subtype=source.origin_subtype,
                corpus_state=corpus_state,
                corpus_state_reason=state_reason,
                correction_revision_identity=None,
                valid_at=chunk.get("valid_at") or source_authored_at or observed_at,
                source_authored_at=source_authored_at,
                observed_at=observed_at,
                served_from=served_from,
                served_to=None,
                edit_episode_id=None,
                edit_episode_policy_id="edit-episode-v1-30m",
                edit_episode_last_change_at=None,
                edit_episode_closed_at=None,
                edit_episode_close_reason=None,
                edit_episode_successor_id=None,
                coverage_state="complete",
                coverage_gap_evidence=None,
                clock_confidence="low" if source_authored_at else "unknown",
                provisional=0,
            )
        return chunks


def project_sources(
    projector: CorpusProjector,
    chunks: Iterable[dict],
    sources: Iterable[object],
    *,
    archive: ArchiveConfig = _DEFAULT_ARCHIVE,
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
        projected.extend(projector.project_source(source_chunks, source, archive=archive))
    return projected


__all__ = [
    "CorpusProjectionError",
    "CorpusProjector",
    "PreviousSourceRevision",
    "detect_corpus_state",
    "project_sources",
    "read_previous_source_revisions",
]
