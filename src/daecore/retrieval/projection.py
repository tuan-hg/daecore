"""Current corpus-to-index projection semantics.

This module owns semantic row stamping. ``daecore.storage`` owns SQL shape and
sidecar writes; parsers own source text extraction. Keeping the boundary here
prevents full, scoped, and replay builds from inventing their own coordinate or
identity rules.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from daecore.chunk_identity import (
    passage_content_hash,
    stable_qrel_target_id,
)
from daecore.documents.identity import normalize_path
from daecore.ignore_policy import IgnoreRules, PatternList, workspace_ignore_case
from daecore.storage.index.schema import (
    CorpusRevisionIdentity,
    corpus_revision_identity,
    normalized_source_projection,
    stable_atom_identity,
    stable_source_uid,
)

# No archive patterns: only the automatic sealing rules apply.
_NO_ARCHIVE_PATTERNS = IgnoreRules()


class CorpusProjectionError(ValueError):
    """Source rows cannot be projected without fabricating an identity."""


@dataclass(frozen=True)
class PreviousSourceRevision:
    source_uid: str
    content_revision_id: str
    revision_occurrence_id: str
    updated_at: str


def detect_corpus_state(
    source_path: str,
    *,
    document_sealed: bool = False,
    source_sealed: bool = False,
    archive: IgnoreRules = _NO_ARCHIVE_PATTERNS,
) -> tuple[str, str | None]:
    """Apply operator policy before automatic document-sealing rules.

    The archive patterns read as .gitignore lines: a path they match, alone
    or through a folder above it, is sealed, and a `!` line matching the path
    itself keeps it live over every automatic rule. Neither admits an excluded
    file. Automatic archive folder names ignore case. An absent parser
    declaration supplies no reason to hide a document.
    """

    normalized = normalize_path(source_path)
    if archive.is_ignored(normalized):
        return "sealed", "pattern"
    if archive.decide(normalized, is_dir=False) is False:
        return "live", None
    if source_sealed:
        return "sealed", "source"
    if any(part.lower() in ('archive', 'archived') for part in normalized.split("/")[:-1]):
        return "sealed", "path_segment"
    if document_sealed:
        return "sealed", "banner"
    return "live", None


def archive_rules(config) -> IgnoreRules:
    """A workspace's archive patterns, compiled under its case rule."""
    patterns = tuple(config.archive.patterns)
    if not patterns:
        return _NO_ARCHIVE_PATTERNS
    return _compiled_archive(patterns, workspace_ignore_case(Path(config.repo_root)))


@lru_cache(maxsize=64)
def _compiled_archive(patterns: tuple[str, ...], ignore_case: bool) -> IgnoreRules:
    return IgnoreRules((PatternList('\n'.join(patterns), ignore_case=ignore_case),))


def read_previous_source_revisions(conn) -> dict[str, PreviousSourceRevision]:
    """Read one internally consistent current revision per logical source.

    The served generation may still be the installed previous layout, which
    names the same first-seen instant ``observed_at`` and keeps withdrawn
    revisions behind ``served_to``. Either layout carries an unchanged source's
    revision and first-seen time into the rebuild, so a schema change never
    reports the whole corpus as newly changed.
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
    rows = conn.execute(
        "SELECT DISTINCT source_uid, content_revision_id, "
        f"revision_occurrence_id, {first_seen} "
        f"FROM chunks WHERE memory_id IS NULL{current}"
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
        updated_at: str,
        previous_revisions: dict[str, PreviousSourceRevision] | None = None,
    ) -> None:
        if not projection_version.strip():
            raise ValueError("projection_version must not be empty")
        if not updated_at.strip():
            raise ValueError("the projection time must not be empty")
        self._projection_version = projection_version
        self._updated_at = updated_at
        self._previous = dict(previous_revisions or {})

    def project_source(
        self, chunks: list[dict], source, *, archive: IgnoreRules = _NO_ARCHIVE_PATTERNS,
    ) -> list[dict]:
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

        corpus_state, state_reason = detect_corpus_state(
            source_path,
            document_sealed=all(
                (chunk.get('metadata') or {}).get('parser_trace', {}).get('document_sealed') is True
                for chunk in chunks
            ),
            source_sealed=bool(source.sealed),
            archive=archive,
        )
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
                projection_version=self._projection_version,
                origin=source.origin,
                origin_subtype=source.origin_subtype,
                corpus_state=corpus_state,
                corpus_state_reason=state_reason,
                correction_revision_identity=None,
                updated_at=updated_at,
            )
        return chunks


def project_sources(
    projector: CorpusProjector,
    chunks: Iterable[dict],
    sources: Iterable[object],
    *,
    archive: IgnoreRules = _NO_ARCHIVE_PATTERNS,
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
