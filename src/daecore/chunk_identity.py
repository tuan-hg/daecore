"""Stable identities of canonical chunk units and bounded passages.

The derivation rules the chunking contract owns: what content, source, and
geometry each hash is taken over. A root module, so storage can check a
projected identity without loading the chunking package.
"""

from __future__ import annotations

import hashlib
import json

from daecore.digests import is_sha256
from daecore.evidence_identity import EvidenceKind, derive


def chunk_id(
    content: str,
    source_path: str,
    section_path: str | None = None,
    workspace_id: str | None = None,
) -> str:
    """Return the stable content address for one canonical unit or passage."""

    raw = content + "\x1f" + source_path + "\x1f" + (section_path or "")
    if workspace_id:
        raw = workspace_id + "\x1f" + raw
    return derive(EvidenceKind.CORPUS, raw)


def canonical_parent_id(
    *,
    source_uid: str,
    atom_identity: str,
    parent_content_hash: str,
) -> str:
    """Identify one canonical atom without collapsing equal sibling bytes."""

    raw = (
        "canonical-parent.v1\n"
        f"{source_uid}\n{atom_identity}\n{parent_content_hash}"
    )
    return derive(EvidenceKind.CORPUS, raw)


def passage_id(
    *,
    parent_id: str,
    passage_ordinal: int,
    passage_content_hash: str,
) -> str:
    """Identify one bounded child by its parent, position, and exact bytes."""

    if passage_ordinal < 0:
        raise ValueError("passage ordinal must be non-negative")
    raw = (
        "bounded-passage.v1\n"
        f"{parent_id}\n{passage_ordinal}\n{passage_content_hash}"
    )
    return derive(EvidenceKind.CORPUS, raw)


def section_passage_target(
    *,
    workspace_id: str,
    source_path: str,
    section_path: tuple[str, ...],
    section_occurrence: int,
    text_sha256: str,
) -> str:
    """The relevance target of a packed passage: its section instance and exact rendered bytes.

    Equal passages in one section instance share it, so a grade stays bound to the text it judged.
    """
    return sha256_text(canonical_json(['section-passage-target.v1', workspace_id, source_path,
                                       list(section_path), section_occurrence, text_sha256]))


def section_passage_id(target: str, occurrence: int) -> str:
    """Identify one packed passage by its relevance target and its occurrence among passages sharing it."""
    if occurrence < 0:
        raise ValueError("passage occurrence must be non-negative")
    return derive(EvidenceKind.CORPUS, canonical_json(['section-passage.v1', target, occurrence]))


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_content(value: str) -> str:
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def passage_content_hash(content: str) -> str:
    return sha256_text(normalize_content(content))


def stable_qrel_target_id(
    *,
    source_uid: str,
    revision_occurrence_id: str,
    atom_identity: str,
    passage_hash: str,
    passage_ordinal: int | None = None,
    memory_id: str | None = None,
    correction_revision_identity: str | None = None,
) -> str:
    """Return the projection-independent retrieval-judgment identity."""

    for label, value in (
        ("source_uid", source_uid),
        ("revision_occurrence_id", revision_occurrence_id),
        ("atom_identity", atom_identity),
        ("passage_hash", passage_hash),
    ):
        if not is_sha256(str(value or "")):
            raise ValueError(f"{label} must be a SHA-256 hex digest")
    if memory_id is None:
        if correction_revision_identity is not None:
            raise ValueError("corpus identity cannot carry a correction identity")
        payload = {
            "identity_schema": "qrel-target.corpus.v1",
            "source_uid": source_uid,
            "revision_occurrence_id": revision_occurrence_id,
            "atom_identity": atom_identity,
            "passage_content_hash": passage_hash,
        }
        if passage_ordinal is not None:
            if passage_ordinal < 0:
                raise ValueError("passage_ordinal must be non-negative")
            payload = {
                **payload,
                "identity_schema": "qrel-target.corpus-passage.v1",
                "passage_ordinal": passage_ordinal,
            }
    else:
        if passage_ordinal is not None:
            raise ValueError("memory identity cannot carry a passage ordinal")
        if not memory_id.strip() or not str(correction_revision_identity or "").strip():
            raise ValueError("memory identity requires memory and correction identities")
        payload = {
            "identity_schema": "qrel-target.memory.v1",
            "memory_id": memory_id,
            "correction_revision_identity": correction_revision_identity,
            "passage_content_hash": passage_hash,
        }
    return sha256_text(canonical_json(payload))


__all__ = [
    "canonical_json",
    "canonical_parent_id",
    "chunk_id",
    "normalize_content",
    "passage_content_hash",
    "passage_id",
    "section_passage_id",
    "section_passage_target",
    "sha256_text",
    "stable_qrel_target_id",
]
