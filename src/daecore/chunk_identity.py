"""Stable identities of canonical chunk units and bounded passages.

The derivation rules the chunking contract owns: what content, source, and
geometry each hash is taken over. A root module, so storage can check a
projected identity without loading the chunking package.
"""

from __future__ import annotations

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


__all__ = ["canonical_parent_id", "chunk_id", "passage_id"]
