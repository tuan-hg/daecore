"""Unified Salience candidate — normalizes both durable-memory surfaces.

Stage 2 (Infer) draws from two surfaces with different field shapes: canonical
corpus (source-doc chunks) and generated-memory records. Both normalize into one
SalienceCandidate carrying the pedigree the attention gate filters on
(epistemic_class / validation_status / action_vector) and the OCI coordinate
attributes the coordinate-bias scorer ranks on (zone / code_anchors / valid_at /
invalid_at / evidence / linked_memory_ids — the same attribute names the scorer
reads off a record, so apply_coordinate_bias works on a candidate directly).
Corpus chunks are not record-backed, so they take canonical pedigree and null
coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from daecore.memory.schema import MemoryRecord


@dataclass(frozen=True)
class SalienceCandidate:
    id: str
    content: str
    score: float
    source: str  # 'generated_memory' | 'canonical_corpus' | 'explicit'
    epistemic_class: str | None
    validation_status: str | None
    action_vector: str | None
    zone: str = 'unanchored'
    code_anchors: tuple[dict[str, Any], ...] = ()
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    linked_memory_ids: tuple[str, ...] = ()
    project_id: str | None = None
    matched_trigger: str | None = None  # set for explicit-rule fires
    cooldown_seconds: int = 0  # explicit-rule re-fire cooldown (seconds); 0 = none
    max_fires_per_session: int = 0  # explicit-rule per-session fire cap; 0 = unlimited

    @classmethod
    def from_record(
        cls,
        record: MemoryRecord,
        *,
        score: float,
        source: str = 'generated_memory',
        matched_trigger: str | None = None,
        cooldown_seconds: int = 0,
        max_fires_per_session: int = 0,
    ) -> SalienceCandidate:
        return cls(
            id=record.id,
            content=record.content,
            score=float(score),
            source=source,
            epistemic_class=record.epistemic_class,
            validation_status=record.validation_status,
            action_vector=record.action_vector,
            zone=record.zone or 'unanchored',
            code_anchors=tuple(record.code_anchors or ()),
            valid_at=record.valid_at,
            invalid_at=record.invalid_at,
            evidence=dict(record.evidence or {}),
            linked_memory_ids=tuple(record.linked_memory_ids or ()),
            project_id=record.scope,
            matched_trigger=matched_trigger,
            cooldown_seconds=int(cooldown_seconds),
            max_fires_per_session=int(max_fires_per_session),
        )

    @classmethod
    def from_corpus_hit(cls, hit: dict[str, Any], *, source: str = 'canonical_corpus') -> SalienceCandidate:
        """Normalize a corpus search hit. Corpus chunks are curated canonical
        source with no coordinate metadata, so pedigree is injected as canonical
        and every OCI coordinate axis is null (contributes no spatial bias)."""
        return cls(
            id=str(hit.get('chunk_id') or hit.get('source_path') or hit.get('source') or 'corpus'),
            content=str(hit.get('text') or hit.get('content') or ''),
            score=float(hit.get('score') or 0.0),
            source=source,
            epistemic_class='canonical',
            validation_status='canonical',
            action_vector=None,
            zone='unanchored',
            code_anchors=(),
            valid_at=None,
            invalid_at=None,
            evidence=dict(hit.get('evidence') or {}),
            linked_memory_ids=(),
            project_id=None,
        )


__all__ = ['SalienceCandidate']
