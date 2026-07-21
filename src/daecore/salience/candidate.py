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

from daecore.memory.coordinates import epistemic_class_for_authority
from daecore.memory.schema import MemoryRecord


@dataclass(frozen=True)
class SalienceCandidate:
    id: str
    content: str
    score: float
    source: str  # 'generated_memory' | 'canonical_corpus'
    epistemic_class: str | None
    validation_status: str | None
    action_vector: str | None
    content_type: str | None = None  # intake comprehension facet (trap/decision/
    # constraint/mechanism/procedure/observation) — the non-imperative label the
    # push surface renders so inferred memory presents as evidence, never as a
    # MUST:/Caution: directive.
    zone: str = 'unanchored'
    code_anchors: tuple[dict[str, Any], ...] = ()
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    linked_memory_ids: tuple[str, ...] = ()
    # Origin-workspace attribution (provenance only; generated memory is
    # federated, so this never gates firing).
    workspace_id: str | None = None
    # Identity of the relevance score ('hybrid_fused' / 'lexical_overlap' /
    # 'corpus_fused'). Different kinds are different quantities: a threshold
    # calibrated for one must never be applied to another; the monitor-only
    # stream records this identity per computed candidate.
    score_kind: str | None = None

    @classmethod
    def from_record(
        cls,
        record: MemoryRecord,
        *,
        score: float,
        source: str = 'generated_memory',
        score_kind: str | None = None,
    ) -> SalienceCandidate:
        return cls(
            id=record.id,
            content=record.content,
            score=float(score),
            source=source,
            score_kind=score_kind,
            epistemic_class=record.epistemic_class,
            validation_status=record.validation_status,
            action_vector=record.action_vector,
            content_type=record.content_type,
            zone=record.zone or 'unanchored',
            code_anchors=tuple(record.code_anchors or ()),
            valid_at=record.valid_at,
            invalid_at=record.invalid_at,
            evidence=dict(record.evidence or {}),
            linked_memory_ids=tuple(record.linked_memory_ids or ()),
            workspace_id=record.workspace_id,
        )

    @classmethod
    def from_corpus_hit(cls, hit: dict[str, Any], *, source: str = 'canonical_corpus') -> SalienceCandidate:
        """Normalize a corpus search hit. Pedigree is bridged from the chunk's
        stored `authority` facet, NOT hardcoded: a canonical-root chunk
        stays floor-eligible `canonical`; a local/imported-root chunk becomes
        `imported` (outside the floor — recall-able but never pushed
        pre-attentively). A hit with no authority
        defaults to canonical (the prior behavior). `action_vector` is carried
        from the stamped facet. OCI coordinate axes stay null (no spatial bias)."""
        epistemic = epistemic_class_for_authority(hit.get('authority'))
        return cls(
            id=str(hit.get('chunk_id') or hit.get('source_path') or hit.get('source') or 'corpus'),
            content=str(hit.get('text') or hit.get('content') or ''),
            score=float(hit.get('score') or 0.0),
            source=source,
            epistemic_class=epistemic,
            validation_status='canonical' if epistemic == 'canonical' else 'unverified',
            action_vector=hit.get('action_vector'),
            content_type=hit.get('content_type'),
            zone='unanchored',
            code_anchors=(),
            valid_at=None,
            invalid_at=None,
            evidence=dict(hit.get('evidence') or {}),
            linked_memory_ids=(),
            workspace_id=None,
            score_kind='corpus_fused',
        )


__all__ = ['SalienceCandidate']
