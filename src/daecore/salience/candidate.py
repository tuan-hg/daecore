"""Unified Salience candidate for corpus rows and store-owned memory records."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from daecore.memory.coordinates import governance, standing
from daecore.memory.schema import MemoryRecord


@dataclass(frozen=True)
class SalienceCandidate:
    id: str
    content: str
    score: float
    source: str  # 'generated_memory' | 'corpus'
    origin: str
    origin_subtype: str | None
    # Attribution degrades to None when a raw chunk row's provenance pair
    # does not normalize; record-backed candidates always carry both.
    standing: str | None
    governance: str | None
    attention: str | None
    corpus_state: str | None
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
        now: datetime | None = None,
    ) -> SalienceCandidate:
        return cls(
            id=record.id,
            content=record.content,
            score=float(score),
            source=source,
            score_kind=score_kind,
            origin=record.origin.value,
            origin_subtype=record.origin_subtype,
            standing=standing(record.origin, record.origin_subtype).value,
            governance=governance(record.origin).value,
            attention=(
                attention.value
                if (attention := record.attention_state(now))
                else None
            ),
            corpus_state=None,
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
    def from_corpus_hit(cls, hit: dict[str, Any], *, source: str = 'corpus') -> SalienceCandidate:
        """Normalize a current-schema corpus search hit."""
        raw_origin = hit.get('origin')
        origin = str(raw_origin or 'declared')
        # A hit with no origin defaults to declared, which requires a null
        # subtype — a stray subtype must not ride along with the default.
        origin_subtype = hit.get('origin_subtype') if raw_origin else None
        try:
            resolved_standing = standing(origin, origin_subtype).value
            resolved_governance = governance(origin).value
        except ValueError:
            # Chunk rows are unvalidated; a non-normalizable pair degrades
            # attribution instead of aborting pre-attentive inference.
            resolved_standing = None
            resolved_governance = None
        return cls(
            id=str(hit.get('chunk_id') or hit.get('source_path') or hit.get('source') or 'corpus'),
            content=str(hit.get('text') or hit.get('content') or ''),
            score=float(hit.get('score') or 0.0),
            source=source,
            origin=origin,
            origin_subtype=origin_subtype,
            standing=resolved_standing,
            governance=resolved_governance,
            attention=None,
            corpus_state=hit.get('corpus_state'),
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
