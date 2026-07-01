"""Autonomous generated-memory conflict resolution.

Conflict detection delegates to ``daecore.memory.conflict_signals``; this module
owns packet shape, agent-decision validation, and state mutation. The embedder
is a soft dependency: when absent, lexical, numeric, and lifecycle detectors
still run.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from daecore.memory.conflict_signals import (
    ConflictReport,
    cosine_similarity,
    embed_records,
    evaluate_conflict,
    shared_terms,
)
from daecore.memory.correction import apply_supersession_fields
from daecore.memory.policy import CONFLICT_FLAG_THRESHOLD, TERMINAL_STATES
from daecore.memory.schema import (
    MEMORY_SCHEMA_VERSION,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryState,
    format_time,
    memory_id,
    utc_now,
)


class ResolutionAction(str, Enum):
    MERGE = 'merge'
    SUPERSEDE = 'supersede'
    QUARANTINE = 'quarantine'
    SCOPE_SPLIT = 'scope_split'
    NONE = 'none'


@dataclass(frozen=True)
class MemoryResolution:
    action: ResolutionAction
    winner_id: str | None
    loser_id: str | None
    confidence: float
    reason: str

    def to_dict(self) -> dict:
        return {
            'action': self.action.value,
            'winner_id': self.winner_id,
            'loser_id': self.loser_id,
            'confidence': self.confidence,
            'reason': self.reason,
        }


def _evaluate_pair(
    left: MemoryRecord,
    right: MemoryRecord,
    *,
    vectors: dict[str, list[float]] | None,
    threshold: float,
) -> ConflictReport:
    cosine: float | None = None
    if vectors is not None:
        left_vec = vectors.get(left.id)
        right_vec = vectors.get(right.id)
        if left_vec and right_vec:
            cosine = cosine_similarity(left_vec, right_vec)
    return evaluate_conflict(left, right, cosine=cosine, threshold=threshold)


def _pick_winner(a: MemoryRecord, b: MemoryRecord) -> tuple[MemoryRecord, MemoryRecord, float]:
    score_a = (
        a.confidence
        + (0.05 * a.validated_use_count)
        + (0.03 * a.successful_use_count)
        + (0.10 if a.evidence else 0.0)
        + (0.05 if a.updated_at > b.updated_at else 0.0)
    )
    score_b = (
        b.confidence
        + (0.05 * b.validated_use_count)
        + (0.03 * b.successful_use_count)
        + (0.10 if b.evidence else 0.0)
        + (0.05 if b.updated_at > a.updated_at else 0.0)
    )
    if score_b > score_a:
        winner, loser = b, a
        confidence = min(1.0, 0.60 + (score_b - score_a))
    else:
        winner, loser = a, b
        confidence = min(1.0, 0.60 + (score_a - score_b))
    return winner, loser, round(confidence, 4)


def _conflict_id(a_id: str, b_id: str) -> str:
    key = '|'.join(sorted([a_id, b_id]))
    return 'conf_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]


def _active_records(store) -> list[MemoryRecord]:
    return [
        r for r in store.list_records()
        if r.state in {MemoryState.ACTIVE, MemoryState.CANDIDATE}
    ]


def _shared_terms(a: MemoryRecord, b: MemoryRecord) -> list[str]:
    return sorted(shared_terms(a, b))


def _maybe_embed_records(
    records: Sequence[MemoryRecord],
    embedder,
) -> dict[str, list[float]] | None:
    if embedder is None or not records:
        return None
    try:
        return embed_records(records, embedder)
    except Exception:
        return None


def build_conflict_packets(
    store,
    *,
    now: datetime | None = None,
    min_confidence: float = 0.70,
    embedder=None,
    flag_threshold: float = CONFLICT_FLAG_THRESHOLD,
) -> list[dict[str, Any]]:
    """Build structured conflict packets for the primary agent to reason over."""
    now = now or utc_now()
    records = _active_records(store)
    vectors = _maybe_embed_records(records, embedder)
    packets: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, left in enumerate(records):
        for right in records[idx + 1:]:
            report = _evaluate_pair(left, right, vectors=vectors, threshold=flag_threshold)
            if not report.flagged:
                continue
            conflict_id = _conflict_id(left.id, right.id)
            if conflict_id in seen:
                continue
            seen.add(conflict_id)
            winner, loser, confidence = _pick_winner(left, right)
            suggested_action = (
                ResolutionAction.SUPERSEDE
                if confidence >= min_confidence
                else ResolutionAction.QUARANTINE
            )
            packets.append({
                'schema_version': MEMORY_SCHEMA_VERSION,
                'conflict_id': conflict_id,
                'created_at': format_time(now),
                'records': [left.to_dict(), right.to_dict()],
                'record_ids': [left.id, right.id],
                'scope': left.scope,
                'suggested_action': suggested_action.value,
                'suggested_winner_id': winner.id if suggested_action == ResolutionAction.SUPERSEDE else None,
                'suggested_loser_id': loser.id if suggested_action == ResolutionAction.SUPERSEDE else None,
                'suggested_confidence': confidence,
                'evidence': {
                    'shared_terms': _shared_terms(left, right),
                    'same_scope': left.scope == right.scope,
                    'confidence_delta': round(abs(left.confidence - right.confidence), 4),
                    'left_validation_count': left.validated_use_count,
                    'right_validation_count': right.validated_use_count,
                    'left_successful_use_count': left.successful_use_count,
                    'right_successful_use_count': right.successful_use_count,
                    'detection': report.to_dict(),
                },
                'decision_contract': {
                    'required_fields': ['conflict_id', 'action', 'confidence', 'reasoning'],
                    'actions': [action.value for action in ResolutionAction],
                    'supersede_fields': ['winner_id', 'loser_id'],
                    'merge_fields': ['merged_content'],
                    'quarantine_fields': ['record_ids'],
                    'minimum_confidence': min_confidence,
                },
                'agent_instructions': [
                    'Decide using current repo evidence when available, not only memory confidence.',
                    'Prefer supersede when one memory is clearly stale or contradicted.',
                    'Prefer merge when both memories contain compatible useful details.',
                    'Prefer quarantine when the conflict is real but evidence is insufficient.',
                    'Never mutate canonical docs from this decision; this applies generated memory only.',
                    'Inspect evidence.detection.signals for the fired detectors and cosine before deciding.',
                ],
            })
    return packets


def _validate_decision_conflict(records: dict[str, MemoryRecord], decision: dict[str, Any]) -> tuple[str, MemoryRecord | None, MemoryRecord | None]:
    conflict_id = str(decision.get('conflict_id') or '')
    winner_id = decision.get('winner_id')
    loser_id = decision.get('loser_id')
    winner = records.get(winner_id) if winner_id else None
    loser = records.get(loser_id) if loser_id else None
    if winner_id and winner is None:
        raise ValueError(f'Unknown winner_id: {winner_id}')
    if loser_id and loser is None:
        raise ValueError(f'Unknown loser_id: {loser_id}')
    if winner and loser:
        expected = _conflict_id(winner.id, loser.id)
        if conflict_id and conflict_id != expected:
            raise ValueError(f'conflict_id does not match winner/loser pair: expected {expected}')
    return conflict_id, winner, loser


def _decision_conflict_is_active(
    records: dict[str, MemoryRecord],
    conflict_id: str,
    decision: dict[str, Any],
    *,
    vectors: dict[str, list[float]] | None = None,
    flag_threshold: float = CONFLICT_FLAG_THRESHOLD,
) -> bool:
    ids: list[str] = []
    for key in ('winner_id', 'loser_id'):
        if decision.get(key):
            ids.append(str(decision[key]))
    ids.extend(str(record_id) for record_id in decision.get('record_ids') or [])
    ids = list(dict.fromkeys(ids))
    for idx, left_id in enumerate(ids):
        left = records.get(left_id)
        if left is None or left.state not in {MemoryState.ACTIVE, MemoryState.CANDIDATE}:
            continue
        for right_id in ids[idx + 1:]:
            right = records.get(right_id)
            if right is None or right.state not in {MemoryState.ACTIVE, MemoryState.CANDIDATE}:
                continue
            if _conflict_id(left.id, right.id) != conflict_id:
                continue
            if _evaluate_pair(left, right, vectors=vectors, threshold=flag_threshold).flagged:
                return True
    return False


def _append_agent_resolution_events(store, records: list[MemoryRecord], *, now: datetime, reasoning: str, metadata: dict[str, Any]) -> None:
    for record in records:
        store.append_event(MemoryEvent(
            record_id=record.id,
            event_type=MemoryEventType.RESOLVED,
            created_at=now,
            reason=reasoning,
            metadata=metadata,
        ))


def apply_agent_resolution(
    store,
    decision: dict[str, Any],
    *,
    now: datetime | None = None,
    min_confidence: float = 0.70,
    embedder=None,
    flag_threshold: float = CONFLICT_FLAG_THRESHOLD,
) -> dict[str, Any]:
    """Apply a primary-agent memory conflict decision with guardrails."""
    now = now or utc_now()
    try:
        action = ResolutionAction(decision.get('action'))
    except ValueError as exc:
        raise ValueError(f"Unsupported resolution action: {decision.get('action')!r}") from exc
    confidence = float(decision.get('confidence', 0.0))
    reasoning = str(decision.get('reasoning') or decision.get('reason') or '').strip()
    if confidence < min_confidence and action not in {ResolutionAction.NONE, ResolutionAction.QUARANTINE}:
        raise ValueError(f'Agent decision confidence {confidence:.3f} is below {min_confidence:.3f}')
    if not reasoning:
        raise ValueError('Agent resolution requires non-empty reasoning')

    records = {r.id: r for r in store.list_records(include_inactive=True)}
    conflict_id, winner, loser = _validate_decision_conflict(records, decision)
    if action != ResolutionAction.NONE:
        if not conflict_id:
            raise ValueError('Agent resolution requires conflict_id from an active conflict packet')
        decision_ids: list[Any] = [decision.get('winner_id'), decision.get('loser_id')]
        decision_ids.extend(decision.get('record_ids') or [])
        decision_records = [
            records[rid]
            for rid in dict.fromkeys(decision_ids)
            if rid and rid in records
        ]
        decision_vectors = _maybe_embed_records(decision_records, embedder)
        if not _decision_conflict_is_active(
            records,
            conflict_id,
            decision,
            vectors=decision_vectors,
            flag_threshold=flag_threshold,
        ):
            raise ValueError(f'No active generated-memory conflict packet matches {conflict_id}')
    changed: list[MemoryRecord] = []
    created: MemoryRecord | None = None
    metadata = {
        'conflict_id': conflict_id,
        'agent_resolution': {
            'action': action.value,
            'confidence': confidence,
            'winner_id': decision.get('winner_id'),
            'loser_id': decision.get('loser_id'),
            'record_ids': list(decision.get('record_ids') or []),
        },
    }

    if action == ResolutionAction.NONE:
        return {
            'applied': False,
            'action': action.value,
            'conflict_id': conflict_id,
            'reason': reasoning,
        }

    winner_id = winner.id if winner is not None else None
    loser_id = loser.id if loser is not None else None
    # Mutate + write + events under one lock hold against a FRESH read so a
    # concurrent writer to a participant between validation and the write is not
    # clobbered by update_many substituting this pass's stale copy. Participants
    # are re-resolved to the live record (a concurrent forget may have removed
    # one) and the supersede target is re-checked live before it is retired. The
    # conflict-active validation above stays outside the lock because it embeds
    # records; the precondition recheck here covers the narrow race it leaves.
    with store._locked():
        records = {r.id: r for r in store.list_records(include_inactive=True)}
        winner = records.get(winner_id) if winner_id is not None else None
        loser = records.get(loser_id) if loser_id is not None else None

        if action == ResolutionAction.SUPERSEDE:
            if winner is None or loser is None:
                raise ValueError('supersede requires winner_id and loser_id')
            if loser.state in TERMINAL_STATES:
                raise ValueError(
                    f'supersede loser {loser.id!r} is already retired '
                    f'(state={loser.state.value})'
                )
            apply_supersession_fields(loser, winner, now=now)
            loser.conflict_count += 1
            changed = [winner, loser]

        elif action == ResolutionAction.MERGE:
            if winner is None or loser is None:
                raise ValueError('merge requires winner_id and loser_id')
            merged_content = str(decision.get('merged_content') or '').strip()
            if not merged_content:
                raise ValueError('merge requires merged_content')
            merged_scope = decision.get('scope') or winner.scope
            if memory_id(merged_content, merged_scope) in {winner.id, loser.id}:
                raise ValueError(
                    'merge resolved to an existing conflict participant; use supersede or provide distinct merged_content'
                )
            created = store.remember(
                merged_content,
                tier=winner.tier,
                source='agent-resolution',
                declared_types=list(winner.types),
                scope=merged_scope,
                confidence=confidence,
                now=now,
                state=MemoryState.CANDIDATE,
                linked_memory_ids=[winner.id, loser.id],
                metadata={'merged_from': [winner.id, loser.id], 'conflict_id': conflict_id},
            )
            for record in (winner, loser):
                apply_supersession_fields(record, created, now=now)
            changed = [winner, loser, created]

        elif action == ResolutionAction.QUARANTINE:
            target_ids = list(decision.get('record_ids') or [])
            if not target_ids and loser is not None:
                target_ids = [loser.id]
            if not target_ids:
                raise ValueError('quarantine requires record_ids or loser_id')
            for record_id in target_ids:
                record = records.get(record_id)
                if record is None:
                    raise ValueError(f'Unknown quarantine record_id: {record_id}')
                record.state = MemoryState.QUARANTINED
                record.conflict_count += 1
                record.updated_at = now
                changed.append(record)

        elif action == ResolutionAction.SCOPE_SPLIT:
            scope_overrides = dict(decision.get('scope_overrides') or {})
            if not scope_overrides:
                raise ValueError('scope_split requires scope_overrides')
            for record_id, scope in scope_overrides.items():
                record = records.get(record_id)
                if record is None:
                    raise ValueError(f'Unknown scope_split record_id: {record_id}')
                record.scope = str(scope)
                record.updated_at = now
                changed.append(record)

        store.update_many(changed)
        _append_agent_resolution_events(store, changed, now=now, reasoning=reasoning, metadata=metadata)
    return {
        'applied': True,
        'action': action.value,
        'conflict_id': conflict_id,
        'changed_ids': [record.id for record in changed],
        'created_id': created.id if created else None,
        'reason': reasoning,
    }


def resolve_conflicts(
    store,
    *,
    now: datetime | None = None,
    apply: bool = False,
    min_confidence: float = 0.70,
    embedder=None,
    flag_threshold: float = CONFLICT_FLAG_THRESHOLD,
) -> list[MemoryResolution]:
    now = now or utc_now()
    records = _active_records(store)
    vectors = _maybe_embed_records(records, embedder)
    decisions: list[MemoryResolution] = []
    pairs: list[tuple[str, str]] = []  # (winner_id, loser_id), in detection order
    resolved_ids: set[str] = set()
    for idx, left in enumerate(records):
        if left.id in resolved_ids:
            continue
        for right in records[idx + 1:]:
            if right.id in resolved_ids:
                continue
            if not _evaluate_pair(left, right, vectors=vectors, threshold=flag_threshold).flagged:
                continue
            winner, loser, confidence = _pick_winner(left, right)
            if confidence < min_confidence:
                decisions.append(MemoryResolution(
                    action=ResolutionAction.QUARANTINE,
                    winner_id=None,
                    loser_id=None,
                    confidence=confidence,
                    reason='Potential conflict had insufficient confidence for automatic supersession.',
                ))
                continue
            pairs.append((winner.id, loser.id))
            resolved_ids.add(loser.id)
            decisions.append(MemoryResolution(
                action=ResolutionAction.SUPERSEDE,
                winner_id=winner.id,
                loser_id=loser.id,
                confidence=confidence,
                reason='Higher-confidence same-scope memory superseded weaker conflicting memory.',
            ))
            break
    if apply and pairs:
        # Mutate + write under one lock hold against a FRESH read. Detection ran
        # lockless (it embeds every active record — too slow to hold the lock
        # across), so re-resolve each pair to the live record here: a concurrent
        # writer to a winner/loser between detection and the write must not be
        # clobbered by update_many substituting this pass's stale copy. Skip a
        # loser a concurrent op already retired (idempotent precondition recheck).
        with store._locked():
            live = {r.id: r for r in store.list_records(include_inactive=True)}
            changed: list[MemoryRecord] = []
            for winner_id, loser_id in pairs:
                winner = live.get(winner_id)
                loser = live.get(loser_id)
                if winner is None or loser is None or loser.state in TERMINAL_STATES:
                    continue
                apply_supersession_fields(loser, winner, now=now)
                loser.conflict_count += 1
                changed.extend([winner, loser])
            if changed:
                store.update_many(changed, event_type=MemoryEventType.RESOLVED, reason='auto conflict resolution')
    return decisions
