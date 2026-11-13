"""Shared preparation for agent-facing memory mutation actions.

Public MCP adapters use this module to normalize one request and reject cheap,
deterministic failures before a correction replacement is minted.  The prepared
values are the values the adapter commits.  Authoritative target and lifecycle
checks still run against the fresh record map inside the correction-store lock.
Operator maintenance commands do not use this adapter layer.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from daecore.evidence_identity import (
    OWNED_MEMORY_KINDS,
    EvidenceIdentityError,
    EvidenceKind,
    UnknownEvidenceReference,
    parse_lookup,
)
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import (
    ANNOTATION_CONTENT_MAX,
    MemoryEventType,
    normalize_correction_reason,
)
from daecore.memory.records.correction_occurrences import CORRECTION_HISTORY_TYPES
from daecore.memory.records.schema import MemoryRecord
from daecore.memory.reference import resolve_correction_reference, resolve_record_reference


class MemoryActionIntent(str, Enum):
    REMEMBER = "remember"
    ANNOTATE = "annotate_memory"
    SUPERSEDE = "correct_memory"
    MERGE = "correct_memory merge"
    REVERT = "revert_correction"


@dataclass(frozen=True)
class MemoryActionRefusal:
    """Stable public refusal without pretending to be a commit capability."""

    action: MemoryActionIntent | None
    code: str
    message: str

    def as_text(self) -> str:
        return f"REFUSED [{self.code}]: {self.message}"


@dataclass(frozen=True)
class PreparedMemoryAction:
    """Normalized values an MCP adapter must pass to the mutation owner."""

    action: MemoryActionIntent
    content: str | None = None
    target_memory_ids: tuple[str, ...] = ()
    correction_reason: str | None = None
    correction_id: str | None = None
    author: MemoryAuthor | None = None


PreparedActionResult = PreparedMemoryAction | MemoryActionRefusal


def _refuse(
    action: MemoryActionIntent | None,
    code: str,
    message: str,
) -> MemoryActionRefusal:
    return MemoryActionRefusal(action=action, code=code, message=message)


def _memory_given_as_correction(store: Any, reference: str) -> str | None:
    """For a memory id passed where a correction id belongs, the correction to undo instead."""
    try:
        parsed = parse_lookup(reference)
        if parsed.kind is not EvidenceKind.MEMORY:
            return None
        memory_id = parsed.text if parsed.is_canonical else resolve_record_reference(
            store, parsed.text, expected=EvidenceKind.MEMORY, operation='correction reversion')
    except (EvidenceIdentityError, UnknownEvidenceReference):
        return None
    latest = store.database.latest_transition_for_record(memory_id)
    if latest is not None and latest[1].event_type is MemoryEventType.READOPTED:
        return (f'{memory_id} is a memory id. The latest change involving it deliberately readopted '
                f'{latest[1].record_id}. Readoption is not a correction to undo; '
                'use correct_memory to record a new change or retirement.')
    correction_id, effect = _correction_in_force(store, memory_id)
    if correction_id is None:
        return (f'{memory_id} is a memory id, not a correction id, and no correction in force changed it; '
                'inspect it with include ["events"] for its history.')
    return (f'{memory_id} is a memory id, not a correction id. Correction {correction_id} {effect}; '
            f'pass correction_id {correction_id} to undo that correction.')


def _correction_in_force(store: Any, memory_id: str) -> tuple[str | None, str]:
    """The correction now in force on a memory: the one retiring it, else the newest that made it a
    replacement. An undone correction is in force on nothing, whatever came after it."""
    record = store.get(memory_id)
    if record is not None and record.closed_by:
        return record.closed_by, 'retired it'
    relationships = store.database.correction_relationships(memory_id, newest=True, limit=64).rows
    return next((row['correction_id'] for row in relationships
                 if row['replacement'] == memory_id and row['correction_id']), None), 'made it the replacement'


def _target_records(
    action: MemoryActionIntent,
    store: Any,
    target_ids: list[str] | None,
    *,
    minimum: int,
) -> tuple[
    tuple[str, ...] | None,
    list[MemoryRecord] | None,
    MemoryActionRefusal | None,
]:
    if not isinstance(target_ids, list) or not all(
        isinstance(item, str) and item.strip() for item in target_ids
    ):
        return None, None, _refuse(
            action,
            "action_preflight.invalid_target",
            "target memory ids must be a non-empty list of strings.",
        )
    # The namespace admits exactly the kinds the record-level rights matrix
    # can ever grant for this action: annotation is legitimate on an imported
    # mirror (it layers Daecore-side metadata without touching source
    # content), while supersede and merge rewrite owned history and stay
    # owned-memory-only. The per-record decision still belongs to
    # correction_rights downstream.
    admitted = (
        OWNED_MEMORY_KINDS | {EvidenceKind.IMPORTED}
        if action is MemoryActionIntent.ANNOTATE
        else OWNED_MEMORY_KINDS
    )
    resolved_ids: list[str] = []
    for index, target_id in enumerate(target_ids):
        try:
            canonical = resolve_record_reference(
                store,
                target_id.strip(),
                expected=admitted,
                operation=action.value,
            )
        except EvidenceIdentityError as exc:
            # The refusal names the public argument, never the text sent.
            field = "id" if action is MemoryActionIntent.ANNOTATE else f"targets[{index}].id"
            return None, None, _refuse(
                action,
                "action_preflight.invalid_target",
                f"{field}: {exc}",
            )
        if canonical in resolved_ids:
            # Two names for one memory would drop one reviewed revision unchecked.
            return None, None, _refuse(
                action,
                "action_preflight.invalid_target",
                f"targets[{index}].id names the same memory as "
                f"targets[{resolved_ids.index(canonical)}].id; name each memory once.",
            )
        resolved_ids.append(canonical)
    distinct = tuple(sorted(resolved_ids))
    if len(distinct) < minimum:
        return None, None, _refuse(
            action,
            "action_preflight.invalid_target_count",
            f"{action.value} requires at least {minimum} distinct target(s).",
        )
    records: list[MemoryRecord] = []
    for target_id in distinct:
        target = store.get(target_id)
        if target is None:
            return None, None, _refuse(
                action,
                "action_preflight.target_missing",
                f"memory record {target_id!r} was not found.",
            )
        records.append(target)
    from daecore.memory.consent import imported_record_is_eligible
    from daecore.memory.records.coordinates import Origin

    consent = None
    if any(target.origin is Origin.IMPORTED for target in records):
        from daecore.memory.consent import consent_state

        consent = consent_state()
    for target in records:
        if not imported_record_is_eligible(target, consent):
            return None, None, _refuse(
                action,
                'action_preflight.source_disconnected',
                f'memory record {target.id!r} belongs to a disconnected source.',
            )
    return distinct, records, None


def _normalized_reason(
    action: MemoryActionIntent,
    correction_reason: str | None,
) -> tuple[str | None, MemoryActionRefusal | None]:
    try:
        return normalize_correction_reason(correction_reason), None
    except ValueError as exc:
        return None, _refuse(action, "action_preflight.invalid_reason", str(exc))


def prepare_memory_action(
    action: MemoryActionIntent | str,
    *,
    store: Any,
    content: str | None = None,
    target_memory_ids: list[str] | None = None,
    correction_reason: str | None = None,
    correction_id: str | None = None,
    author: MemoryAuthor | None = None,
) -> PreparedActionResult:
    """Normalize and cheaply validate one public agent-facing mutation."""

    try:
        intent = MemoryActionIntent(action)
    except (TypeError, ValueError):
        return _refuse(
            None,
            "action_preflight.unknown_action",
            f"unknown agent-facing memory action {action!r}.",
        )

    if intent is MemoryActionIntent.REMEMBER:
        from daecore.memory.records.schema import validate_memory_content

        try:
            normalized_content = validate_memory_content(content)
        except (TypeError, ValueError) as exc:
            return _refuse(
                intent,
                "action_preflight.invalid_content",
                str(exc),
            )
        producer_id = author.producer_id if author is not None else None
        workspace_id = author.workspace_id if author is not None else None
        if not isinstance(producer_id, str) or not producer_id.strip():
            return _refuse(
                intent,
                "action_preflight.invalid_provenance",
                "remember requires a trusted producer identity.",
            )
        if workspace_id is not None and (
            not isinstance(workspace_id, str) or not workspace_id.strip()
        ):
            return _refuse(
                intent,
                "action_preflight.invalid_provenance",
                "remember workspace identity must be a non-empty string or null.",
            )
        return PreparedMemoryAction(
            action=intent,
            content=normalized_content,
            author=replace(author, producer_id=producer_id.strip(),
                           workspace_id=workspace_id.strip() if workspace_id is not None else None),
        )

    if intent is MemoryActionIntent.REVERT:
        if not isinstance(correction_id, str) or not correction_id.strip():
            return _refuse(
                intent,
                "action_preflight.invalid_correction",
                "correction_id must be a non-empty string.",
            )
        try:
            normalized_correction_id = resolve_correction_reference(
                store, correction_id.strip(), operation='correction reversion',
            )
        except UnknownEvidenceReference as exc:
            return _refuse(intent, 'action_preflight.correction_missing', str(exc))
        except EvidenceIdentityError as exc:
            return _refuse(
                intent,
                'action_preflight.invalid_correction',
                _memory_given_as_correction(store, correction_id.strip()) or f'correction_id: {exc}',
            )
        history = store.database.correction_events(normalized_correction_id)
        events = [event for event in history if event.event_type in CORRECTION_HISTORY_TYPES]
        if not events:
            return _refuse(
                intent,
                "action_preflight.correction_missing",
                f"no correction {normalized_correction_id!r} was found.",
            )
        if any(event.event_type == MemoryEventType.CORRECTION_REVERTED for event in history):
            return _refuse(
                intent,
                "action_preflight.correction_inactive",
                f"correction {normalized_correction_id!r} was already reverted.",
            )
        target_ids: list[str] = []
        for event in events:
            metadata = event.metadata or {}
            target_id = metadata.get("target_id")
            if not isinstance(target_id, str) or not isinstance(
                metadata.get("snapshot"), dict
            ):
                return _refuse(
                    intent,
                    "action_preflight.correction_unrecoverable",
                    f"correction {normalized_correction_id!r} lacks a recoverable target snapshot.",
                )
            target = store.get(target_id)
            # A correction is revertible while its effect is still in force:
            # the target is non-current whether it was replaced (successor set)
            # or retired (interval closed with no successor).
            if target is None or target.is_current:
                return _refuse(
                    intent,
                    "action_preflight.correction_inactive",
                    f"correction target {target_id!r} is no longer corrected.",
                )
            target_ids.append(target_id)
        return PreparedMemoryAction(
            action=intent,
            target_memory_ids=tuple(sorted(dict.fromkeys(target_ids))),
            correction_id=normalized_correction_id,
        )

    target_ids, targets, target_refusal = _target_records(
        intent,
        store,
        target_memory_ids,
        minimum=2 if intent is MemoryActionIntent.MERGE else 1,
    )
    if target_refusal is not None:
        return target_refusal
    assert target_ids is not None and targets is not None

    if intent is MemoryActionIntent.ANNOTATE:
        from daecore.memory.records.origin_rights import is_annotate_denied

        target = targets[0]
        if is_annotate_denied(target):
            return _refuse(
                intent,
                "action_preflight.authority_denied",
                f"{target.id!r} is corpus-anchored; annotate the source evidence instead.",
            )
        # A withdrawal carries no text; an addition or edit must.
        normalized_content = None
        if content is not None:
            if not isinstance(content, str) or not content.strip():
                return _refuse(
                    intent,
                    "action_preflight.invalid_content",
                    "annotation content must be a non-empty string.",
                )
            normalized_content = content.strip()
            if len(normalized_content) > ANNOTATION_CONTENT_MAX:
                return _refuse(
                    intent,
                    "action_preflight.invalid_content",
                    f"the note is {len(normalized_content)} characters; a note holds at most "
                    f"{ANNOTATION_CONTENT_MAX}.",
                )
        return PreparedMemoryAction(
            action=intent,
            content=normalized_content,
            target_memory_ids=target_ids,
        )

    from daecore.memory.records.origin_rights import is_source_anchored

    normalized_reason, reason_refusal = _normalized_reason(
        intent, correction_reason
    )
    if reason_refusal is not None:
        return reason_refusal
    assert normalized_reason is not None
    for target in targets:
        if not target.is_current:
            return _refuse(
                intent,
                "action_preflight.target_ineligible",
                f"{target.id!r} is not a current memory revision.",
            )
        if is_source_anchored(target):
            return _refuse(
                intent,
                "action_preflight.authority_denied",
                f"{target.id!r} is source-anchored; edit the source document.",
            )

    normalized_content: str | None = None
    if content is not None:
        if not isinstance(content, str) or not content.strip():
            return _refuse(
                intent,
                "action_preflight.invalid_content",
                f"{intent.value} replacement content must be non-empty when provided.",
            )
        # New text is kept exactly as given, as remember keeps it.
        normalized_content = content
    if intent is MemoryActionIntent.MERGE:
        if normalized_content is None:
            return _refuse(
                intent,
                "action_preflight.invalid_content",
                "merge replacement content must be a non-empty string.",
            )

    return PreparedMemoryAction(
        action=intent,
        content=normalized_content,
        target_memory_ids=target_ids,
        correction_reason=normalized_reason,
    )


__all__ = [
    "MemoryActionIntent",
    "MemoryActionRefusal",
    "PreparedMemoryAction",
    "prepare_memory_action",
]
