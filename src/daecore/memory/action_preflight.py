"""Shared preparation for agent-facing memory mutation actions.

Public MCP adapters use this module to normalize one request and reject cheap,
deterministic failures before a correction replacement is minted.  The prepared
values are the values the adapter commits.  Authoritative checks of each target
and its current state still run against the fresh record map inside the
correction-store lock.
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
    EvidenceKindMismatch,
    UnknownEvidenceReference,
)
from daecore.memory.correction_blockers import effect_blockers
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import (
    ANNOTATION_CONTENT_MAX,
    normalize_correction_reason,
)
from daecore.memory.records.schema import MemoryRecord
from daecore.memory.reference import resolve_correction_reference, resolve_record_reference


class MemoryActionIntent(str, Enum):
    REMEMBER = "remember"
    ANNOTATE = "annotate_memory"
    SUPERSEDE = "correct_memory"
    MERGE = "correct_memory merge"
    REVERT = "revert_correction"


@dataclass(frozen=True)
class RevertMemoryHint:
    """The latest change to a saved memory named in place of a correction."""

    memory_id: str
    correction_id: str | None = None
    effect: str | None = None
    readopted_id: str | None = None

    def agent_message(self) -> str:
        if self.readopted_id:
            return (f'{self.memory_id} is a memory id. The latest change involving it deliberately readopted '
                    f'{self.readopted_id}. Readoption is not a correction to undo; '
                    'use correct_memory to record a new change or retirement.')
        if self.correction_id:
            return (f'{self.memory_id} is a memory id, not a correction id. Correction {self.correction_id} {self.effect}; '
                    f'pass correction_id {self.correction_id} to undo that correction.')
        return (f'{self.memory_id} is a memory id, not a correction id, and no correction in force changed it; '
                'inspect it with include ["events"] for its history.')


@dataclass(frozen=True)
class MemoryActionRefusal:
    """Stable public refusal without pretending to be a commit capability.

    ``code`` is the cause's public code, the same in every tool. A retired target's
    refusal carries ``retirement``: how it was retired and what replaced it.
    """

    action: MemoryActionIntent | None
    code: str
    message: str
    retirement: dict | None = None
    # The request argument an invalid_request is about.
    field: str | None = None
    reference_error: EvidenceIdentityError | None = None
    memory_hint: RevertMemoryHint | None = None

    def as_text(self) -> str:
        return f"REFUSED [{self.code}]: {self.message}"


@dataclass(frozen=True)
class PreparedMemoryAction:
    """Normalized values an MCP adapter must pass to the mutation owner."""

    action: MemoryActionIntent
    content: str | None = None
    target_memory_ids: tuple[str, ...] = ()
    # The records a correction's targets name, as this check read them.
    targets: tuple[MemoryRecord, ...] = ()
    correction_reason: str | None = None
    correction_id: str | None = None
    author: MemoryAuthor | None = None


PreparedActionResult = PreparedMemoryAction | MemoryActionRefusal


def _refuse(
    action: MemoryActionIntent | None,
    code: str,
    message: str,
    *,
    field: str | None = None,
) -> MemoryActionRefusal:
    return MemoryActionRefusal(action=action, code=code, message=message, field=field)


def _retired(action: MemoryActionIntent, store: Any, target: MemoryRecord) -> MemoryActionRefusal:
    """The refusal for a retired target, saying how it was retired and where it went."""
    from daecore.memory.correction_state import review_retirement

    retirement = review_retirement(store.database, target.id).facts
    replacement = retirement.get('current_id')
    message = f'{target.id!r} is retired' + (f'; its current replacement is {replacement}.' if replacement else '.')
    return MemoryActionRefusal(action=action, code='target_retired', message=message, retirement=retirement)


def _memory_given_as_correction(store: Any, error: EvidenceIdentityError) -> RevertMemoryHint | None:
    """For a memory id passed where a correction id belongs, the correction to undo instead."""
    if not isinstance(error, EvidenceKindMismatch) or error.reference.kind is not EvidenceKind.MEMORY:
        return None
    parsed = error.reference
    try:
        memory_id = parsed.text if parsed.is_canonical else resolve_record_reference(
            store, parsed.text, expected=EvidenceKind.MEMORY, operation='correction reversion')
    except EvidenceIdentityError:
        return None
    latest = store.database.latest_transition_for_record(memory_id)
    if latest is not None and latest.kind == 'readopted':
        return RevertMemoryHint(memory_id, readopted_id=latest.memory_id)
    correction_id, effect = _correction_in_force(store, memory_id)
    return RevertMemoryHint(memory_id, correction_id, effect)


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
            "invalid_request",
            "target memory ids must be a non-empty list of strings.",
            field="id" if action is MemoryActionIntent.ANNOTATE else "targets",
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
            return None, None, MemoryActionRefusal(action, exc.code, f"{field}: {exc}", reference_error=exc)
        if canonical in resolved_ids:
            # Two names for one memory would drop one reviewed revision unchecked.
            return None, None, _refuse(
                action,
                "invalid_request",
                f"targets[{index}].id names the same memory as "
                f"targets[{resolved_ids.index(canonical)}].id; name each memory once.",
                field=f"targets[{index}].id",
            )
        resolved_ids.append(canonical)
    distinct = tuple(sorted(resolved_ids))
    if len(distinct) < minimum:
        return None, None, _refuse(
            action,
            "invalid_request",
            f"{action.value} requires at least {minimum} distinct target(s).",
            field="targets",
        )
    records: list[MemoryRecord] = []
    for target_id in distinct:
        target = store.get(target_id)
        if target is None:
            return None, None, _refuse(
                action,
                "not_found",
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
                'source_disconnected',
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
        return None, _refuse(action, "invalid_request", str(exc), field="correction_reason")


def prepare_memory_action(
    action: MemoryActionIntent,
    *,
    store: Any,
    content: str | None = None,
    target_memory_ids: list[str] | None = None,
    correction_reason: str | None = None,
    correction_id: str | None = None,
    author: MemoryAuthor | None = None,
) -> PreparedActionResult:
    """Normalize and cheaply validate one public agent-facing mutation."""

    # The action comes from Daecore's own code, never from a request: an unknown one is a defect.
    intent = MemoryActionIntent(action)

    if intent is MemoryActionIntent.REMEMBER:
        from daecore.memory.records.schema import validate_new_memory_text

        try:
            normalized_content = validate_new_memory_text(
                content, config=store.authority_config,
                held=lambda key: store.database.get_record(key) is not None)
        except (TypeError, ValueError) as exc:
            return _refuse(intent, "invalid_request", str(exc), field="content")
        producer_id = author.producer_id if author is not None else None
        workspace_id = author.workspace_id if author is not None else None
        if not isinstance(producer_id, str) or not producer_id.strip():
            return _refuse(intent, "invalid_provenance", "remember requires a trusted producer identity.")
        if workspace_id is not None and (
            not isinstance(workspace_id, str) or not workspace_id.strip()
        ):
            return _refuse(intent, "invalid_provenance",
                           "remember workspace identity must be a non-empty string or null.")
        return PreparedMemoryAction(
            action=intent,
            content=normalized_content,
            author=replace(author, producer_id=producer_id.strip(),
                           workspace_id=workspace_id.strip() if workspace_id is not None else None),
        )

    if intent is MemoryActionIntent.REVERT:
        if not isinstance(correction_id, str) or not correction_id.strip():
            return _refuse(intent, "invalid_request", "correction_id must be a non-empty string.", field="correction_id")
        try:
            normalized_correction_id = resolve_correction_reference(
                store, correction_id.strip(), operation='correction reversion',
            )
        except UnknownEvidenceReference as exc:
            return MemoryActionRefusal(intent, exc.code, str(exc), reference_error=exc)
        except EvidenceIdentityError as exc:
            hint = _memory_given_as_correction(store, exc)
            return MemoryActionRefusal(intent, exc.code, hint.agent_message() if hint else f'correction_id: {exc}',
                                       reference_error=exc, memory_hint=hint)
        history = store.database.correction_history(normalized_correction_id)
        # What a read can already tell is refused here; the undo proves the rest under its lock.
        blockers = effect_blockers(history, normalized_correction_id, get_record=store.get)
        if blockers:
            return _refuse(intent, blockers[0].code, blockers[0].message)
        entries = history.applied()
        if not entries:
            return _refuse(intent, "not_found", f"no correction {normalized_correction_id!r} was found.")
        # Every entry names its target here: one that did not was refused above as unrecoverable.
        return PreparedMemoryAction(
            action=intent,
            target_memory_ids=tuple(sorted({entry.target_id for entry in entries})),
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
            return _refuse(intent, "authority_denied",
                           f"{target.id!r} is a source passage: it changes, and takes notes, only at its source.")
        # A withdrawal carries no text; an addition or edit must.
        normalized_content = None
        if content is not None:
            if not isinstance(content, str) or not content.strip():
                return _refuse(intent, "invalid_request", "annotation content must be a non-empty string.",
                               field="content")
            normalized_content = content.strip()
            if len(normalized_content) > ANNOTATION_CONTENT_MAX:
                return _refuse(intent, "invalid_request",
                               f"the note is {len(normalized_content)} characters; a note holds at most "
                               f"{ANNOTATION_CONTENT_MAX}.", field="content")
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
            return _retired(intent, store, target)
        if is_source_anchored(target):
            return _refuse(intent, "authority_denied", f"{target.id!r} is read from its source document; edit it there.")

    # The correction's own checks own its shape and new text.
    return PreparedMemoryAction(
        action=intent,
        target_memory_ids=target_ids,
        targets=tuple(targets),
        correction_reason=normalized_reason,
    )


__all__ = [
    "MemoryActionIntent",
    "MemoryActionRefusal",
    "PreparedMemoryAction",
    "prepare_memory_action",
]
