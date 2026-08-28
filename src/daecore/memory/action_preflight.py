"""Shared preparation for agent-facing memory lifecycle actions.

Public MCP adapters use this module to normalize one request and reject cheap,
deterministic failures before a correction replacement is minted.  The prepared
values are the values the adapter commits.  Authoritative target and lifecycle
checks still run against the fresh record map inside the correction-store lock.
Operator maintenance commands do not use this adapter layer.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from daecore.evidence_identity import (
    OWNED_MEMORY_KINDS,
    AmbiguousEvidenceReference,
    EvidenceIdentityError,
    EvidenceKind,
    UnknownEvidenceReference,
    parse_lookup,
    require_canonical_kind,
)
from daecore.memory.reference import resolve_record_reference
from daecore.memory.schema import MemoryRecord

EvidenceRefResolver = Callable[[str], str | None]
_MAX_EVIDENCE_REFS = 32
_MAX_EVIDENCE_REF_BYTES = 512
_MAX_REASON_CHARS = 256
_MAX_ANNOTATION_CHARS = 512


class MemoryActionIntent(str, Enum):
    REMEMBER = "remember"
    ANNOTATE = "annotate_memory"
    SUPERSEDE = "supersede_memory"
    MERGE = "merge_memories"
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
    annotation_class: str | None = None
    correction_reason: str | None = None
    evidence_refs: tuple[str, ...] = ()
    correction_id: str | None = None
    remember_options: tuple[tuple[str, object], ...] = ()

    def remember_kwargs(self) -> dict[str, object]:
        return dict(self.remember_options)


class MemoryActionValidationError(ValueError):
    """A prepared action cannot be committed against current evidence."""


PreparedActionResult = PreparedMemoryAction | MemoryActionRefusal


def _refuse(
    action: MemoryActionIntent | None,
    code: str,
    message: str,
) -> MemoryActionRefusal:
    return MemoryActionRefusal(action=action, code=code, message=message)


def _normalize_remember_options(
    remember_kwargs: Mapping[str, Any] | None,
) -> tuple[tuple[str, object], ...]:
    options: list[tuple[str, object]] = []
    for raw_key, raw_value in sorted(dict(remember_kwargs or {}).items()):
        key = str(raw_key)
        value: object = raw_value
        if not isinstance(value, str | int | float | bool | Enum | type(None)):
            raise TypeError(
                f"remember option {key!r} must be an immutable scalar or enum"
            )
        options.append((key, value))
    return tuple(options)


def _normalize_evidence_refs(
    evidence_refs: list[str] | None,
) -> tuple[tuple[str, ...] | None, MemoryActionRefusal | None]:
    if evidence_refs is None:
        return (), None
    if not isinstance(evidence_refs, list):
        return None, _refuse(
            None,
            "action_preflight.invalid_evidence_refs",
            "evidence_refs must be a list of non-empty evidence ids.",
        )
    refs: list[str] = []
    for ref in evidence_refs:
        if not isinstance(ref, str) or not ref.strip():
            return None, _refuse(
                None,
                "action_preflight.invalid_evidence_refs",
                "evidence_refs must contain only non-empty strings.",
            )
        normalized = ref.strip()
        if len(normalized.encode("utf-8")) > _MAX_EVIDENCE_REF_BYTES:
            return None, _refuse(
                None,
                "action_preflight.invalid_evidence_refs",
                f"evidence ref exceeds {_MAX_EVIDENCE_REF_BYTES} UTF-8 bytes.",
            )
        if normalized not in refs:
            refs.append(normalized)
    if len(refs) > _MAX_EVIDENCE_REFS:
        return None, _refuse(
            None,
            "action_preflight.invalid_evidence_refs",
            f"evidence_refs exceeds the {_MAX_EVIDENCE_REFS}-reference limit.",
        )
    return tuple(refs), None


def _resolve_evidence(
    records: Mapping[str, MemoryRecord] | None,
    ref: str,
    evidence_ref_resolver: EvidenceRefResolver | None,
    *,
    store: Any | None = None,
) -> str | None:
    parsed = parse_lookup(ref)
    if parsed.kind in {EvidenceKind.MEMORY, EvidenceKind.IMPORTED}:
        try:
            if records is not None:
                canonical = require_canonical_kind(
                    ref,
                    parsed.kind,
                    operation='durable correction evidence',
                ).text
                return canonical if records.get(canonical) is not None else None
            canonical = resolve_record_reference(
                store,
                ref,
                expected=parsed.kind,
                operation='durable correction evidence',
            )
            return canonical if store.get(canonical) is not None else None
        except UnknownEvidenceReference:
            return None
    if parsed.kind is not EvidenceKind.CORPUS or evidence_ref_resolver is None:
        return None
    try:
        resolved = evidence_ref_resolver(ref)
        if resolved is None:
            return None
        return require_canonical_kind(
            resolved,
            EvidenceKind.CORPUS,
            operation='durable correction evidence',
        ).text
    except UnknownEvidenceReference:
        return None


def _check_evidence(
    action: MemoryActionIntent,
    store: Any,
    evidence_refs: list[str] | None,
    evidence_ref_resolver: EvidenceRefResolver | None,
) -> tuple[tuple[str, ...] | None, MemoryActionRefusal | None]:
    refs, refusal = _normalize_evidence_refs(evidence_refs)
    if refusal is not None:
        return None, MemoryActionRefusal(action, refusal.code, refusal.message)
    assert refs is not None
    canonical: list[str] = []
    for ref in refs:
        try:
            resolved = _resolve_evidence(
                None, ref, evidence_ref_resolver, store=store
            )
        except AmbiguousEvidenceReference as exc:
            return None, _refuse(
                action,
                'action_preflight.ambiguous_evidence_ref',
                str(exc),
            )
        except EvidenceIdentityError as exc:
            return None, _refuse(
                action,
                'action_preflight.invalid_evidence_refs',
                str(exc),
            )
        except Exception as exc:  # noqa: BLE001 - preserve a typed refusal boundary
            return None, _refuse(
                action,
                'action_preflight.evidence_lookup_failed',
                'evidence lookup could not be completed; retry after the '
                f'store or index is available ({type(exc).__name__}: {exc})',
            )
        if resolved is None:
            return None, _refuse(
                action,
                "action_preflight.evidence_unavailable",
                "evidence ref is not accessible in the current store/generation: "
                f"{ref!r}",
            )
        if resolved not in canonical:
            canonical.append(resolved)
    return tuple(canonical), None


def ensure_evidence_refs_available(
    records: Mapping[str, MemoryRecord],
    evidence_refs: tuple[str, ...] | list[str] | None,
    evidence_ref_resolver: EvidenceRefResolver | None,
) -> None:
    """Recheck prepared refs against the fresh commit snapshot."""

    for ref in evidence_refs or ():
        try:
            resolved = _resolve_evidence(records, ref, evidence_ref_resolver)
        except Exception as exc:  # noqa: BLE001 - commit boundary must stay domain-typed
            raise MemoryActionValidationError(
                f"prepared evidence could not be rechecked: {ref!r}: {exc}"
            ) from exc
        if resolved != ref:
            raise MemoryActionValidationError(
                f"prepared evidence became unavailable before commit: {ref!r}"
            )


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
    for target_id in target_ids:
        try:
            canonical = resolve_record_reference(
                store,
                target_id.strip(),
                expected=admitted,
                operation=action.value,
            )
        except EvidenceIdentityError as exc:
            return None, None, _refuse(
                action,
                "action_preflight.invalid_target",
                str(exc),
            )
        if canonical not in resolved_ids:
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
    return distinct, records, None


def _normalized_reason(
    action: MemoryActionIntent,
    correction_reason: str | None,
) -> tuple[str | None, MemoryActionRefusal | None]:
    if not isinstance(correction_reason, str) or not correction_reason.strip():
        return None, _refuse(
            action,
            "action_preflight.invalid_reason",
            "correction_reason must be a non-empty string.",
        )
    normalized = correction_reason.strip()
    if len(normalized) > _MAX_REASON_CHARS:
        return None, _refuse(
            action,
            "action_preflight.invalid_reason",
            f"correction_reason exceeds {_MAX_REASON_CHARS} characters.",
        )
    return normalized, None


def prepare_memory_action(
    action: MemoryActionIntent | str,
    *,
    store: Any,
    content: str | None = None,
    target_memory_ids: list[str] | None = None,
    annotation_class: str | None = None,
    correction_reason: str | None = None,
    evidence_refs: list[str] | None = None,
    correction_id: str | None = None,
    evidence_ref_resolver: EvidenceRefResolver | None = None,
    remember_kwargs: Mapping[str, Any] | None = None,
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
        if not isinstance(content, str) or not content.strip():
            return _refuse(
                intent,
                "action_preflight.invalid_content",
                "remember content must be a non-empty string.",
            )
        try:
            options = _normalize_remember_options(remember_kwargs)
        except TypeError as exc:
            return _refuse(
                intent,
                "action_preflight.invalid_options",
                str(exc),
            )
        return PreparedMemoryAction(
            action=intent,
            content=content,
            remember_options=options,
        )

    if intent is MemoryActionIntent.REVERT:
        if not isinstance(correction_id, str) or not correction_id.strip():
            return _refuse(
                intent,
                "action_preflight.invalid_correction",
                "correction_id must be a non-empty string.",
            )
        try:
            normalized_correction_id = require_canonical_kind(
                correction_id.strip(),
                EvidenceKind.CORRECTION,
                operation='correction reversion',
            ).text
        except EvidenceIdentityError as exc:
            return _refuse(
                intent,
                'action_preflight.invalid_correction',
                str(exc),
            )
        from daecore.memory.correction import (
            _already_reverted,
            _find_supersession_events,
        )

        events = _find_supersession_events(store, normalized_correction_id)
        if not events:
            return _refuse(
                intent,
                "action_preflight.correction_missing",
                f"no supersession found for correction {normalized_correction_id!r}.",
            )
        if _already_reverted(store, normalized_correction_id):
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

    refs, evidence_refusal = _check_evidence(
        intent,
        store,
        evidence_refs,
        evidence_ref_resolver,
    )
    if evidence_refusal is not None:
        return evidence_refusal
    assert refs is not None

    if intent is MemoryActionIntent.ANNOTATE:
        from daecore.memory.correction import ANNOTATION_CLASSES, is_annotate_denied

        target = targets[0]
        if is_annotate_denied(target):
            return _refuse(
                intent,
                "action_preflight.authority_denied",
                f"{target.id!r} is corpus-anchored; annotate the source evidence instead.",
            )
        if annotation_class not in ANNOTATION_CLASSES:
            return _refuse(
                intent,
                "action_preflight.invalid_annotation_class",
                f"annotation_class must be one of {sorted(ANNOTATION_CLASSES)}.",
            )
        if not isinstance(content, str) or not content.strip():
            return _refuse(
                intent,
                "action_preflight.invalid_content",
                "annotation content must be a non-empty string.",
            )
        normalized_content = content.strip()
        if len(normalized_content) > _MAX_ANNOTATION_CHARS:
            return _refuse(
                intent,
                "action_preflight.invalid_content",
                f"annotation content exceeds {_MAX_ANNOTATION_CHARS} characters.",
            )
        return PreparedMemoryAction(
            action=intent,
            content=normalized_content,
            target_memory_ids=target_ids,
            annotation_class=annotation_class,
            evidence_refs=refs,
        )

    from daecore.memory.correction import is_source_anchored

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
        normalized_content = content.strip()
    if intent is MemoryActionIntent.MERGE:
        attributed = {
            target.workspace_id
            for target in targets
            if target.workspace_id is not None
        }
        if len(attributed) > 1:
            return _refuse(
                intent,
                "action_preflight.workspace_mismatch",
                "merge targets have different workspace attributions.",
            )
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
        evidence_refs=refs,
    )


__all__ = [
    "MemoryActionIntent",
    "MemoryActionRefusal",
    "MemoryActionValidationError",
    "PreparedMemoryAction",
    "ensure_evidence_refs_available",
    "prepare_memory_action",
]
