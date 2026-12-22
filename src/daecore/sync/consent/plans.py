"""Plan a connect or disconnect for review, and prove that the reviewed plan still holds."""
from __future__ import annotations

from typing import Any

from daecore.memory.consent import LIFECYCLE_DISCONNECTED, SourceConsentError
from daecore.sync.consent.contracts import ConnectPlan, DisconnectPlan, fingerprint
from daecore.sync.consent.resolve import read_live, resolve_source


def plan_connect(source_ref: str) -> ConnectPlan:
    """Resolve exactly one displayed source_ref for later consent."""
    plan, _sources = _build_connect_plan(source_ref)
    return plan


def _build_connect_plan(source_ref: str) -> tuple[ConnectPlan, list[Any]]:
    resolved = resolve_source(source_ref, connecting=True)
    already_current = resolved.current
    sources: list[Any] = []
    if not already_current:
        resolved, sources = read_live(resolved)
    plan = ConnectPlan(
        source_ref=resolved.source_ref,
        source_id=resolved.source_id,
        consent_key=resolved.consent_key,
        kind=resolved.kind,
        paths=resolved.paths,
        segments=resolved.segments,
        workspace_id=resolved.workspace_id,
        display_attribution=resolved.display,
        already_current=already_current,
        mirror_path=resolved.mirror_path,
        consent_revision=resolved.consent_revision,
        fingerprint=fingerprint(
            'connect',
            resolved.source_ref,
            resolved.source_id,
            resolved.paths,
            resolved.segments,
            resolved.file_count,
            resolved.scan_complete,
            resolved.lifecycle,
            resolved.consent_revision,
        ),
        file_count=resolved.file_count,
        scan_complete=resolved.scan_complete,
    )
    return plan, sources


def plan_disconnect(source_ref: str) -> DisconnectPlan:
    """Resolve a persisted native identity even when the origin is missing."""
    resolved = resolve_source(source_ref, connecting=False)
    return DisconnectPlan(
        source_ref=resolved.source_ref,
        source_id=resolved.source_id,
        consent_key=resolved.consent_key,
        kind=resolved.kind,
        paths=resolved.paths,
        segments=resolved.segments,
        workspace_id=resolved.workspace_id,
        display_attribution=resolved.display,
        already_disconnected=resolved.lifecycle == LIFECYCLE_DISCONNECTED and not resolved.record_ids,
        mirror_path=resolved.mirror_path,
        consent_revision=resolved.consent_revision,
        fingerprint=fingerprint(
            'disconnect',
            resolved.source_ref,
            resolved.source_id,
            resolved.paths,
            resolved.segments,
            resolved.record_ids,
            resolved.lifecycle,
            resolved.consent_revision,
        ),
        record_ids=resolved.record_ids,
    )


def revalidate_connect(plan: ConnectPlan) -> tuple[ConnectPlan, list[Any]]:
    current, sources = _build_connect_plan(plan.source_ref)
    _require_same(plan, current)
    return current, sources


def revalidate_disconnect(plan: DisconnectPlan) -> DisconnectPlan:
    current = plan_disconnect(plan.source_ref)
    _require_same(plan, current)
    return current


def _require_same(plan: ConnectPlan | DisconnectPlan, current: ConnectPlan | DisconnectPlan) -> None:
    if current.fingerprint != plan.fingerprint:
        raise changed_since_review(plan.source_ref)


def changed_since_review(source_ref: str) -> SourceConsentError:
    return SourceConsentError(
        f'source {source_ref} changed after the plan was displayed; rerun the command'
    )
