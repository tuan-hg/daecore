"""Owned-memory remember tool.

Patchable parent-module helpers are resolved through the module at call time
so patch.object(server, ...) in tests works. The @mcp.tool() decorator fires
at import time using the `mcp` instance created early in daecore.server.
"""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from mcp.server.mcpserver import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.attribution import memory_producer_id
from daecore.server.packets import (
    ClassificationState,
    LifecycleSummary,
    RememberPacket,
    remember_packet,
    tool_result,
)
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from daecore.memory.remember import RememberWriteResult


def _workspace_attribution_label(workspace_id: str | None) -> str:
    """Human label for a write's origin-workspace attribution.

    Attribution degrades VISIBLY: an unresolvable request cwd yields an
    explicit "unattributed" label rather than an invented identity.
    """
    if workspace_id is None:
        return (
            'unattributed — the request cwd is not a registered workspace '
            '(run `daecore absorb .` from that directory to attribute future writes)'
        )
    try:
        from daecore.workspace.registry import load_registry

        entry = load_registry().get(workspace_id)
        if entry is not None:
            return f'{entry.display_name} ({workspace_id})'
    except Exception:  # noqa: BLE001 — labeling only; the stamp already happened
        pass
    return workspace_id


def _lifecycle_summary(record, *, now=None) -> LifecycleSummary:
    """The record's derived lifecycle state, once, for the text and the packet."""
    from daecore.time_utils import utc_now

    at = now or utc_now()
    tier = record.effective_tier(at)
    attention = record.attention_state(at)
    if tier is None or attention is None:
        return {'mirrored': True, 'tier': None, 'tier_mode': None, 'attention': None, 'dormant_at': None,
                'auto_long_until': None}
    return {
        'mirrored': False, 'tier': tier.value, 'tier_mode': record.tier_mode.value, 'attention': attention.value,
        'dormant_at': record.dormant_at.isoformat() if record.dormant_at is not None else None,
        'auto_long_until': record.auto_long_until.isoformat() if record.auto_long_until is not None else None,
    }


def _lifecycle_line(summary: LifecycleSummary) -> str:
    """One compact line of the derived lifecycle state."""
    if summary['mirrored']:
        return 'lifecycle: mirrored record — the external source owns it'
    parts = [
        f"tier: {summary['tier']} ({summary['tier_mode']})",
        f"attention: {summary['attention']}",
    ]
    if summary['dormant_at'] is not None:
        parts.append(f"dormant after: {summary['dormant_at']}")
    if summary['auto_long_until'] is not None:
        parts.append(f"auto-long until: {summary['auto_long_until']}")
    return 'lifecycle: ' + ' | '.join(parts)


def _classification_state(record) -> ClassificationState:
    """Whether the stored revision carries a complete current facet stamp.

    An incomplete readable write invalidates the classifier anchor in the
    same store transaction, so the exact journal-bound recovery is owed.
    """
    from daecore.memory.schema import has_complete_facet_stamp

    stamped = has_complete_facet_stamp(
        record.content_types,
        record.facet_posteriors,
        record.classifier_version,
        record.tau_version,
    )
    return {'stamped': bool(stamped), 'classifier_version': record.classifier_version,
            'tau_version': record.tau_version, 'recovery': None if stamped else 'daecore memory reclassify'}


def _format_remember_success_body(
    result: RememberWriteResult,
    *,
    durable_outbox: bool,
) -> str:
    from daecore.memory.remember import RememberDisposition

    payload = result.as_payload()
    stored_record = result.record
    durability = (
        'canonical store + projection outbox committed (FULL)'
        if durable_outbox
        else 'canonical store committed (live projection queued in-process)'
    )
    lines = [
        f"Stored `{payload['memory_id']}`",
        f"disposition: {payload['disposition']}",
        f"facets: {', '.join(stored_record.content_types) or 'observation'}",
        _lifecycle_line(_lifecycle_summary(stored_record)),
        f'durability: {durability}',
        f"workspace: {_workspace_attribution_label(result.workspace_id)}",
        f"source: {result.origin_subtype or 'unknown'}",
    ]
    if result.disposition is RememberDisposition.NEAR_DUPLICATE:
        lines.append(
            f"near duplicate: the existing text of `{payload['memory_id']}` was "
            'kept and your wording was saved as an alternate phrasing; if your '
            'text corrects or extends it, call supersede_memory with that id '
            'and the new content instead'
        )
    # A complete stamp is the normal case and needs no per-write commentary.
    classification = _classification_state(stored_record)
    if not classification['stamped']:
        lines.extend((
            'classification: unavailable; no current facet stamp',
            f"operator recovery: {classification['recovery']}",
        ))
    return '\n'.join(lines)


def _remember_failed(code: str, text: str, *, started: float, retryable: bool = False, content_chars: int = 0):
    """A refusal or failure: the readable text unchanged, ``isError`` set."""
    message = text.split(': ', 1)[1] if text.startswith(('ERROR: ', 'REFUSED ')) else text
    return tool_result(text, remember_packet(
        outcome='refused' if text.startswith('REFUSED') else 'error', ok=False, code=code, error=message,
        retryable=retryable, duration_ms=(time.perf_counter() - started) * 1000, content_chars=content_chars,
    ))


@mcp.tool()
@mcp_tool_guard('remember')
def remember(
    content: str,
    ctx: Context | None = None,
) -> RememberPacket:
    """Save a settled decision or verified finding that future work would reuse.

    Use when the point is settled during work: what is true or decided, why,
    and any condition that limits it. Skip transient progress, guesses, repeated
    context, and session summaries. No compulsory recall is needed before a
    write; the server checks duplicates. If known memory needs changing, use
    annotate_memory for added context, supersede_memory for a wrong core claim,
    or merge_memories for actual duplicates instead of writing a contradiction.

    Free-form prose is sufficient; the server classifies it and manages its
    lifecycle. Do not add type tags or make calls to increase usage credit.
    Dormant memory stays searchable. Only the user's terminal `daecore forget`
    command erases owned memory; no MCP tool performs erasure.

    **Workspace attribution:** the server stamps the record's origin
    workspace from the request's working directory, resolved against the
    workspace registry. A cwd outside every registered workspace stores the
    memory unattributed — visibly, never under an invented identity.
    Attribution is provenance only; it never ranks the memory or hides it
    from other workspaces.

    **Shape:** lead with the claim, then its reason; add a date only when the
    decision predates the write. One decision or finding per call: a bundle
    of several can only be corrected whole. Recall preserves selected passages
    and marks any rare budget truncation. No session narrative, plan-phase codes, or session identifiers;
    those describe the work, not what a future session must know. Store when
    the point is settled, in the same turn; a write deferred to wrap-up is the
    one that never happens.

    Args:
        content: the memory body — coherent free-form prose in the shape
            above.

    Returns: the authoritative created, reaffirmed, or near-duplicate
    disposition, full memory reference, provenance, lifecycle summary, and a
    length note when the body exceeds what recall delivers whole.
    """
    import daecore.server as _s
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.remember import RememberWriteResult
    from daecore.memory.store import MemoryStoreWriteError

    started = time.perf_counter()
    content_chars = len(content) if isinstance(content, str) else 0
    agent_runtime, _agent_session = _s._extract_agent_attribution(ctx)
    # Write provenance comes from the SAME per-request working directory the
    # transport stamps for recall. The daemon is a singleton serving concurrent
    # sessions from different checkouts; anything resolved outside this request
    # -- at drain time, or from a shared pointer -- attributes the write to
    # whichever session happened to run last. A request whose directory names
    # no registered workspace stores the memory unattributed, visibly.
    _request_cwd = _s._extract_request_cwd(ctx)
    _scope = _s._resolve_request_workspace(cwd=_request_cwd)
    resolved_workspace_id = _scope.workspace_id if _scope.resolved else None

    store = _s._get_memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.REMEMBER,
        store=store,
        content=content,
        workspace_id=resolved_workspace_id,
        producer_id=memory_producer_id(agent_runtime),
    )
    from daecore.memory.access_lock import StoreAccessBusyError
    if isinstance(prepared, MemoryActionRefusal):
        return _remember_failed(prepared.code, prepared.as_text(), started=started, content_chars=content_chars)
    assert prepared.content is not None
    content_chars = len(prepared.content)

    try:
        outcome = store.remember(
            prepared.content,
            workspace_id=prepared.workspace_id,
            producer_id=prepared.producer_id,
        )
        if not isinstance(outcome, RememberWriteResult):
            raise TypeError("remember engine did not return a typed result")
    except (MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        return _remember_failed('write_not_persisted', f"ERROR: memory write was not persisted: {e}",
                                started=started, retryable=isinstance(e, StoreAccessBusyError),
                                content_chars=content_chars)
    except (TypeError, ValueError) as e:
        return _remember_failed('invalid_request', f"ERROR: {e}", started=started, content_chars=content_chars)

    try:
        wakeup_deferred = _s._notify_projection_drainer() is False
    except Exception:  # noqa: BLE001 -- patched/older host boundary
        wakeup_deferred = True
    if wakeup_deferred:
        from dataclasses import replace

        outcome = replace(
            outcome,
            warnings=(*outcome.warnings, 'projection_wakeup_deferred'),
        )

    body = _format_remember_success_body(
        outcome,
        durable_outbox=True,
    )
    if outcome.warnings:
        body += f"\nwarnings: {', '.join(outcome.warnings)}"
    stored = outcome.record
    packet = remember_packet(
        outcome=outcome.disposition.value, duration_ms=(time.perf_counter() - started) * 1000,
        memory_id=stored.id, disposition=outcome.disposition.value, committed=True,
        workspace_id=outcome.workspace_id, origin_subtype=outcome.origin_subtype,
        facets=list(stored.content_types) or ['observation'], lifecycle=_lifecycle_summary(stored),
        classification=_classification_state(stored), content_chars=content_chars, warnings=outcome.warnings,
    )
    return tool_result(_s._wrap_with_banner(
        'remember',
        body,
        hits=1,
        ms=None,
        count_label=('memory', 'memories'),
    ), packet)
