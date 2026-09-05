"""Owned-memory remember tool.

Patchable parent-module helpers are resolved through the module at call time
so patch.object(server, ...) in tests works. The @mcp.tool() decorator fires
at import time using the `mcp` instance created early in daecore.server.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from mcp.server.mcpserver import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.attribution import memory_producer_id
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


def _lifecycle_line(record, *, now=None) -> str:
    """One compact line of the record's derived lifecycle state."""
    from daecore.time_utils import utc_now

    at = now or utc_now()
    tier = record.effective_tier(at)
    attention = record.attention_state(at)
    if tier is None or attention is None:
        return 'lifecycle: mirrored record — the external source owns it'
    parts = [
        f'tier: {tier.value} ({record.tier_mode.value})',
        f'attention: {attention.value}',
    ]
    if record.dormant_at is not None:
        parts.append(f'dormant after: {record.dormant_at.isoformat()}')
    if record.auto_long_until is not None:
        parts.append(f'auto-long until: {record.auto_long_until.isoformat()}')
    return 'lifecycle: ' + ' | '.join(parts)


def _format_remember_success_body(
    result: RememberWriteResult,
    *,
    durable_outbox: bool,
) -> str:
    from daecore.memory.remember import RememberDisposition
    from daecore.memory.schema import has_complete_facet_stamp
    from daecore.retrieval.context_composer import MEMORY_EXCERPT_LADDER_CHARS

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
        _lifecycle_line(stored_record),
        f'durability: {durability}',
        f"workspace: {_workspace_attribution_label(result.workspace_id)}",
        f"source: {result.origin_subtype or 'unknown'}",
    ]
    # The two shape signals a writer can act on. A near duplicate kept the
    # existing body, so the caller learns that its wording is an alternate
    # phrasing and where a real correction goes; a body longer than recall
    # delivers whole is told so at the one moment splitting is still cheap.
    whole = MEMORY_EXCERPT_LADDER_CHARS[0]
    if result.disposition is RememberDisposition.NEAR_DUPLICATE:
        lines.append(
            f"near duplicate: the existing text of `{payload['memory_id']}` was "
            'kept and your wording was saved as an alternate phrasing; if your '
            'text corrects or extends it, call supersede_memory with that id '
            'and the new content instead'
        )
    elif len(stored_record.content) > whole:
        lines.append(
            f'length: {len(stored_record.content):,} characters; recall shows '
            f'the first {whole:,}, so split distinct insights into separate '
            'entries to have each delivered whole'
        )

    # A complete stamp is the normal case and needs no per-write commentary.
    # An incomplete readable write invalidates the classifier anchor in the
    # same store transaction, so the exact journal-bound recovery is owed.
    if not has_complete_facet_stamp(
        stored_record.content_types,
        stored_record.facet_posteriors,
        stored_record.classifier_version,
        stored_record.tau_version,
    ):
        lines.extend((
            'classification: unavailable; no current facet stamp',
            'operator recovery: daecore memory reclassify',
        ))
    return '\n'.join(lines)


@mcp.tool()
@mcp_tool_guard('remember')
def remember(
    content: str,
    ctx: Context | None = None,
) -> str:
    """Write, store, save, or remember durable agent memory in the store.

    **Intent it answers:** record an insight, observation, decision, or
    constraint that future recalls should be able to surface. This is the
    write counterpart to `recall`.

    **Free-form write:** no type tags. The classifier reads the content and
    stamps the facet set it asserts ({trap, decision, constraint, mechanism,
    procedure}; `observation` when nothing clears its threshold), with the
    full per-facet posteriors stored on the record. Facets describe what the
    passage does; they never set tier, attention, importance, or trust.

    **Lifecycle:** a new record starts in `auto` tier mode, effectively
    `short`, and `active`. It becomes `long` automatically only after
    credited top-five returns on three distinct UTC days inside one unbroken
    active period; thirty days without a qualifying event makes it dormant
    and clears that count. Agents do not operate lifecycle
    controls. Nothing is deleted or hidden by storage pressure; dormant memory
    stays fully searchable, and only the user's terminal `daecore forget`
    command removes content — permanently, after a fixed delay, and never
    through an MCP tool.

    **Lazy-loaded tool discovery:** if a client exposes only matched tools and
    `remember` is not visible, discover/search for "Daecore remember write
    durable memory" or "store/save agent memory", then call this tool. Do not
    use `recall` as a substitute; `recall` is retrieval-only and will not
    persist memory.

    **Workspace attribution:** the server stamps the record's origin
    workspace from the request's working directory, resolved against the
    workspace registry. A cwd outside every registered workspace stores the
    memory unattributed — visibly, never under an invented identity.
    Attribution is provenance only; it never ranks the memory or hides it
    from other workspaces.

    **Shape:** lead with the claim, then its reason; add a date only when the
    decision predates the write. One decision or finding per call: a bundle
    of several is delivered cut and can only be corrected whole. Keep the body
    under about 1,200 characters so recall shows it whole instead of its first
    1,200. No session narrative, plan-phase codes, or session identifiers;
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
        return prepared.as_text()
    assert prepared.content is not None

    try:
        outcome = store.remember(
            prepared.content,
            workspace_id=prepared.workspace_id,
            producer_id=prepared.producer_id,
        )
        if not isinstance(outcome, RememberWriteResult):
            raise TypeError("remember engine did not return a typed result")
    except (MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        return f"ERROR: memory write was not persisted: {e}"
    except (TypeError, ValueError) as e:
        return f"ERROR: {e}"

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
    return _s._wrap_with_banner(
        'remember',
        body,
        hits=1,
        ms=None,
        count_label=('memory', 'memories'),
    )
