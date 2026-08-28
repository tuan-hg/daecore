"""Owned-memory write and lifecycle tools: remember, set_memory_tier,
revive_memory.

Patchable parent-module helpers are resolved through the module at call time
so patch.object(server, ...) in tests works. The @mcp.tool() decorator fires
at import time using the `mcp` instance created early in daecore.server.
"""
from __future__ import annotations

import logging

from mcp.server.mcpserver import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)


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
    record_id: str,
    stored_record,
    *,
    workspace_label: str,
    agent_runtime: str | None,
    durable_outbox: bool,
) -> str:
    durability = (
        'canonical store + projection outbox committed (FULL)'
        if durable_outbox
        else 'canonical store committed (live projection queued in-process)'
    )
    lines = [
        f"Stored `{record_id}`",
        f"facets: {', '.join(stored_record.content_types) or 'observation'}",
        _lifecycle_line(stored_record),
        f'durability: {durability}',
        f"workspace: {workspace_label}",
        f"source: {agent_runtime or 'unknown'}",
    ]
    from daecore.memory.schema import has_complete_facet_stamp

    # A complete stamp is the normal case and needs no per-write commentary;
    # report only the state an operator can act on, and name the repair verb.
    if not has_complete_facet_stamp(
        stored_record.content_types,
        stored_record.facet_posteriors,
        stored_record.classifier_version,
        stored_record.tau_version,
    ):
        lines.append(
            'classification: unavailable; restamp pending '
            '(daecore memory reclassify)'
        )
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
    receipt-backed delivery in the top five results on three distinct UTC
    dates inside a rolling 30-day window. A later exact-record tier action can
    pin long retention when needed. Nothing is ever deleted or hidden by
    storage pressure — only explicit forget/erase
    removes content, and dormant memory stays fully searchable.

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

    Args:
        content: the memory body — coherent free-form prose. State the
            insight directly; one distinct insight per call.

    Returns: the new (or duplicate-reaffirmed) memory record's id and a
    compact lifecycle summary.
    """
    import daecore.server as _s
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.engine import RememberWriteResult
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
    remember_kwargs = {
        'workspace_id': resolved_workspace_id,
        'producer_id': agent_runtime,
    }
    prepared = prepare_memory_action(
        MemoryActionIntent.REMEMBER,
        store=store,
        content=content,
        remember_kwargs=remember_kwargs,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return prepared.as_text()
    assert prepared.content is not None

    try:
        outcome = store.remember(
            prepared.content,
            _return_result=True,
            **prepared.remember_kwargs(),
        )
        if not isinstance(outcome, RememberWriteResult):
            raise TypeError("remember engine did not return a typed result")
        stored = outcome.record
        _s._notify_projection_drainer()
    except (MemoryStoreWriteError, OSError) as e:
        return f"ERROR: memory write was not persisted: {e}"
    except (TypeError, ValueError) as e:
        return f"ERROR: {e}"

    body = _format_remember_success_body(
        stored.id,
        stored,
        workspace_label=_workspace_attribution_label(resolved_workspace_id),
        agent_runtime=agent_runtime,
        durable_outbox=True,
    )
    body += f'\ndisposition: {outcome.disposition.value}'
    if outcome.degradation_codes:
        body += f"\ndegraded: {', '.join(outcome.degradation_codes)}"
    return _s._wrap_with_banner(
        'remember',
        body,
        hits=1,
        ms=None,
        count_label=('memory', 'memories'),
    )


@mcp.tool()
@mcp_tool_guard('set_memory_tier')
def set_memory_tier(
    memory_id: str,
    mode: str = 'auto',
    ctx: Context | None = None,
) -> str:
    """Set one owned memory revision's tier mode. Audited and reversible.

    **Intent it answers:** this memory's expected durable usefulness is not
    what the automatic policy derived — pin it, or hand it back to policy.

    `mode='long'` is an explicit pin that never auto-demotes.
    `mode='auto'` removes the pin and immediately recomputes
    the effective tier from the revision's retained qualifying evidence.

    Tier and attention are orthogonal: **changing tier never revives a
    dormant revision.** Use `revive_memory` for that. Tier is a coarse
    lifecycle judgment, never relevance, truth, or authority — it cannot
    change what a query returns.

    Applies only to an exact current owned revision; mirrored/imported
    content has no Daecore tier.

    Args:
        memory_id: the exact memory id a recall or inspection returned.
        mode: `'auto'` (default) or `'long'`.
    """
    import daecore.server as _s
    from daecore.evidence_identity import EvidenceIdentityError
    from daecore.memory.lifecycle import tier_mode_from_user_value
    from daecore.memory.reference import resolve_owned_reference
    from daecore.memory.store import MemoryStoreWriteError

    requested = str(mode or 'auto').strip().lower()
    resolved = tier_mode_from_user_value(requested)
    if resolved is None:
        return "ERROR: mode must be 'auto' or 'long'"
    try:
        store = _s._get_memory_store()
        canonical = resolve_owned_reference(
            store,
            str(memory_id).strip(),
            operation='a tier change',
        )
        record = store.set_tier_mode(canonical, resolved)
        _s._notify_projection_drainer()
    except EvidenceIdentityError as e:
        return f"REFUSED: {e}"
    except (MemoryStoreWriteError, OSError) as e:
        return f"ERROR: tier change was not persisted: {e}"
    except ValueError as e:
        return f"ERROR: {e}"
    body = '\n'.join([
        f"Tier mode set for `{record.id}`",
        _lifecycle_line(record),
        'note: changing tier does not revive a dormant revision',
    ])
    return _s._wrap_with_banner(
        'set_memory_tier', body, hits=1, ms=None,
        count_label=('memory', 'memories'),
    )


@mcp.tool()
@mcp_tool_guard('revive_memory')
def revive_memory(
    memory_id: str,
    ctx: Context | None = None,
) -> str:
    """Revive one owned memory revision. Audited and reversible.

    **Intent it answers:** this memory is still relevant to current work even
    though nothing has qualified it recently.

    Revival records a typed revival event and resets the attention deadline
    **without changing the tier**. It applies only to an exact current owned
    revision.

    Reviving is not required to find a memory: dormant owned memory is always
    reactively searchable and surfaces from an ordinary `recall`. Revive when
    the record should also count as part of the active working set.

    Args:
        memory_id: the exact memory id a recall or inspection returned.
    """
    import daecore.server as _s
    from daecore.evidence_identity import EvidenceIdentityError
    from daecore.memory.reference import resolve_owned_reference
    from daecore.memory.store import MemoryStoreWriteError

    try:
        store = _s._get_memory_store()
        canonical = resolve_owned_reference(
            store,
            str(memory_id).strip(),
            operation='a revival',
        )
        record = store.revive(canonical)
        _s._notify_projection_drainer()
    except EvidenceIdentityError as e:
        return f"REFUSED: {e}"
    except (MemoryStoreWriteError, OSError) as e:
        return f"ERROR: revival was not persisted: {e}"
    except ValueError as e:
        return f"ERROR: {e}"
    body = '\n'.join([
        f"Revived `{record.id}`",
        _lifecycle_line(record),
        'note: revival resets the attention deadline and leaves tier unchanged',
    ])
    return _s._wrap_with_banner(
        'revive_memory', body, hits=1, ms=None,
        count_label=('memory', 'memories'),
    )
