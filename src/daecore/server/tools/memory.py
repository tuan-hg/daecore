"""Owned-memory remember tool.

Patchable parent-module helpers are resolved through the module at call time
so patch.object(server, ...) in tests works. The @mcp.tool(structured_output=False) decorator fires
at import time using the `mcp` instance created early in daecore.server.
"""
from __future__ import annotations

import logging

from mcp.server.mcpserver import Context

from daecore.memory.backend_errors import MemoryWriteTimeError
from daecore.server.application import mcp

# mcp is bound before tools is imported
from daecore.server.attribution import (
    InvalidModelDeclaration,
    declared_client,
    declared_model,
    extract_agent_attribution,
    memory_producer_id,
    request_cwd,
)
from daecore.server.lifecycle import get_context
from daecore.server.packets import (
    PendingToolResult,
    RememberPacket,
    remember_packet,
)
from daecore.server.scoping import resolve_request_workspace
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)

def _remember_failed(code: str, text: str, *, retryable: bool = False):
    """A refusal or failure in the same JSON package, with ``isError`` set."""
    message = text.split(': ', 1)[1] if text.startswith(('ERROR: ', 'REFUSED ')) else text
    return PendingToolResult(remember_packet(
        outcome='refused' if text.startswith('REFUSED') else 'error', ok=False, code=code, error=message,
        retryable=retryable, duration_ms=0,
    ))


@mcp.tool(structured_output=False)
@mcp_tool_guard('remember')
def remember(
    content: str,
    model: str | None,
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
        model: the exact name of the model authoring this write, as the
            caller knows it, or null when it cannot be determined. Required;
            omission is an error. Declared provenance only, never verified
            or guessed.

    Returns: the authoritative created, reaffirmed, or near-duplicate
    outcome, exact memory reference, and any actionable notices. Full provenance
    and lifecycle details are available through inspect.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.remember import RememberWriteResult
    from daecore.memory.store import MemoryStoreWriteError

    agent_runtime, agent_session = extract_agent_attribution(ctx)
    try:
        declared = declared_model(model)
    except InvalidModelDeclaration as exc:
        return _remember_failed('invalid_model', f'REFUSED [invalid_model]: {exc}')
    # Write provenance comes from the SAME per-request working directory the
    # transport stamps for recall. The daemon is a singleton serving concurrent
    # sessions from different checkouts; anything resolved outside this request
    # -- at drain time, or from a shared pointer -- attributes the write to
    # whichever session happened to run last. A request whose directory names
    # no registered workspace stores the memory unattributed, visibly.
    _request_cwd = request_cwd(ctx)
    _scope = resolve_request_workspace(cwd=_request_cwd)
    resolved_workspace_id = _scope.workspace_id if _scope.resolved else None

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.REMEMBER,
        store=store,
        content=content,
        workspace_id=resolved_workspace_id,
        producer_id=memory_producer_id(agent_runtime),
    )
    from daecore.memory.access_lock import StoreAccessBusyError
    if isinstance(prepared, MemoryActionRefusal):
        return _remember_failed(prepared.code, prepared.as_text())
    assert prepared.content is not None

    try:
        outcome = store.remember(
            prepared.content,
            workspace_id=prepared.workspace_id,
            producer_id=prepared.producer_id,
            client=declared_client(agent_runtime),
            model=declared,
            session=agent_session,
        )
        if not isinstance(outcome, RememberWriteResult):
            raise TypeError("remember engine did not return a typed result")
    except MemoryWriteTimeError as exc:
        return _remember_failed(exc.code, f'REFUSED [{exc.code}]: {exc}')
    except (MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        return _remember_failed('write_not_persisted', f"ERROR: memory write was not persisted: {e}",
                                retryable=isinstance(e, StoreAccessBusyError))
    except (TypeError, ValueError) as e:
        return _remember_failed('invalid_request', f"ERROR: {e}")

    try:
        wakeup_deferred = get_context().notify_projection() is False
    except Exception:  # noqa: BLE001 -- patched/older host boundary
        wakeup_deferred = True
    if wakeup_deferred:
        from dataclasses import replace

        outcome = replace(
            outcome,
            warnings=(*outcome.warnings, 'projection_wakeup_deferred'),
        )

    return _remember_result(outcome)


def _remember_result(outcome):
    """One projection of a committed write into its compact agent response."""
    from daecore.memory.remember import RememberDisposition
    from daecore.memory.schema import has_complete_facet_stamp
    from daecore.server.notices import tool_notices

    stored = outcome.record
    notices = tool_notices(outcome.warnings)
    if outcome.disposition is RememberDisposition.NEAR_DUPLICATE:
        notices.append({'code': 'near_duplicate', 'message':
                        'Existing memory retained; your wording was saved as an alternate phrasing. '
                        'Use supersede_memory if it corrects the existing claim.'})
    if outcome.workspace_id is None:
        notices.append({'code': 'workspace_unattributed', 'message':
                        'Saved without workspace attribution; the request directory is not registered.'})
    if not has_complete_facet_stamp(stored.content_types, stored.facet_posteriors,
                                    stored.classifier_version, stored.tau_version):
        notices.append({'code': 'classification_unavailable', 'message':
                        'Memory saved without current classification. Run daecore memory reclassify to repair it.'})
    return PendingToolResult(remember_packet(
        outcome=outcome.disposition.value, duration_ms=0,
        memory_id=stored.id, notices=notices,
    ))
