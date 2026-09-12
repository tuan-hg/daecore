"""Owned-memory remember tool.

Patchable parent-module helpers are resolved through the module at call time
so patch.object(server, ...) in tests works. The @mcp.tool(structured_output=False) decorator fires
at import time using the `mcp` instance created early in daecore.server.
"""
from __future__ import annotations

import logging
import time

from mcp.server.mcpserver import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.attribution import memory_producer_id
from daecore.server.packets import (
    RememberPacket,
    remember_packet,
    tool_result,
)
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)

def _remember_failed(code: str, text: str, *, started: float, retryable: bool = False):
    """A refusal or failure in the same JSON package, with ``isError`` set."""
    message = text.split(': ', 1)[1] if text.startswith(('ERROR: ', 'REFUSED ')) else text
    return tool_result(remember_packet(
        outcome='refused' if text.startswith('REFUSED') else 'error', ok=False, code=code, error=message,
        retryable=retryable, duration_ms=(time.perf_counter() - started) * 1000,
    ))


@mcp.tool(structured_output=False)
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
    outcome, exact memory reference, and any actionable notices. Full provenance
    and lifecycle details are available through inspect_memory.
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
        return _remember_failed(prepared.code, prepared.as_text(), started=started)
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
        return _remember_failed('write_not_persisted', f"ERROR: memory write was not persisted: {e}",
                                started=started, retryable=isinstance(e, StoreAccessBusyError))
    except (TypeError, ValueError) as e:
        return _remember_failed('invalid_request', f"ERROR: {e}", started=started)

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

    return _remember_result(outcome, started=started)


def _remember_result(outcome, *, started: float):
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
    return tool_result(remember_packet(
        outcome=outcome.disposition.value, duration_ms=(time.perf_counter() - started) * 1000,
        reference=stored.id, notices=notices,
    ))
