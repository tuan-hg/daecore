"""Exact evidence-inspection MCP tool: the read-only detail surface.

One core (`daecore.memory.evidence_inspection.inspect_evidence`) serves this
tool and the operator `search --inspect` mode.
"""
from __future__ import annotations

import time

from mcp.server.mcpserver import Context

from daecore.server.application import mcp

# mcp is bound before tools is imported
from daecore.server.attribution import extract_agent_attribution, telemetry_client_id
from daecore.server.packets import InspectionPacket, inspection_result
from daecore.server.tool_runtime import mcp_tool_guard


@mcp.tool(structured_output=False)
@mcp_tool_guard('inspect', breach_check=True)
def inspect(
    id: str,
    include_bodies: bool = False,
    cursor: str | None = None,
    ctx: Context | None = None,
) -> InspectionPacket:
    """Read the full evidence or provenance behind one exact returned id.

    Use when a shortened passage is insufficient, earlier corrected claims
    matter, or the source context or history needs checking. Skip when the
    returned evidence already answers the question. A correction-history hint
    offers detail; it does not mean the current claim is wrong.

    **Not a search.** It performs exact identity lookup and expansion only.
    Accepts the exact `mem_`, `imp_`, or `corp_` id a read tool returned.
    Never invent an id or search phrase. The default already returns the full
    referenced body.

    **Owned memory** returns exact revision lineage (predecessors, successor,
    merges, annotations, authors), full posteriors with producing
    model/threshold identities, the derived lifecycle block with its basis
    event and exact deadlines in plain language, typed lifecycle events, and
    the newest retained delivered-query occurrences with final visible rank,
    exact total count, and explicit truncation disclosure.

    **Source projections** return the indexed chunk, its complete stored source
    path and section, available workspace location, source/projection/content
    identities, content hash, and surrounding indexed context. This reads the
    same source snapshot as recall, not the actual current file. Its dates and
    hashes establish neither current source equality nor truth. When currency
    or a conflict matters, use the host's source-access tools. Correct `corp_`
    claims at the source within existing authority; if blocked, report the
    unresolved conflict. Daecore keeps no source revision chain.

    **Stale ids fail explicitly.** An id the current serving state no longer
    carries returns a stale result asking for a fresh recall; similar content
    is never substituted.

    Read-only and bounded: inspection records no delivery, use, tier,
    attention, or query credit, invokes no model, and generates no summary.

    Args:
        id: the exact memory or source evidence id a read tool returned.
        include_bodies: expand exact predecessor/successor bodies for an
            owned-memory chain; false by default. Set true only when earlier or
            replacement wording matters, not just to read the referenced body.
            Bodies are exact, never truncated.
        cursor: opaque continuation token from a previous response's
            `events.continuation`. Omit for the first page; continue with the
            same id and options only when more events matter. On an invalid
            continuation restart without it.
    """

    from daecore.evidence_identity import EvidenceIdentityError
    from daecore.memory.evidence_inspection import (
        InvalidContinuation,
        StaleEvidenceReference,
    )
    from daecore.observability.event_log import append_mcp_event
    from daecore.retrieval.contracts import (
        RetrievalContractError,
        RetrievalRequest,
    )
    from daecore.server.search.service import execute_inspection
    t0 = time.perf_counter()
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    stale = False
    failure = None

    try:
        payload = execute_inspection(RetrievalRequest.inspect(
            id,
            include_bodies=bool(include_bodies),
            cursor=cursor,
        )).response.inspection or {}
        hits = 1
    except InvalidContinuation as exc:
        failure = ('invalid_continuation', str(exc), 'call inspect again without a cursor')
        hits = 0
    except (EvidenceIdentityError, StaleEvidenceReference) as exc:
        stale = True
        failure = ('stale', str(exc), 'run recall again for a current id')
        hits = 0
    except RetrievalContractError as exc:
        failure = ('invalid', str(exc), 'use an exact id returned by recall')
        hits = 0
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if failure is None:
        result = inspection_result(outcome='served', duration_ms=elapsed_ms, inspection=payload)
    else:
        outcome, error, action = failure
        result = inspection_result(outcome=outcome, ok=False,
                                   code={'stale': 'stale_id', 'invalid': 'invalid_id'}.get(outcome, outcome),
                                   error=error, action=action, duration_ms=elapsed_ms,
                                   requested_id=str(id))
    try:
        append_mcp_event(
            'read_audit',
            'info',
            tool='inspect',
            records_read=hits,
            scores=[],
            scope={'stale_id': stale},
            requester=agent_runtime or 'unknown',
            client_id=telemetry_client_id(agent_runtime, agent_session),
            duration_ms=round(elapsed_ms, 1),
        )
    except Exception:  # noqa: BLE001 - audit failure cannot hide evidence
        pass
    return result
