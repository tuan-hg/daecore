"""Exact evidence-inspection MCP tool: the read-only detail surface.

One core (`daecore.memory.evidence_inspection.inspect_memory`) serves this
tool and the operator `search --inspect` mode.
"""
from __future__ import annotations

import json
import time

from mcp.server.mcpserver import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.attribution import telemetry_client_id
from daecore.server.tool_runtime import mcp_tool_guard


@mcp.tool()
@mcp_tool_guard('inspect_memory', breach_check=True)
def inspect_memory(
    memory_id: str,
    include_bodies: bool = False,
    cursor: str | None = None,
    ctx: Context | None = None,
) -> str:
    """Inspect the retained evidence behind one exact recall reference.

    **Intent it answers:** a recall result needs deeper provenance than its
    compact labels — exact revision lineage, full classifier posteriors, why
    this memory is in the tier and attention state it is in, the typed events
    it earned, the queries it was actually delivered to, or the current
    source context around a projected chunk.

    **Not a search.** It performs exact identity lookup and expansion only.
    Accepts any `memory_id` a recall response carried, for either kind.

    **Owned memory** returns exact revision lineage (predecessors, successor,
    merges, annotations, authors), full posteriors with producing
    model/threshold identities, the derived lifecycle block with its basis
    event and exact deadlines in plain language, typed lifecycle events, and
    the newest retained delivered-query occurrences with final visible rank,
    exact total count, and explicit truncation disclosure.

    **Source projections** return only the exact current chunk, its source
    path and section, source/projection/content identities, content hash, and
    current surrounding source context. Daecore keeps no source revision
    chain, so none is returned or implied.

    **Stale references fail explicitly.** A reference the current serving
    state no longer carries returns a stale-reference result asking for a
    fresh recall; similar content is never substituted.

    Read-only and bounded: inspection records no delivery, use, tier,
    attention, or query credit, invokes no model, and generates no summary.

    Args:
        memory_id: the exact identifier a recall response carried.
        include_bodies: expand exact predecessor/successor bodies for an
            owned-memory chain. Bodies are exact, never truncated.
        cursor: opaque continuation token from a previous response's
            `events.continuation`. Omit for the first page.
    """
    import daecore.server as _s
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
    agent_runtime, agent_session = _s._extract_agent_attribution(ctx)
    stale = False

    try:
        payload = execute_inspection(RetrievalRequest.inspect(
            memory_id,
            include_bodies=bool(include_bodies),
            cursor=cursor,
        )).response.inspection or {}
        body = json.dumps(payload, indent=2, sort_keys=True)
        hits = 1
    except InvalidContinuation as exc:
        body = json.dumps(
            {
                'kind': 'evidence_inspection',
                'reference': str(memory_id),
                'invalid_continuation': True,
                'error': str(exc),
                'action': 'call inspect_memory again without a cursor',
            },
            indent=2,
            sort_keys=True,
        )
        hits = 0
    except (EvidenceIdentityError, StaleEvidenceReference) as exc:
        stale = True
        body = json.dumps(
            {
                'kind': 'evidence_inspection',
                'reference': str(memory_id),
                'stale_reference': True,
                'error': str(exc),
                'action': 'run recall again for a current reference',
            },
            indent=2,
            sort_keys=True,
        )
        hits = 0
    except RetrievalContractError as exc:
        body = json.dumps(
            {
                'kind': 'evidence_inspection',
                'reference': str(memory_id),
                'invalid_reference': True,
                'error': str(exc),
                'action': 'use an exact reference returned by recall',
            },
            indent=2,
            sort_keys=True,
        )
        hits = 0
    elapsed_ms = (time.perf_counter() - t0) * 1000
    try:
        append_mcp_event(
            'read_audit',
            'info',
            tool='inspect_memory',
            records_read=hits,
            scores=[],
            scope={'stale_reference': stale},
            requester=agent_runtime or 'unknown',
            client_id=telemetry_client_id(agent_runtime, agent_session),
            duration_ms=round(elapsed_ms, 1),
        )
    except Exception:  # noqa: BLE001 - audit failure cannot hide evidence
        pass
    return _s._wrap_with_banner(
        'inspect_memory',
        body,
        hits,
        elapsed_ms,
        count_label=('reference', 'references'),
    )
