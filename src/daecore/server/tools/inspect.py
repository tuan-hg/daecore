"""Evidence-inspection MCP tool: the read-only detail surface behind recall.

One core (`daecore.memory.evidence_inspection.inspect_evidence`) serves this
tool and the operator CLI mirror (`daecore reports inspect`).
"""
from __future__ import annotations

import json
import time

from mcp.server.mcpserver import Context

from daecore.server import mcp  # mcp is bound before tools is imported
from daecore.server.tool_runtime import mcp_tool_guard


@mcp.tool()
@mcp_tool_guard('inspect_evidence', breach_check=True)
def inspect_evidence(
    reference: str,
    include_bodies: bool = False,
    events_limit: int = 50,
    events_offset: int = 0,
    ctx: Context | None = None,
) -> str:
    """Inspect the retained evidence behind one exact recall reference.

    **Use when:** a recall result needs deeper provenance than its compact
    labels — exact revision lineage, full classifier posteriors, tier and
    attention derivation, retained per-revision events, or the current source
    context around a corpus chunk.

    **Reference forms:** any `memory_id` or `chunk_id` a recall response
    carried. Owned memory returns exact revision lineage (predecessors,
    successor, merges, annotations, authors), full posteriors with producing
    model/threshold identities, tier pin/derivation, attention/strength state,
    and the query/delivery/use events naming that revision — `events.own_total`
    counts those whose subject IS the revision, apart from coactivation events
    a peer record owns.
    Corpus and mirrored references return only the exact current occurrence
    and its current surrounding source context — Daecore keeps no corpus
    revision chain.

    **Stale references fail explicitly.** A reference the current serving
    state no longer carries returns a stale-reference result asking for a
    fresh recall; similar content is never silently substituted.

    Read-only and bounded: inspection records no delivery, use, attention
    credit, or query occurrence, and event history paginates via
    ``events_limit``/``events_offset``. Pass ``include_bodies=True`` to expand
    exact predecessor/successor bodies for an owned-memory chain.
    """
    import daecore.server as _s
    from daecore.memory.evidence_inspection import (
        StaleEvidenceReference,
        inspect_evidence as _inspect,
    )
    from daecore.observability.event_log import append_mcp_event

    _s._check_mcp_rate_limit('inspect_evidence', ctx)
    t0 = time.perf_counter()
    agent_runtime, _agent_session = _s._extract_agent_attribution(ctx)

    store = None
    try:
        store = _s._get_memory_store()
    except Exception:  # noqa: BLE001 — the corpus lane still answers
        store = None
    index_conn = None
    try:
        index_conn = _s._get_searcher().conn
    except Exception:  # noqa: BLE001 — the memory lane still answers
        index_conn = None

    try:
        payload = _inspect(
            reference,
            store=store,
            index_conn=index_conn,
            include_bodies=bool(include_bodies),
            events_limit=events_limit,
            events_offset=events_offset,
        )
        stale = False
        body = json.dumps(payload, indent=2, sort_keys=True)
        hits = 1
    except StaleEvidenceReference as exc:
        stale = True
        body = json.dumps(
            {
                'kind': 'evidence_inspection',
                'reference': str(reference),
                'stale_reference': True,
                'error': str(exc),
                'action': 'run recall again for a current reference',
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
            tool='inspect_evidence',
            records_read=hits,
            scores=[],
            scope={'stale_reference': stale},
            requester=agent_runtime or 'unknown',
            duration_ms=round(elapsed_ms, 1),
        )
    except Exception:  # noqa: BLE001 — audit must never break inspection
        pass
    return _s._wrap_with_banner(
        'inspect_evidence',
        body,
        hits,
        elapsed_ms,
        count_label=('reference', 'references'),
    )
