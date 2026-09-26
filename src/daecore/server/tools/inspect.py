"""Exact evidence-inspection MCP tool: the read-only detail surface.

One core (`daecore.memory.evidence_inspection.inspect_evidence`) serves this
tool and the operator `search --inspect` mode.
"""
from __future__ import annotations

import logging
import time

from mcp.server.mcpserver import Context

from daecore.server.application import mcp

# mcp is bound before tools is imported
from daecore.server.attribution import extract_agent_attribution, telemetry_client_id
from daecore.server.packets import InspectionPacket, inspection_result
from daecore.server.tool_runtime import mcp_tool_guard

logger = logging.getLogger(__name__)
# A prefix several visible records share: the error names each exactly.
_AMBIGUOUS_ACTION = 'call inspect again with one of the ids the error names'


@mcp.tool(structured_output=False)
@mcp_tool_guard('inspect', breach_check=True)
def inspect(
    id: str,
    include_bodies: bool = False,
    cursor: str | None = None,
    links: bool = False,
    workspaces: str | list[str] = 'current',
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

    Full and shortened source IDs obey the same workspace access rules.
    If access cannot be checked, retry shortly. An ambiguous prefix names
    the full matching IDs; choose one and call inspect again.

    **Stale ids fail explicitly.** An id the current serving state no longer
    carries returns a stale result asking for a fresh recall; similar content
    is never substituted.

    **Links** (`links: true`, also for a `doc_` file or heading id) list every
    link around the item a page at a time, 32 at most: what it cites and what
    cites it, the links it writes and receives, each with its direction, the
    item at the other end, its owner, a citation's status and probable move, a
    written link's form, words and match, and why a link is not followed:
    stale, `not available here`, `ambiguous`, `web address` or pending. A
    walk only counts these; `explore_links` follows the rest.

    Read-only and bounded: inspection records no delivery, use, tier,
    attention, or query credit, invokes no model, and generates no summary.

    Args:
        id: the exact memory or source evidence id a read tool returned.
        include_bodies: expand exact predecessor/successor bodies for an
            owned-memory chain; false by default. Set true only when earlier or
            replacement wording matters, not just to read the referenced body.
            Bodies are exact, never truncated.
        cursor: opaque continuation token from a previous response's
            `events.continuation`, or with links `links.continuation`. Omit
            for the first page; continue with the same id and options only
            when more matters. On an invalid continuation restart without it.
        links: list the item's links instead of its evidence.
        workspaces: with links, `current`, `all`, or exact public workspace
            names: whose documents are visible.
    """

    from daecore.evidence_identity import AmbiguousEvidenceReference, EvidenceIdentityError
    from daecore.memory.evidence_inspection import (
        InvalidContinuation,
        StaleEvidenceReference,
    )
    from daecore.observability.event_log import append_mcp_event
    from daecore.retrieval.contracts import (
        RetrievalContractError,
        RetrievalRequest,
    )
    from daecore.server.search.service import InspectionUnavailable, execute_inspection
    t0 = time.perf_counter()
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    if links:
        return _inspect_links(id, cursor=cursor, workspaces=workspaces, ctx=ctx, started=t0,
                              requester=agent_runtime, client_id=telemetry_client_id(agent_runtime, agent_session))
    stale = False
    failure = None
    retryable = False

    try:
        payload = execute_inspection(RetrievalRequest.inspect(
            id,
            include_bodies=bool(include_bodies),
            cursor=cursor,
        )).response.inspection or {}
        hits = 1
    except InspectionUnavailable as exc:
        failure = ('unavailable', str(exc), 'retry shortly')
        retryable = True
        hits = 0
    except InvalidContinuation as exc:
        failure = ('invalid_continuation', str(exc), 'call inspect again without a cursor')
        hits = 0
    except AmbiguousEvidenceReference as exc:
        failure = ('ambiguous', str(exc), _AMBIGUOUS_ACTION)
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
                                   code={'stale': 'stale_id', 'invalid': 'invalid_id',
                                         'ambiguous': 'ambiguous_id',
                                         'unavailable': 'inspection_unavailable'}.get(outcome, outcome),
                                   error=error, action=action, duration_ms=elapsed_ms,
                                   requested_id=str(id), retryable=retryable)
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


def _inspect_links(reference, *, cursor, workspaces, ctx, started, requester, client_id):
    """One page of the links around one item, or the refusal naming why not."""
    from daecore.evidence_identity import AmbiguousEvidenceReference, EvidenceIdentityError
    from daecore.memory.evidence_inspection import INSPECTION_SCHEMA_VERSION
    from daecore.observability.event_log import append_mcp_event
    from daecore.server.attribution import request_cwd
    from daecore.server.lifecycle import get_context
    from daecore.server.search.link_walks import WalkRootError
    from daecore.server.search.links import LinkReadError, inspect_links, reader_access
    from daecore.storage.read_pool import ReadPoolUnavailable

    failure = None
    page = None
    notices = []
    retryable = False
    try:
        access, notices = reader_access(workspaces, cwd=request_cwd(ctx))
    except LinkReadError as exc:
        retryable = exc.retryable
        failure = ('unavailable', exc.code, str(exc), 'retry shortly')
    except ValueError as exc:
        failure = ('invalid', 'invalid_request', str(exc), 'name an exact id and valid workspaces')
    if failure is None:
        try:
            searcher = get_context().searcher(allow_build=False)
            if searcher is None:
                raise LinkReadError('links_unavailable', 'the search index is not available; retry shortly',
                                    retryable=True)
            page = inspect_links(str(reference), cursor=cursor, searcher=searcher,
                                 store=get_context().memory_store(prepare=False), access=access)
        except LinkReadError as exc:
            retryable = exc.retryable
            restart = exc.code in ('invalid_cursor', 'cursor_stale')
            failure = ('invalid_continuation' if restart else 'unavailable', exc.code, str(exc),
                       'call inspect again without a cursor' if restart else 'retry shortly')
        except AmbiguousEvidenceReference as exc:
            failure = ('ambiguous', 'ambiguous_id', str(exc), _AMBIGUOUS_ACTION)
        except (EvidenceIdentityError, WalkRootError) as exc:
            failure = ('stale', getattr(exc, 'code', 'stale_id'), str(exc), 'use an id a read tool returned')
        except ReadPoolUnavailable as exc:
            retryable = True
            failure = ('unavailable', 'index_busy', str(exc), 'retry shortly')
        except Exception:  # noqa: BLE001 - the refusal names the lane; the log keeps the diagnosis
            logger.exception('inspect link view failed')
            failure = ('unavailable', 'links_unavailable', 'links could not be read; run daecore doctor',
                       'retry shortly')
    elapsed_ms = (time.perf_counter() - started) * 1000
    try:
        append_mcp_event('read_audit', 'info', tool='inspect', records_read=len(page['items']) if page else 0,
                         scores=[], scope={'links': True}, requester=requester or 'unknown', client_id=client_id,
                         duration_ms=round(elapsed_ms, 1))
    except Exception:  # noqa: BLE001 - audit failure cannot hide evidence
        pass
    if failure is not None:
        outcome, code, error, action = failure
        return inspection_result(outcome=outcome, ok=False, code=code, error=error, action=action,
                                 duration_ms=elapsed_ms, requested_id=str(reference), notices=notices,
                                 retryable=retryable)
    return inspection_result(outcome='served', duration_ms=elapsed_ms, notices=notices, inspection={
        'schema_version': INSPECTION_SCHEMA_VERSION, 'kind': 'link_inspection', 'lane': 'links', 'links': page,
    })
