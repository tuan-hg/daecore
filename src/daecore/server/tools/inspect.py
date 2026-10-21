"""Exact evidence-inspection MCP tool: the read-only detail surface.

One core (`daecore.memory.evidence_inspection.inspect_evidence`) serves this
tool and the operator `search --inspect` mode.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore import read_posture
from daecore.server.notices import tool_notices
from daecore.server.packets import InspectionPacket, inspection_result
from daecore.server.rendering import ReplyView, reply_view
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import InspectSection

logger = logging.getLogger(__name__)
# A prefix several visible records share: the error names each exactly.
_AMBIGUOUS_ACTION = 'call inspect again with one of the ids the error names'
# Codes of a read Daecore failed, not one the agent must change.
_DAECORE_FAILURES = frozenset({'inspection_unavailable', 'inspection_invalid'})


@mcp_tool_guard('inspect', breach_check=True)
def inspect(
    id: Annotated[str, Field(description=(
        'An id a read tool returned: `mem_`, `imp_` or `corp_`, or with links also `doc_`. The short form shown '
        'works, as does any unique prefix of at least 8 characters after the underscore.'
    ))],
    include: Annotated[Sequence[InspectSection], Field(description=(
        'Distinct section names, [] for none; sections left out are listed in more. Memory: events (this page\'s '
        'projected history, total and continuation); delivered_queries (recent completed response deliveries, '
        'not proof of host use, and lifecycle-credit flags); scores (stored scores, labels, declarations and '
        'classifier identities); lineage (revision references with each predecessor\'s active notes, correction, '
        'authors and archived notes); '
        'lifecycle (full state and deadlines); hashes (revision and citation target bindings); bodies (exact '
        'predecessor/successor wording, at most 32 predecessors); provenance (workspace, origin, stored metadata '
        'and continuity). Passage: context (surrounding indexed passages), hashes (identities), occurrence '
        '(source occurrence details), scores. more counts list entries, text characters or object fields; '
        'events and delivered_queries count rows, bodies counts available referenced bodies. Keep events '
        'included when continuing its page. With links: true leave it empty. Duplicates or names from the '
        'other lane are invalid_request.'
    ))] = (),
    cursor: Annotated[str | None, Field(description=(
        'With include: ["events"], the previous events.continuation; with links: true, links.continuation. Keep '
        'the id and options unchanged. Null to start. An evidence cursor requires events in include.'
    ))] = None,
    links: Annotated[bool, Field(description=(
        "List the item's connections instead of its evidence."
    ))] = False,
    workspaces: Annotated[Literal['current', 'all'] | list[str], Field(description=(
        'With links only: whose documents count, `current` (default: the request\'s own workspace, which the '
        'reply names in `workspace`), `all`, or a list of exact workspace names. Broaden only for a reason in '
        'the task; an empty result alone is not one.'
    ))] = 'current',
    ctx: Context | None = None,
) -> InspectionPacket:
    """Read a returned item in full when its excerpt is insufficient, a correction
    needs checking, or a write needs its revision token. Supply an id a read tool
    returned; this is exact lookup. A `corrected` marker means the memory replaced
    earlier wording, not that its current claim is wrong; `replaced_forgotten`
    counts replaced memories since forgotten.

    Memory (`mem_`, `imp_`) shows its whole body, known creator or import
    provider, dates, `roles`, citations and active `notes`. Each note carries the
    `annotation_event_id` and `annotation_revision` annotate_memory takes;
    `written_by` wrote its current version.
    `citations_revision` is update_citations' concurrency token. Owned memory also
    shows its tier, attention and replacement ids. Imported content history belongs
    to its provider; local notes remain inspectable.

    A passage (`corp_`) shows the stored text whole, including its title and heading
    frame, source and section paths, and available dates with their basis; an
    archived document's passage is marked `archived: true`. This is
    indexed evidence, not the live file: dates and hashes establish neither
    currency nor truth; check the source with host tools when that matters. Absent
    creator parts or date bases are unknown. `roles` are the current classifier's
    contract labels, strongest first, `observation` when none clears the cut, or
    null without qualified scores; they do not establish truth.

    `more` names omitted detail; request it with `include`. With `links: true`,
    inspect instead pages through up to 32 connections, with direction, targets,
    citation status and why a link cannot be followed; an owned memory's view adds
    each citation's `edge_id` and its `citations_revision`, all update_citations
    needs. `explore_link` follows them.

    `stale_id` means recall again for a current id; similar content is never
    substituted. Other errors say whether to retry or what to change.
    Read-only: no lifecycle credit, model or generated summary.
    """

    from daecore.evidence_identity import AmbiguousEvidenceReference, EvidenceIdentityError
    from daecore.memory.evidence_inspection import (
        InvalidContinuation,
        StaleEvidenceReference,
    )
    from daecore.retrieval.contracts import (
        RetrievalContractError,
        RetrievalRequest,
    )
    from daecore.server.lifecycle import get_context
    from daecore.server.reads.inspection import read_inspection_extras
    from daecore.server.reads.service import InspectionUnavailable, execute_inspection
    from daecore.server.reply_views import IncludeError, validate_include
    t0 = time.perf_counter()

    def refused(error: str, action: str):
        result = inspection_result(outcome='refused', ok=False, code='invalid_request', error=error,
                                   action=action, duration_ms=(time.perf_counter() - t0) * 1000)
        result.audit = {'records_read': 0}
        return result

    try:
        sections = validate_include('inspect', None if include is None else list(include), id)
    except IncludeError as exc:
        return refused(str(exc), 'name only sections this id accepts')
    if links:
        if include:
            return refused('include does not apply with links: true', 'leave include empty for the link view')
        return _inspect_links(id, cursor=cursor, workspaces=workspaces, ctx=ctx, started=t0)
    if cursor is not None and 'events' not in sections:
        return refused('a cursor continues the events section', 'pass include: ["events"] with the cursor')
    failure = None
    retryable = False
    extras = None

    try:
        request = RetrievalRequest.inspect(id, include_bodies='bodies' in sections, cursor=cursor)
    except RetrievalContractError as exc:
        request = None
        failure = ('invalid_id', str(exc), 'use an exact id returned by recall')
        hits = 0
    try:
        if request is not None:
            payload = execute_inspection(request).response.inspection or {}
            extras = read_inspection_extras(payload, serving=get_context())
            hits = 1
    except InspectionUnavailable as exc:
        failure = ('inspection_unavailable', str(exc), 'retry shortly')
        retryable = True
        hits = 0
    except InvalidContinuation as exc:
        failure = ('invalid_continuation', str(exc), 'call inspect again without a cursor')
        hits = 0
    except AmbiguousEvidenceReference as exc:
        failure = ('ambiguous_id', str(exc), _AMBIGUOUS_ACTION)
        hits = 0
    except (EvidenceIdentityError, StaleEvidenceReference) as exc:
        failure = ('stale_id', str(exc), 'run recall again for a current id')
        hits = 0
    except RetrievalContractError as exc:
        failure = ('inspection_invalid', str(exc), 'run daecore doctor')
        hits = 0
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if failure is None:
        # The default view leaves delivery history out; a read that failed is
        # unknown, not empty, so it is reported wherever the history is.
        unread = (payload.get('delivered_queries') or {}).get('unavailable') is True
        result = inspection_result(outcome='served', duration_ms=elapsed_ms, inspection=payload,
                                   notices=tool_notices(['delivered_queries_unavailable']) if unread else ())
        result.view = ReplyView(include=sections, inspection=extras)
    else:
        code, error, action = failure
        # Only a store that cannot serve the read, or a read that breaks its own
        # contract, is Daecore's failure.
        result = inspection_result(outcome='error' if code in _DAECORE_FAILURES else 'refused', ok=False,
                                   code=code, error=error, action=action, duration_ms=elapsed_ms,
                                   retryable=retryable)
    result.audit = {'records_read': hits}
    return result


def _inspect_links(reference, *, cursor, workspaces, ctx, started):
    """One page of the links around one item, or the refusal naming why not."""
    from daecore.evidence_identity import AmbiguousEvidenceReference, EvidenceIdentityError
    from daecore.memory.evidence_inspection import INSPECTION_SCHEMA_VERSION
    from daecore.server.attribution import request_cwd
    from daecore.server.lifecycle import get_context
    from daecore.server.reads.link_walks import WalkRootError
    from daecore.server.reads.links import LinkReadError, inspect_links, reader_access
    from daecore.storage.database import ReadPoolUnavailable

    failure = None
    page = None
    notices = []
    retryable = False
    try:
        access, notices = reader_access(workspaces, cwd=request_cwd(ctx))
    except LinkReadError as exc:
        retryable = exc.retryable
        failure = ('error', exc.code, str(exc), 'retry shortly')
    except ValueError as exc:
        failure = ('refused', 'invalid_request', str(exc), 'name an exact id and valid workspaces')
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
            failure = ('refused' if restart else 'error', exc.code, str(exc),
                       'call inspect again without a cursor' if restart else 'retry shortly')
        except AmbiguousEvidenceReference as exc:
            failure = ('refused', 'ambiguous_id', str(exc), _AMBIGUOUS_ACTION)
        except (EvidenceIdentityError, WalkRootError) as exc:
            failure = ('refused', getattr(exc, 'code', 'stale_id'), str(exc), 'use an id a read tool returned')
        except ReadPoolUnavailable as exc:
            retryable = True
            failure = ('error', 'index_busy', str(exc), 'retry shortly')
        except Exception:  # noqa: BLE001 - the refusal names the lane; the log keeps the diagnosis
            if not read_posture.active():
                logger.exception('inspect link view failed')
            failure = ('error', 'links_unavailable', 'links could not be read', 'run daecore doctor')
    elapsed_ms = (time.perf_counter() - started) * 1000
    if failure is not None:
        outcome, code, error, action = failure
        return inspection_result(outcome=outcome, ok=False, code=code, error=error, action=action,
                                 duration_ms=elapsed_ms, notices=notices, retryable=retryable)
    result = inspection_result(outcome='served', duration_ms=elapsed_ms, notices=notices, inspection={
        'schema_version': INSPECTION_SCHEMA_VERSION, 'kind': 'link_inspection', 'lane': 'links', 'links': page,
    })
    result.audit = {'records_read': len(page['items'])}
    result.view = reply_view(workspaces, access.workspaces)
    return result
