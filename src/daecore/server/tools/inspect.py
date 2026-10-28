"""Exact evidence-inspection MCP tool: the read-only detail surface.

One core (`daecore.memory.evidence_inspection.inspect_evidence`) serves this
tool and the operator `search --inspect` mode.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore import read_posture
from daecore.memory.records.revisions import MemoryRevisionError, require_observed_revision
from daecore.server.notices import tool_notices
from daecore.server.packets import InspectionPacket, inspection_result
from daecore.server.rendering import ReplyView, reply_view
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import InspectSection, Workspaces

logger = logging.getLogger(__name__)
# A prefix several visible records share: the error names each exactly.
_AMBIGUOUS_ACTION = 'call inspect again with one of the ids the error names'
# Codes of a read Daecore failed, not one the agent must change.
_DAECORE_FAILURES = frozenset({'inspection_unavailable', 'inspection_invalid', 'memory_store_integrity'})


_INVALID_ID_ACTION = 'use an id exactly as a read tool returned it'


def _id_refusal(exc: Exception) -> tuple[str, str]:
    """The code and fix for an id that names nothing inspect can read: each cause has its own fix."""
    from daecore.evidence_identity import UnknownEvidenceReference
    from daecore.memory.evidence_inspection import StaleEvidenceReference

    if isinstance(exc, StaleEvidenceReference):
        return 'stale_id', ('nothing current has this id: the memory may have been erased, its source '
                            'changed, or the id is wrong; run recall again for a current id')
    if isinstance(exc, UnknownEvidenceReference):
        return 'not_found', ('nothing you can read here matches this id; check it, and the workspaces it '
                             'came from, against the reply that returned it, and if that reply is old, run '
                             'recall again')
    return 'invalid_id', _INVALID_ID_ACTION


@mcp_tool_guard('inspect', breach_check=True)
def inspect(
    id: Annotated[str, Field(description=(
        'An id a read tool returned: `mem_`, `imp_`, `corp_` or a `doc_` file or heading. The short form shown '
        'works, as does any unique prefix of at least 8 characters after the underscore.'
    ))],
    memory_revision: Annotated[str | None, Field(description=(
        'Optional: require the exact memory state returned by an earlier read. If it changed, inspection '
        'refuses rather than substituting another state. Omit to read the current retained instance by id.'
    ))] = None,
    include: Annotated[Sequence[InspectSection], Field(description=(
        'Distinct requested sections; [] requests no explicit expansion. Small useful context may appear '
        'automatically; more names available omitted sections. Memory: events (this page\'s '
        'projected history, total and cursor); delivered_queries (recent completed response deliveries, '
        'not proof of host use, and lifecycle-credit flags); scores (stored scores, labels and '
        'classifier identities); lineage (paged correction relationships across the retained component, '
        'including merge branches, reasons and dates, plus archived notes); '
        'lifecycle_details (full state and deadlines); hashes (revision and citation target bindings); bodies (exact '
        'predecessor/successor wording, up to 32 bodies per page); provenance (workspace, origin, stored metadata '
        'and continuity). Passage: context (surrounding indexed passages), hashes (identities), occurrence '
        '(source occurrence details), scores. Keep include '
        'unchanged when continuing. For a doc_ or links: true leave it empty. Duplicates or names from the '
        'other lane are invalid_request.'
    ))] = (),
    cursor: Annotated[str | None, Field(description=(
        'The preceding reply\'s cursor; with links: true, links.cursor. Keep id and include unchanged. '
        'Omit to start. Events, lineage and bodies share one cursor; finished sections do not restart.'
    ))] = None,
    links: Annotated[bool, Field(description=(
        "List the item's connections instead of its evidence."
    ))] = False,
    history: Annotated[bool, Field(description=(
        'With links only: include retired memories and archived sources. Keep unchanged when continuing.'
    ))] = False,
    workspaces: Annotated[Workspaces, Field(description=(
        'With links only: whose documents count, `current` (default: the request\'s own workspace, '
        'which the reply names in `workspace`), `all`, or a list of exact workspace names. Broaden only for a '
        'reason in the task; an empty result alone is not one.'
    ))] = 'current',
    ctx: Context | None = None,
) -> InspectionPacket:
    """Read exact evidence and state by id.

    A retained memory returns its full body even when superseded; no include
    or cursor needed. It shows origin, dates, labels, citations and active notes.
    Copy `memory_revision` into edits; notes also use
    `annotation_event_id` and `annotation_revision`, citations use
    `citations_revision`. Owned memory adds tier and lifecycle.
    `current` describes retained state, not truth.
    `correction` separates immediate `replaced_by` from resolved `current_id`;
    reasons and dates identify events. `support` names known citation
    problems and their repair route, or says the lookup was unavailable.

    Correction/source context may appear automatically when it fits.
    `more` lists omitted sections. include=["bodies"] expands related records,
    also directly inspectable by id. These page
    up to 32 whole bodies toward 24,000 bytes including the cursor;
    an oversized body comes alone. Additions may require a restart.
    Events, lineage and bodies share one cursor; keep include unchanged
    until it is absent. Lineage pages include merge branches; changed relationships
    refuse the cursor. Imported history is source-owned.

    A `corp_` shows its indexed text and source dates. A `doc_` pages the indexed
    file or heading subtree within 24,000 bytes: concatenate content in
    offset_chars order; original_chars is the full length and shortened marks a
    fragment. Changed text refuses the cursor. Records files have no document
    text: inspect their passages instead.

    Sources are snapshots; check live files when currency matters.
    Archived sources say archived: true. Dates, hashes and labels establish
    neither currency nor truth; unknown facts stay absent or null.

    With links: true, instead page through up to 32 connections with citation
    status and unavailable-target reasons; citations name their body or note
    owner. history=true admits retired roots and archived sources for this view.
    explore_link follows the connections.
    Missing or removed ids refuse; similar content is never substituted.
    No lifecycle credit or model.
    """

    from daecore.evidence_identity import AmbiguousEvidenceReference, EvidenceIdentityError
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.evidence_inspection import (
        DocumentTextUnavailable,
        InvalidContinuation,
        StaleEvidenceReference,
    )
    from daecore.retrieval.contracts import (
        RetrievalContractError,
        RetrievalRequest,
    )
    from daecore.server.lifecycle import get_context
    from daecore.server.reads.inspection import read_inspection_extras
    from daecore.server.reads.inspection_pages import InspectionPager
    from daecore.server.reads.pagination import PageError
    from daecore.server.reads.service import InspectionUnavailable, execute_inspection
    from daecore.server.reply_contracts import IncludeError, validate_include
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
        return _inspect_links(id, cursor=cursor, workspaces=workspaces, history=history, ctx=ctx, started=t0,
                              memory_revision=memory_revision)
    if history:
        return refused('history applies only with links: true', 'use links=true to inspect historical connections')
    failure = None
    retryable = False
    extras = None

    try:
        pager = InspectionPager(id, sections, cursor)
        request = RetrievalRequest.inspect(id, include_bodies=pager.include_bodies, cursor=pager.events_cursor)
    except PageError as exc:
        request = None
        failure = (exc.code, str(exc), 'call inspect again without a cursor')
        hits = 0
    except RetrievalContractError as exc:
        request = None
        failure = ('invalid_id', str(exc), _INVALID_ID_ACTION)
        hits = 0
    try:
        if request is not None:
            from daecore.time_utils import calendar as process_calendar

            calendar = process_calendar()
            payload = execute_inspection(
                request, show=calendar.show, lineage_after=pager.lineage_after,
            ).response.inspection or {}
            require_observed_revision((payload.get('record') or {}).get('memory_revision'), memory_revision)
            extras = read_inspection_extras(payload, serving=get_context())
            hits = 1
    except MemoryRevisionError as exc:
        failure = (exc.code, str(exc), 'read the bare memory id again before deciding')
        hits = 0
    except InspectionUnavailable as exc:
        failure = ('inspection_unavailable', str(exc), 'retry shortly')
        retryable = True
        hits = 0
    except DocumentTextUnavailable as exc:
        failure = ('document_text_unavailable', str(exc), 'inspect a returned passage from this file')
        hits = 0
    except InvalidContinuation as exc:
        failure = ('invalid_cursor', str(exc), 'call inspect again without a cursor')
        hits = 0
    except AmbiguousEvidenceReference as exc:
        failure = ('ambiguous_id', str(exc), _AMBIGUOUS_ACTION)
        hits = 0
    except (EvidenceIdentityError, StaleEvidenceReference) as exc:
        code, action = _id_refusal(exc)
        failure = (code, str(exc), action)
        hits = 0
    except RetrievalContractError as exc:
        failure = ('inspection_invalid', str(exc), 'run daecore doctor')
        hits = 0
    except MemoryStoreIntegrityError:
        if not read_posture.active():
            logger.exception('inspect memory history is unreadable')
        failure = ('memory_store_integrity', 'Stored memory history could not be read.', 'run daecore doctor')
        hits = 0
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if failure is None:
        # The default view leaves delivery history out; a read that failed is
        # unknown, not empty, so it is reported wherever the history is.
        unread = (payload.get('delivered_queries') or {}).get('unavailable') is True
        notices = ['delivered_queries_unavailable'] if unread else []
        if (payload.get('context') or {}).get('unavailable'):
            notices.append('source_context_unavailable')
        result = inspection_result(outcome='served', duration_ms=elapsed_ms, inspection=payload,
                                   notices=tool_notices(notices))
        result.view = ReplyView(include=sections, inspection=extras, calendar=calendar)
        try:
            pager.pack(result)
        except PageError as exc:
            action = ('inspect a returned passage from this file' if exc.code == 'document_text_unavailable'
                      else 'call inspect again without a cursor')
            failure = (exc.code, str(exc), action)
    if failure is not None:
        code, error, action = failure
        # Only a store that cannot serve the read, or a read that breaks its own
        # contract, is Daecore's failure.
        result = inspection_result(outcome='error' if code in _DAECORE_FAILURES else 'refused', ok=False,
                                   code=code, error=error, action=action, duration_ms=elapsed_ms,
                                   retryable=retryable)
    result.audit = {'records_read': hits}
    return result


def _inspect_links(reference, *, cursor, workspaces, history, ctx, started, memory_revision):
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
                                 store=get_context().memory_store(prepare=False), access=access, history=history)
            require_observed_revision(page['of'].get('memory_revision'), memory_revision)
        except MemoryRevisionError as exc:
            failure = ('refused', exc.code, str(exc), 'read the bare memory id again before deciding')
        except LinkReadError as exc:
            retryable = exc.retryable
            restart = exc.code in ('invalid_cursor', 'cursor_stale')
            failure = ('refused' if restart else 'error', exc.code, str(exc),
                       'call inspect again without a cursor' if restart else 'retry shortly')
        except AmbiguousEvidenceReference as exc:
            failure = ('refused', 'ambiguous_id', str(exc), _AMBIGUOUS_ACTION)
        except WalkRootError as exc:
            failure = ('refused', exc.code, str(exc), 'use an id a read tool returned')
        except EvidenceIdentityError as exc:
            code, action = _id_refusal(exc)
            failure = ('refused', code, str(exc), action)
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
