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
from daecore.server.refusals import DOCTOR, InvalidField
from daecore.server.rendering import ReplyView, reply_view
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import InspectSection, Workspaces
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

logger = logging.getLogger(__name__)
# Codes of a read Daecore failed, not one the agent must change.
_DAECORE_FAILURES = frozenset({
    'inspection_unavailable', 'inspection_invalid', 'memory_store_integrity', 'workspace_registry_unavailable',
})


@mcp_tool_guard('inspect', breach_check=True)
def inspect(
    id: Annotated[str, Field(description=(
        'An id a read tool returned: `mem_`, `imp_`, `corp_`, a `doc_` file or heading, or a `corr_` correction. '
        'The short form shown '
        'works, as does any unique prefix of at least 8 characters after the underscore.'
    ))],
    memory_revision: Annotated[str | None, Field(description=(
        'Optional: require the exact memory state returned by an earlier read. If it changed, inspection '
        'refuses rather than substituting another state. Omit to read the current retained instance by id.'
    ))] = None,
    include: Annotated[Sequence[InspectSection], Field(description=(
        'Distinct requested sections; [] requests no explicit expansion. Small useful context may appear '
        'automatically; more names available omitted sections. Memory: events (this page\'s '
        'projected history, total and cursor); delivered_queries (every reply Daecore wrote with it, not proof '
        'the app used it, newest first, with its asking app, rank and whether it was a distinct return); '
        'lineage (paged correction '
        'relationships across the retained component, '
        'including merge branches and the dates and reasons of corrections whose predecessors were forgotten); '
        'hashes (revision and citation target bindings, and an '
        "imported memory's file and piece hashes); bodies (exact "
        'wording of every other memory in its correction history, earlier or later, up to 32 bodies per page); '
        'provenance (workspace, origin, stored metadata and continuity); code_references (every exact missing '
        'code reference, its '
        'workspaces and observation dates, paged). Lineage, bodies and code_references apply '
        'to owned memory only. '
        'Passage: context (the containing section and nearby passages in file order), hashes (identities), occurrence '
        '(source occurrence details). Keep include '
        'unchanged when continuing. For a doc_ or links: true leave it empty. Duplicates or names from the '
        'other lane are invalid_request.'
    ))] = (),
    cursor: Annotated[str | None, Field(description=(
        'The preceding reply\'s cursor. Keep id and include unchanged. Omit to start. Events, lineage, bodies, '
        'delivered_queries and code_references share one cursor; finished sections do not restart.'
    ))] = None,
    body: Annotated[bool, Field(description=(
        "Show the item's own text; false leaves it out. A memory's text comes on its first page only."
    ))] = True,
    links: Annotated[bool, Field(description=(
        "List the item's connections instead of its evidence, up to 32 per page with each citation's status; "
        'retired roots and targets are ordinary items.'
    ))] = False,
    workspaces: Annotated[Workspaces | None, Field(description=(
        'With links only: whose documents count, `current` (default: the request\'s own workspace, '
        'which the reply names in `workspace`), `all`, or a list of exact workspace names. Broaden only for a '
        'reason in the task; an empty result alone is not one.'
    ))] = None,
    ctx: Context | None = None,
) -> InspectionPacket:
    """Read one item by id: a memory's whole body, history, notes, citations
    and edit tokens, or an indexed passage, file or heading.

    Use for exact wording, provenance or edit tokens. Find ids with `recall`, `browse` or `recent_context`; follow
    connections with `explore_link`.

    Effective use: request ["lineage", "bodies"] to see how a memory changed:
    correction reasons, dates and branches, and every other retained wording;
    ["provenance", "events"] for authorship; ["occurrence"] for passage
    location. Follow `cursor`
    until absent; every paged section shares it, and bodies page up to 32 whole records toward 24,000 bytes,
    dated in `body_dates`. links=true lists its citations and written links both ways, followed or
    not; `explore_link` also walks
    replacements and outlines, up to 3 hops.

    Reading the reply:
    - A retained memory's first page returns its whole body even when
      retired, with origin, dates, citations and active notes. Copy
      `memory_revision` into edits; a note edit also names its `note_id`. `state` describes retention, not truth.
    - An imported memory names its `source_path` and `section_path`; a piece
      of a longer file adds `piece`: its `number` of `count` and the
      `previous_id` and `next_id` pieces.
    - A saved memory's first page shows `last_returned_by_recall`, `times_returned_by_recall` and
      `distinct_returns`; `browse` defines them.
    - `correction` separates the immediate `replaced_by` from the resolved
      `current_id`, and its events carry each correction's id and reason.
    - A citation shows `status` unless it is current, the file it cites
      (`target_path`) and `moved_to` when that file probably moved.
      `support` names known citation problems and their repair route, or
      says the lookup was unavailable.
    - `support.code_references.missing` counts written code names no check
      has found since `since`; ["code_references"] lists them with
      spellings, workspaces, dates and exact-move hints. `workspace_offset`
      and `workspaces_total` describe split groups; `total` counts distinct
      references. Check current code before correcting.
    - `watched_files`: up to 32 files the name watch tracks.
    - `more` lists omitted sections.
    - A `corp_` shows its indexed text and document date; a native file's
      `source_document` names its reader, locations and omissions.
      A `doc_` pages the
      indexed file or heading within 24,000 bytes: join `content` in
      `offset_chars` order; `original_chars` is the full length.
    - With links=true, the reply holds `root`, `items` (`kind`, direction,
      `owner` body, note with its `note_id` or document, `edge_id`,
      `status`, unavailable `reason`, `repair`) and `cursor`.
    - A `corr_` id takes no other argument and shows one correction: its
      `operation`, `at`, `reason` and `created_by`; the memories it
      `retired` with their state now; its `replacement` (created, reused or
      reopened); `citations_added` to the replacement; `notes_left` on the
      retired memories; and `undo`: `possible`, `blocked` with up to five
      `blockers` (saved work relying on the replacement among them), or
      `unchecked` with a `note` when that work cannot be read now. One that
      was undone shows `undone` and `undone_at`, without its reason.

    Refusals: a malformed or wrong-kind id (`invalid_id`): copy the id exactly
    from a read reply. Nothing you can read has the id (`not_found`): check it
    and its workspaces against the reply that returned it; if that reply is
    old, recall again. An erased memory is not found too. Nothing current has
    it (`stale_id`): its source changed, so recall again for a current id. An
    ambiguous prefix (`ambiguous_id`): give more characters.
    A repeated section or one from the other lane, or an argument the view
    does not take (`invalid_request`): fix `include` or drop the argument. A cursor whose state changed (`cursor_stale`, `invalid_cursor`):
    start again without it. Similar content is never substituted.

    Sources are snapshots: check live files when currency matters. Dates and
    hashes establish neither currency nor truth. Read-only, and never a
    recall return.
    """

    from daecore.evidence_identity import EvidenceIdentityError
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.evidence_inspection import (
        OWNED_ONLY_SECTIONS,
        InvalidContinuation,
        StaleEvidenceReference,
    )
    from daecore.retrieval.contracts import (
        RetrievalContractError,
        RetrievalRequest,
    )
    from daecore.server.reads.execution import InspectionUnavailable, execute_inspection
    from daecore.server.reads.inspection import read_inspection_extras
    from daecore.server.reads.inspection_pages import InspectionPager
    from daecore.server.reads.pagination import PageError
    from daecore.server.reply_contracts import IncludeError, validate_include
    from daecore.server.scoping import WorkspaceRegistryUnavailable
    t0 = time.perf_counter()

    def refused(error: str, action: str, field: str = 'include'):
        result = inspection_result(outcome='refused', ok=False, code='invalid_request', error=error,
                                   action=action, field=field, duration_ms=(time.perf_counter() - t0) * 1000)
        result.audit = {'records_read': 0}
        return result

    if str(id).strip().startswith('corr_'):
        # A correction has one view; every argument that shapes another view is refused before reading.
        unused = (('include', bool(include)), ('body', not body), ('links', links), ('cursor', cursor is not None),
                  ('memory_revision', memory_revision is not None), ('workspaces', workspaces is not None))
        for name, given in unused:
            if given:
                return refused(f'{name} does not apply to a correction', f'leave {name} out for a corr_ id', name)
        return _inspect_correction(id, started=t0)
    try:
        sections = validate_include('inspect', None if include is None else list(include), id)
    except IncludeError as exc:
        return refused(str(exc), 'name only sections this id accepts')
    # Arguments a view does not take are refused before anything is read.
    if memory_revision is not None and str(id).strip().startswith(('corp_', 'doc_')):
        return refused('memory_revision applies to a memory only', 'leave memory_revision out for a passage or '
                       'document', 'memory_revision')
    if links:
        if include:
            return refused('include does not apply with links: true', 'leave include empty for the link view')
        if not body:
            return refused('body does not apply with links: true', 'leave body out for the link view', 'body')
        return _inspect_links(id, cursor=cursor, workspaces='current' if workspaces is None else workspaces, ctx=ctx,
                              started=t0, memory_revision=memory_revision)
    if workspaces is not None:
        return refused('workspaces applies only with links: true', 'leave workspaces out, or set links: true',
                       'workspaces')
    failure = None
    field = None
    retryable = False
    extras = None

    try:
        pager = InspectionPager(id, sections, cursor, body=body)
        request = RetrievalRequest.inspect(id, include_bodies=pager.include_bodies, cursor=pager.events_cursor)
    except PageError as exc:
        request = None
        failure, field = (exc.code, str(exc)), exc.field
        hits = 0
    except RetrievalContractError as exc:
        request = None
        failure = ('invalid_id', str(exc))
        hits = 0
    try:
        if request is not None:
            from daecore.time_utils import calendar as process_calendar

            calendar = process_calendar()
            execution = execute_inspection(
                request, show=calendar.show, lineage_after=pager.lineage_after, sections=sections,
                delivery_cursor=pager.delivery_cursor, first_page=pager.page is None,
                bodies_after=pager.bodies_after, bodies_limit=pager.bodies_limit,
            )
            payload = execution.response.inspection or {}
            require_observed_revision((payload.get('record') or {}).get('memory_revision'), memory_revision)
            extras = read_inspection_extras(payload, names=execution.project_names)
            hits = 1
    except MemoryRevisionError as exc:
        failure, field = (exc.code, str(exc)), exc.field
        hits = 0
    except InspectionUnavailable as exc:
        failure = ('inspection_unavailable', str(exc))
        retryable = True
        hits = 0
    except WorkspaceRegistryUnavailable as exc:
        failure = (exc.code, str(exc))
        hits = 0
    except InvalidContinuation as exc:
        failure = (exc.code, str(exc))
        hits = 0
    except (EvidenceIdentityError, StaleEvidenceReference) as exc:
        # Each cause carries its own code: malformed, unknown, ambiguous or no longer current.
        failure = (exc.code, str(exc))
        hits = 0
    except RetrievalContractError as exc:
        failure = ('inspection_invalid', str(exc))
        hits = 0
    except MemoryStoreIntegrityError:
        if not read_posture.active():
            logger.exception('inspect memory history is unreadable')
        failure = ('memory_store_integrity', 'Stored memory history could not be read.')
        hits = 0
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if failure is None:
        # The default view leaves delivery history out; a read that failed is
        # unknown, not empty, so it is reported wherever the history is.
        unread = (payload.get('delivered_queries') or {}).get('unavailable') is True
        notices = ['delivered_queries_unavailable'] if unread else []
        if (payload.get('context') or {}).get('unavailable'):
            notices.append('source_context_unavailable')
        # Asked of an imported memory, a section only owned memory has returns nothing; say why.
        if payload.get('lane') == 'mirrored_memory' and sections & set(OWNED_ONLY_SECTIONS):
            notices.append('sections_not_applicable')
        result = inspection_result(outcome='served', duration_ms=elapsed_ms, inspection=payload,
                                   notices=tool_notices(notices))
        result.view = ReplyView(include=sections, body=pager.shows_body, inspection=extras, calendar=calendar)
        try:
            pager.pack(result)
        except PageError as exc:
            failure, field = (exc.code, str(exc)), exc.field
    if failure is not None:
        code, error = failure
        # Only a store that cannot serve the read, or a read that breaks its own
        # contract, is Daecore's failure.
        result = inspection_result(outcome='error' if code in _DAECORE_FAILURES else 'refused', ok=False,
                                   code=code, error=error, field=field, duration_ms=elapsed_ms, retryable=retryable)
    result.audit = {'records_read': hits}
    return result


def _inspect_correction(reference, *, started):
    """One correction as its retained history states it, or the refusal naming why not."""
    from daecore.evidence_identity import EvidenceIdentityError
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.evidence_inspection import inspect_correction
    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
    from daecore.server.lifecycle import get_context
    from daecore.server.reply_views import InspectionExtras
    from daecore.time_utils import calendar as process_calendar

    failure = None
    try:
        payload = inspect_correction(get_context().memory_store(prepare=False), str(reference).strip())
    except EvidenceIdentityError as exc:
        # Malformed, unknown or ambiguous: each cause carries its own code.
        failure = ('refused', exc.code, str(exc))
    except (CorrectionHistoryError, MemoryStoreIntegrityError):
        if not read_posture.active():
            logger.exception('inspect correction history is unreadable')
        failure = ('error', 'memory_store_integrity', 'Stored correction history could not be read.')
    elapsed_ms = (time.perf_counter() - started) * 1000
    if failure is not None:
        outcome, code, error = failure
        result = inspection_result(outcome=outcome, ok=False, code=code, error=error, duration_ms=elapsed_ms)
        result.audit = {'records_read': 0}
        return result
    result = inspection_result(outcome='served', duration_ms=elapsed_ms, inspection=payload)
    result.view = ReplyView(include=frozenset(), inspection=InspectionExtras(), calendar=process_calendar())
    result.audit = {'records_read': 1}
    return result


def _inspect_links(reference, *, cursor, workspaces, ctx, started, memory_revision):
    """One page of the links around one item, or the refusal naming why not."""
    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        require_kind,
    )
    from daecore.server.attribution import request_cwd
    from daecore.server.lifecycle import get_context
    from daecore.server.reads.link_walks import WalkRootError
    from daecore.server.reads.links import LinkReadError, inspect_links, reader_access
    from daecore.storage.database import ReadPoolRetired

    failure = None
    page = None
    notices = []
    retryable = False
    field = None
    try:
        access, notices = reader_access(workspaces, cwd=request_cwd(ctx))
    except LinkReadError as exc:
        retryable, field = exc.retryable, exc.field
        failure = ('error', exc.code, str(exc), None)
    except InvalidField as exc:
        failure = ('refused', exc.code, str(exc), None)
        field = exc.field
    if failure is None:
        try:
            # The same kind gate as the evidence view, so a wrong-kind id is invalid in both.
            require_kind(str(reference), {EvidenceKind.MEMORY, EvidenceKind.IMPORTED, EvidenceKind.CORPUS,
                                          EvidenceKind.DOCUMENT}, operation='link inspection')
            searcher = get_context().searcher(allow_build=False)
            if searcher is None:
                raise LinkReadError('links_unavailable', 'the search index is not available; retry shortly',
                                    retryable=True)
            page = inspect_links(str(reference), cursor=cursor, searcher=searcher,
                                 store=get_context().memory_store(prepare=False), access=access)
            require_observed_revision(page['of'].get('memory_revision'), memory_revision)
        except MemoryRevisionError as exc:
            failure, field = ('refused', exc.code, str(exc), None), exc.field
        except LinkReadError as exc:
            retryable, field = exc.retryable, exc.field
            restart = exc.code in ('invalid_cursor', 'cursor_stale')
            failure = ('refused' if restart else 'error', exc.code, str(exc), None)
        except (WalkRootError, EvidenceIdentityError) as exc:
            failure = ('refused', exc.code, str(exc), None)
        except ReadPoolRetired as exc:
            retryable = True
            failure = ('error', 'retrieval_changed', str(exc), None)
        except (SchemaMismatchError, EmbedderMismatchError):
            raise  # An unusable index refuses every tool with the same index-fault answer.
        except Exception:  # noqa: BLE001 - the refusal names the lane; the log keeps the diagnosis
            if not read_posture.active():
                logger.exception('inspect link view failed')
            # Unlike an index that is briefly unavailable, an unexpected fault needs the operator.
            failure = ('error', 'links_unavailable', 'links could not be read', DOCTOR)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if failure is not None:
        outcome, code, error, step = failure
        return inspection_result(outcome=outcome, ok=False, code=code, error=error,
                                 action=step.action if step else None, by=step.by if step else None,
                                 field=field, duration_ms=elapsed_ms, notices=notices, retryable=retryable)
    # A page's own notices are the reply's, beside those its access gave.
    notices = [*notices, *page.pop('notices', ())]
    result = inspection_result(outcome='served', duration_ms=elapsed_ms, notices=notices, inspection={
        'kind': 'link_inspection', 'lane': 'links', 'links': page,
    })
    result.audit = {'records_read': len(page['items'])}
    result.view = reply_view(workspaces, access.workspaces)
    return result
