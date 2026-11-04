"""Remember and citation-edit MCP tools."""
from __future__ import annotations

import logging
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
from daecore.memory.canonical.errors import MemoryRetiredError, MemoryWriteTimeError
from daecore.memory.correction import CorrectionError
from daecore.memory.records.revisions import MemoryRevisionError

# mcp is bound before tools is imported
from daecore.server.attribution import (
    InvalidModelDeclaration,
    declared_client,
    declared_model,
    extract_agent_attribution,
    memory_producer_id,
)
from daecore.server.lifecycle import get_context
from daecore.server.mutations import mutation_workspace
from daecore.server.packets import (
    CitationsPacket,
    PendingToolResult,
    RememberPacket,
    citations_packet,
    exception_outcome,
    failure_text,
    memory_neighbors,
    remember_packet,
)
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import (
    CitationEdits,
    CitationList,
    Citations,
    MemoryRevision,
    Model,
    Readopt,
)
from daecore.server.tools._evidence import corpus_citation_resolver

logger = logging.getLogger(__name__)

def _remember_failed(code: str, text: str, *, retryable: bool = False, retirement: dict | None = None):
    """A refusal or failure in the same JSON package, with ``isError`` set."""
    message = text.split(': ', 1)[1] if text.startswith(('ERROR: ', 'REFUSED ')) else text
    return PendingToolResult(remember_packet(
        outcome='refused' if text.startswith('REFUSED') else 'error', ok=False, code=code, error=message,
        retryable=retryable, duration_ms=0, retirement=retirement,
    ))


@mcp_tool_guard('remember')
def remember(
    content: Annotated[str, Field(description=(
        'The memory body: coherent free-form prose, leading with the claim, then its reason and any condition '
        'that limits it. Include event or applicability dates, including future plans; Daecore records the write time.'
    ))],
    model: Model,
    citations: CitationList = (),
    readopt: Annotated[Readopt | None, Field(description=(
        'Deliberately make exact retained wording current again after reviewing its retirement. '
        'Omit it for ordinary saves. A current replacement requires correct_memory instead.'
    ))] = None,
    ctx: Context | None = None,
) -> RememberPacket:
    """Save one durable fact, decision, preference, plan or verified finding as
    memory for future sessions, with citations to its sources. Returns the
    memory's id and edit tokens, and related memories to compare.

    Use in the same turn when a point settles, the user asks you to keep
    something, or work will continue in a later session. Use evidence
    already available: search first only when a material gap remains about
    the claim or a related memory. Skip guesses and unsettled proposals. Not
    for changing what is saved: a wrong or duplicated claim takes
    `correct_memory`, added context on a claim that still holds
    `annotate_memory`, and changed evidence `update_citations`.

    What to save: what only this conversation knows, such as a decision and
    its reason, a preference, a lesson or a dated observation. Memory is not
    a task log: the progress, status and next steps of work in hand stay in
    its own record (files, version control, a plan document). When a source
    a later session can read keeps a value current, such as a version number
    in code, name where it lives instead of copying the value; a copy goes
    stale unnoticed. For work that continues later, save the decisions,
    constraints and open questions it will need, each on its own.

    Effective use: save one settled insight per call, citing the files,
    headings, passages or memories it rests on, so later changes to them
    surface as support flags. Then compare the reply's `related_memories` and
    any `near_duplicate` notice: if one states the same fact, merge them with
    `correct_memory`; neither establishes duplication by itself.
    Daecore classifies saved text and manages
    lifecycle; no type tags or calls made just to earn credit are needed.

    Arguments: `content` (required): at most 200 KiB of free-form prose
    leading with the claim, then who it concerns, why, any limiting
    condition, and event or applicability dates, future plans included;
    Daecore records the write time. Distinguish what was reported from what
    was verified. One fact or decision per call: a bundle can only be
    corrected whole, so leave out details that will change before the
    decision does. `model` (required): the model making the change, as your
    request, session or instructions name it, or null when nothing names it;
    never a guess. `citations` (default none): up to 32 objects, each a
    `target_id` a read tool returned (`mem_`, `imp_`, `corp_` or `doc_`), an
    optional `source_quote` occurring exactly once in `content`, and an
    optional `target_quote` from the source. `readopt` (default none): only
    to make exact retired wording current again, with its
    `retirement_revision` and a new `correction_reason`.

    Reading the reply: `outcome` is `created`, `reaffirmed` (an exact current
    repeat) or `readopted`, with the short `id`, `memory_revision` and
    `citations_revision` that later edits take. Readoption adds
    `adoption_event_id`: an audit handle, not an undo target. `outgoing_links`
    lists up to five citations and written links; mentions are not evidence.
    New memories list up to three `related_memories` with their similarity;
    one with notes carries `annotations` counting them, read with `inspect`.
    Recall preserves selected passages and marks any cut. An identical retry
    within an hour replays the committed result (`retry.replayed`).

    Refusals: exact retired wording (`memory_retired`): review the retirement
    details it returns, then pass `readopt` with its `retirement_revision` and
    a new reason, or save different wording. A current replacement exists
    (`current_replacement_required`): correct that memory with
    `correct_memory` instead. A quote missing from its text or repeated in it
    (`quote_not_found`, `ambiguous_quote`), or a citation target that is
    unavailable: fix or drop that citation. `invalid_model`: pass the model as
    named, or null. Errors say whether a retry can help.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.records.citations import CitationError, normalize_citation_inputs
    from daecore.memory.records.remember import ReadoptionIntent, RememberWriteResult
    from daecore.memory.store import MemoryStoreWriteError
    from daecore.time_utils import calendar as process_calendar

    calendar = process_calendar()
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    try:
        declared = declared_model(model)
    except InvalidModelDeclaration as exc:
        return _remember_failed('invalid_model', f'REFUSED [invalid_model]: {exc}')
    try:
        requested_citations = normalize_citation_inputs(None if citations is None else list(citations))
    except CitationError as exc:
        return _remember_failed(exc.code, f'REFUSED [{exc.code}]: {exc}')
    # Write provenance comes from the SAME per-request working directory the
    # transport stamps for recall. The daemon is a singleton serving concurrent
    # sessions from different checkouts; anything resolved outside this request
    # -- at drain time, or from a shared pointer -- attributes the write to
    # whichever session happened to run last. A request whose directory names
    # no registered workspace stores the memory unattributed, visibly.
    resolved_workspace_id = mutation_workspace(ctx)

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.REMEMBER,
        store=store,
        content=content,
        workspace_id=resolved_workspace_id,
        producer_id=memory_producer_id(agent_runtime),
    )
    if isinstance(prepared, MemoryActionRefusal):
        return _remember_failed(prepared.code, prepared.as_text())
    assert prepared.content is not None

    try:
        intent = None
        if readopt is not None:
            if not isinstance(readopt, dict) or set(readopt) != {'retirement_revision', 'correction_reason'}:
                raise ValueError('readopt requires exactly retirement_revision and correction_reason')
            intent = ReadoptionIntent(**readopt)
        outcome = store.remember(
            prepared.content,
            workspace_id=prepared.workspace_id,
            producer_id=prepared.producer_id,
            client=declared_client(agent_runtime),
            model=declared,
            session=agent_session,
            citations=requested_citations,
            corpus_resolver=corpus_citation_resolver(requested_citations),
            readopt=intent,
        )
    except (CitationError, MemoryRetiredError, MemoryWriteTimeError) as exc:
        if exception_outcome(exc) == 'error':
            return _remember_failed(exc.code, f'ERROR: {failure_text(exc, calendar)}', retryable=exc.retryable)
        return _remember_failed(exc.code, f'REFUSED [{exc.code}]: {failure_text(exc, calendar)}',
                                retirement=getattr(exc, 'retirement', None))
    except MemoryRevisionError as exc:
        return _remember_failed(exc.code, f'REFUSED [{exc.code}]: {exc}')
    except CorrectionError as exc:
        code = getattr(exc, 'code', 'readoption_ineligible')
        return _remember_failed(code, f'REFUSED [{code}]: {exc}')
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (MemoryStoreWriteError, OSError) as e:
        return _remember_failed('write_not_persisted', f"ERROR: memory write was not persisted: {e}")
    except (TypeError, ValueError) as e:
        return _remember_failed('invalid_request', f"REFUSED [invalid_request]: {e}")
    # A writer that breaks its own contract is Daecore's failure, never the request's.
    if not isinstance(outcome, RememberWriteResult):
        raise TypeError("the memory writer did not return a typed result")

    return _remember_result(outcome, calendar=calendar, notices=_uncited_files_notices(outcome))


def _uncited_files_notices(outcome) -> list[dict]:
    """The nudge for a new memory whose text names files of its workspace but
    cites none. The index is read only for a body that writes links; a check
    that cannot run is logged and leaves the nudge out, since the memory is
    saved either way."""
    from daecore.memory.records.remember import RememberDisposition
    from daecore.server.notices import tool_notice
    from daecore.server.reads.links import mentions_uncited_files

    if outcome.disposition is not RememberDisposition.CREATED or outcome.workspace_id is None:
        return []
    try:
        mentioned = mentions_uncited_files(
            outcome.record, workspace_id=outcome.workspace_id,
            searcher=lambda: get_context().searcher(allow_build=False),
        )
    except Exception:  # noqa: BLE001 - a nudge; the saved memory stands without it
        logger.warning('the uncited-files check could not run', exc_info=True)
        return []
    return [tool_notice('files_mentioned_uncited')] if mentioned else []


def _remember_result(outcome, *, calendar, notices=()):
    """One projection of a committed write into its compact agent response,
    with any ``notices`` about the saved memory."""
    from daecore.server.notices import tool_notices

    stored = outcome.record
    notices = [*tool_notices(outcome.warnings), *notices]
    if outcome.similar_memory_id is not None:
        notices.append({'code': 'similar_memory', 'memory_id': outcome.similar_memory_id, 'message':
                        'Saved separately. Inspect this possible duplicate; merge equivalent claims '
                        'or supersede an outdated one when appropriate.'})
    from daecore.server.scoping import memory_only_home

    if outcome.workspace_id is None and not memory_only_home():
        notices.append({'code': 'workspace_unattributed', 'message':
                        'Saved without workspace attribution; the request directory is not registered.'})
    from daecore.memory.records.citations import citations_revision_for

    return PendingToolResult(remember_packet(
        outcome=outcome.disposition.value, duration_ms=0,
        memory_id=stored.id, memory_revision=outcome.memory_revision,
        citations_revision=citations_revision_for(stored) if stored.is_owned else None,
        adoption_event_id=outcome.adoption_event_id,
        notices=notices, neighbors=memory_neighbors(outcome.neighbors, outcome.neighbor_closeness, calendar=calendar),
    ))


def _citations_failed(code: str, message: str, *, refused: bool = True, retryable: bool = False):
    return PendingToolResult(citations_packet(
        outcome='refused' if refused else 'error', ok=False, code=code, error=message,
        retryable=retryable, duration_ms=0,
    ))


@mcp_tool_guard('update_citations')
def update_citations(
    id: Annotated[str, Field(description=(
        'The current owned `mem_` memory to change; the short form shown or a unique prefix of at least 8 '
        'characters works.'
    ))],
    citations_revision: Annotated[str, Field(description=(
        "The full token inspect or the memory's last write returned for its current citation set."
    ))],
    model: Model,
    memory_revision: MemoryRevision,
    add: Citations = None,
    remove: Annotated[list[str] | None, Field(description=(
        "`edge_` ids of this memory's citations to retract, as inspect shows them. Omitted or [] removes nothing."
    ))] = None,
    edit: CitationEdits = None,
    ctx: Context | None = None,
) -> CitationsPacket:
    """Add, edit, remove or renew citations on one current owned memory
    without changing its text: attach newly found evidence, repoint one whose
    source changed or moved, or drop one that should no longer count.

    Use when a memory's claim still holds but the evidence behind it changed,
    including after a `support` flag from recall, browse, inspect or health.
    Not for wrong text (`correct_memory`), or imported and document
    evidence, which changes at its source. It edits links only; the
    body, creator, classification, lifecycle and notes stay as they were.

    Effective use: read the memory's claim, unless already reviewed, and the
    cited source first; indexed targets are snapshots, not a live check. If
    the claim no longer holds, correct it with `correct_memory` instead. To
    repair a flagged citation, edit it: its `edge_` id with the target and
    quotes it should have now. An unchanged edit, or re-adding a citation,
    renews its recorded support, which still cannot prove the source's
    claims. All changes in one call apply or none do. Citations you do not
    mention stay; removing one retracts only the link.

    Arguments: `id` (required): the current owned `mem_` memory; the short
    form or a unique prefix of at least 8 characters works. `memory_revision`
    and `citations_revision` (both required): the full tokens the memory's
    last read or write returned; a `support` repair block carries both.
    `model` (required): the model making the change, as your request, session
    or instructions name it, or null when nothing names it. `add` (default
    none): up to 32 citation objects: a `target_id` a read tool returned, an
    optional `source_quote` occurring exactly once in the memory's text, and
    an optional `target_quote`. `remove` (default none): `edge_` ids of this
    memory's citations to retract, as a `support` block or inspect shows them.
    `edit` (default none): up to 32 objects, each an `edge_id` of this
    memory's citations with its new `target_id` and optional quotes, as `add`
    takes them.

    Reading the reply: `outcome` is `updated`, with the new full
    `citations_revision`, the `edge_` ids `added`, `removed` and
    `reasserted`, and `edited`, which pairs each edited citation's old id
    (`from`) with its id now (`to`, the same when renewed); or
    `already_applied` when a lost response's change is still in force and the
    memory token is current. An identical retry within an hour replays the
    committed result (`retry.replayed`).

    Refusals: no `add`, `remove` or `edit` (`empty_request`): name a change.
    An `edge_id` that is not one of this memory's citations
    (`citation_edge_unknown`): copy it from inspect. Another
    change came first (`citations_revision_stale`): the message names the
    current token; inspect what changed, then decide again. A changed memory
    (`memory_changed`): read it again before deciding. Over 32 changes or 32
    active citations: split the call or remove first. A quote missing from the
    text or repeated in it: fix the quote.
    """

    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        require_kind,
    )
    from daecore.memory.records.citations import (
        CITATION_DELTA_MAX,
        CitationError,
        normalize_citation_inputs,
    )
    from daecore.memory.reference import resolve_record_reference
    from daecore.memory.store import MemoryStoreWriteError
    from daecore.time_utils import calendar as process_calendar

    if not isinstance(id, str) or not id.strip():
        return _citations_failed('invalid_request', 'id must be a non-empty memory id.')
    try:
        parsed = require_kind(id.strip(), EvidenceKind.MEMORY, operation='update_citations')
        memory_id = parsed.text if parsed.is_canonical else resolve_record_reference(
            get_context().memory_store(), parsed.text, expected=EvidenceKind.MEMORY, operation='update_citations',
        )
    except EvidenceIdentityError as exc:
        return _citations_failed('invalid_request', f'id: {exc}')
    if not isinstance(citations_revision, str) or not citations_revision.strip():
        return _citations_failed('invalid_request', 'citations_revision must be the current token.')
    try:
        declared = declared_model(model)
    except InvalidModelDeclaration as exc:
        return _citations_failed('invalid_model', str(exc))
    try:
        additions = normalize_citation_inputs(add, field='add')
    except CitationError as exc:
        return _citations_failed(exc.code, str(exc))
    removals: list[str] = []
    for index, edge in enumerate(remove or []):
        try:
            parsed = require_kind(str(edge).strip(), EvidenceKind.EDGE, operation='update_citations')
            # Resolve under the writer lock and revision check. A lost
            # response may name a citation the proven earlier change removed.
            removals.append(parsed.text)
        except EvidenceIdentityError as exc:
            return _citations_failed('invalid_citation', f'remove[{index}]: {exc}')
    replaced: list[str] = []
    for index, change in enumerate(edit or []):
        try:
            edge = change.get('edge_id') if isinstance(change, dict) else None
            replaced.append(require_kind(str(edge).strip(), EvidenceKind.EDGE, operation='update_citations').text)
        except EvidenceIdentityError as exc:
            return _citations_failed('invalid_citation', f'edit[{index}].edge_id: {exc}')
    try:
        # The new form of each edited citation is read exactly as an addition.
        changes = normalize_citation_inputs(
            [{key: value for key, value in change.items() if key != 'edge_id'} for change in edit or []], field='edit',
        )
    except CitationError as exc:
        return _citations_failed(exc.code, str(exc))
    if len(additions) + len(removals) + len(changes) > CITATION_DELTA_MAX:
        return _citations_failed(
            'citation_limit', f'at most {CITATION_DELTA_MAX} additions, removals and edits per request.',
        )
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    store = get_context().memory_store()
    try:
        result = store.update_citations(
            memory_id, citations_revision=citations_revision.strip(), memory_revision=memory_revision,
            add=additions, remove=tuple(removals), edit=tuple(zip(replaced, changes, strict=True)),
            corpus_resolver=corpus_citation_resolver((*additions, *changes)),
            client=declared_client(agent_runtime), model=declared, session=agent_session,
        )
    except (CitationError, MemoryWriteTimeError) as exc:
        return _citations_failed(exc.code, failure_text(exc, process_calendar()),
                                 refused=exception_outcome(exc) == 'refused', retryable=exc.retryable)
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (MemoryStoreWriteError, OSError) as exc:
        return PendingToolResult(citations_packet(
            outcome='error', ok=False, code='write_not_persisted', error=str(exc),
            duration_ms=0,
        ))
    return PendingToolResult(citations_packet(
        outcome=result['outcome'], duration_ms=0, memory_id=memory_id,
        memory_revision=result['memory_revision'],
        citations_revision=result['revision'], added=result['added'], removed=result['removed'],
        reasserted=result['reasserted'], edited=result['edited'],
    ))
