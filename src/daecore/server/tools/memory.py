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
from daecore.server.tools._arguments import CitationList, Citations, MemoryRevision, Model, Readopt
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
    """Save information worth retaining for future conversations: user facts,
    preferences, events, plans, decisions and verified findings. State who it
    concerns, when it applies, why, and its source. Distinguish reports from verification.

    Save in the same turn when a point settles, the user asks, or another
    session must continue. Unsettled proposals stay in the conversation.
    Skip transient progress, guesses and information already retained.
    Free-form prose is sufficient. One fact or decision per call: a bundle can only be corrected
    whole. A handoff keeps continuing state, open decisions and next steps.

    Correct existing memory with annotate_memory for added context,
    correct_memory to replace or retire a wrong claim or merge true duplicates.
    An exact current repeat reaffirms it. An exact retired repeat refuses
    with retirement details and, when eligible, retirement_revision. Review them
    before supplying readopt and a new reason. A current replacement must be
    superseded or merged explicitly. Readoption records a new adoption;
    revert_correction only cancels an accidental correction.

    Recall preserves selected passages and marks any cut. Cite supporting files,
    headings, passages or memories so later changes
    can surface. Daecore classifies saved text and manages lifecycle; no type
    tags or calls made just to earn credit are needed.

    Returns outcome created, reaffirmed or readopted, short id,
    memory_revision and citations_revision. Readoption adds adoption_event_id:
    an audit handle, not an undo target. outgoing_links lists up to five citations
    and written links, with more and an inspection route; mentions are not
    evidence. New memories list up to three related_memories, with their
    similarity, for comparison; a near_duplicate notice flags a nearly
    identical one without merging. Neither establishes duplication.
    Notices report attention needed. An identical retry within an hour
    replays the commit (retry.replayed) with current link visibility.
    Errors say whether to retry or what to fix.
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
    # An engine that breaks its own contract is Daecore's failure, never the request's.
    if not isinstance(outcome, RememberWriteResult):
        raise TypeError("remember engine did not return a typed result")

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


def _memory_only_home() -> bool:
    """Whether the registry is readable and holds no workspace: memory alone is the normal setup there."""
    from daecore.server.scoping import load_registry_or_none

    try:
        registry = load_registry_or_none()
    except Exception:  # noqa: BLE001 - a registry that must be renamed is not a memory-only setup
        return False
    return registry is not None and not registry.workspaces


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
    if outcome.workspace_id is None and not _memory_only_home():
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
    ctx: Context | None = None,
) -> CitationsPacket:
    """Add, remove or renew selected citations on one current owned memory.

    Use when a memory's body is still right but the evidence behind it
    changed: a source was found or corrected, or should no longer be cited.
    Supply both the parent's reviewed `memory_revision` and its
    `citations_revision`. It edits links only; the body, creator, classification, lifecycle and
    notes stay as they were. Change the text with `correct_memory`; edit
    a note's citations with `annotate_memory`. Imported and source evidence
    cannot be edited here.

    `add` and `remove` are lists. Omitted or [] changes nothing on that
    side; an empty request is refused. Citations you do not mention stay.
    To replace evidence, remove its old `edge_` id and add the replacement
    together: all changes succeed or none do. At most 32 changes per call
    and 32 active citations; never add and remove the same citation at once.
    Adding an existing citation renews its recorded support. Verify the
    evidence first; corpus targets use indexed snapshots, not a live source
    check. Renewal cannot prove the source's claims. Retracting removes only
    the link.

    Returns `outcome` `updated` with the new full `citations_revision` and the
    `edge_` ids `added`, `removed` and `reasserted`, or `already_applied`
    when a lost response's change is still in force and the parent token is current. `citations_revision_stale`
    means another change came first; its message names the current token, and
    inspect shows what changed, so decide again. An identical retry within an
    hour replays the committed result (`retry.replayed`); errors and refusals
    say whether to retry or what to fix.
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
    if len(additions) + len(removals) > CITATION_DELTA_MAX:
        return _citations_failed(
            'citation_limit', f'at most {CITATION_DELTA_MAX} additions and removals per request.',
        )
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    store = get_context().memory_store()
    try:
        result = store.update_citations(
            memory_id, citations_revision=citations_revision.strip(), memory_revision=memory_revision,
            add=additions, remove=tuple(removals),
            corpus_resolver=corpus_citation_resolver(additions),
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
        reasserted=result['reasserted'],
    ))
