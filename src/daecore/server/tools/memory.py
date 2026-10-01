"""Owned-memory remember tool.

Patchable parent-module helpers are resolved through the module at call time
so patch.object(server, ...) in tests works. The @mcp.tool(structured_output=False) decorator fires
at import time using the `mcp` instance created early in daecore.server.
"""
from __future__ import annotations

import logging
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.memory.canonical.errors import MemoryWriteTimeError
from daecore.server.application import mcp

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
    remember_packet,
)
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import Citations, Model
from daecore.server.tools._evidence import corpus_citation_resolver

logger = logging.getLogger(__name__)

def _remember_failed(code: str, text: str, *, retryable: bool = False):
    """A refusal or failure in the same JSON package, with ``isError`` set."""
    message = text.split(': ', 1)[1] if text.startswith(('ERROR: ', 'REFUSED ')) else text
    return PendingToolResult(remember_packet(
        outcome='refused' if text.startswith('REFUSED') else 'error', ok=False, code=code, error=message,
        retryable=retryable, duration_ms=0,
    ))


@mcp.tool(structured_output=False)
@mcp_tool_guard('remember')
def remember(
    content: Annotated[str, Field(description=(
        'The memory body: coherent free-form prose, leading with the claim, then its reason and any condition '
        'that limits it; add a date only when the decision predates the write.'
    ))],
    model: Model,
    citations: Citations = None,
    ctx: Context | None = None,
) -> RememberPacket:
    """Save a settled decision or verified finding that future work would reuse.

    Save it once it settles: what is true or decided, why, and any condition
    that limits it. Keep proposals and variants still being weighed in the
    conversation, and save the conclusion, not each draft that would later
    need correcting. Act in the same turn when the user asks to save
    something, when work must be handed to a later session, or when a point
    settles; a write deferred to the end of a session is the one that never
    happens. Being in this conversation does not make information unworthy
    of memory: the conversation ends. Skip transient progress, guesses, and
    what memory or the cited sources already say.

    No recall is required first. Exact repeats reuse their ID; similar text
    is saved separately with a possible-duplicate hint. To change
    stored knowledge use `annotate_memory` (added context),
    `supersede_memory` (a wrong core claim) or `merge_memories` (actual
    duplicates) rather than writing a contradiction.

    One decision or finding per call: a bundle can only be corrected whole.
    A handoff records what a later session must know to continue (state,
    open decisions, next step), not a narrative of the session. Free-form
    prose is sufficient: the server classifies it and manages its lifecycle,
    so add no type tags and make no calls to earn usage credit. Recall
    preserves selected passages; any cut to fit is marked. Cite what a point
    rests on (files, headings, passages, memories) so a later change to it
    reaches this memory, and store what those do not already say.

    Returns `outcome` `created` or `reaffirmed` (the same text was already
    saved), the memory's short `id`, its `citations_revision` for update_citations,
    and `notices` for what is still pending. A `similar_memory` notice suggests
    an item to inspect; it never merges claims. An identical retry within an
    hour replays the committed result (`retry.replayed`);
    `mutation_outcome_unconfirmed` or `mutation_in_progress` means retry the
    identical call, and other refusals name what to fix.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.records.citations import CitationError, normalize_citation_inputs
    from daecore.memory.records.remember import RememberWriteResult
    from daecore.memory.store import MemoryStoreWriteError

    agent_runtime, agent_session = extract_agent_attribution(ctx)
    try:
        declared = declared_model(model)
    except InvalidModelDeclaration as exc:
        return _remember_failed('invalid_model', f'REFUSED [invalid_model]: {exc}')
    try:
        requested_citations = normalize_citation_inputs(citations)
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
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    if isinstance(prepared, MemoryActionRefusal):
        return _remember_failed(prepared.code, prepared.as_text())
    assert prepared.content is not None

    try:
        outcome = store.remember(
            prepared.content,
            workspace_id=prepared.workspace_id,
            producer_id=prepared.producer_id,
            client=declared_client(agent_runtime),
            model=declared,
            session=agent_session,
            citations=requested_citations,
            corpus_resolver=corpus_citation_resolver(requested_citations),
        )
        if not isinstance(outcome, RememberWriteResult):
            raise TypeError("remember engine did not return a typed result")
    except (CitationError, MemoryWriteTimeError) as exc:
        if exc.retryable:
            return _remember_failed(exc.code, f'ERROR: {exc}', retryable=True)
        return _remember_failed(exc.code, f'REFUSED [{exc.code}]: {exc}')
    except (MemoryStoreWriteError, StoreAccessBusyError, OSError) as e:
        return _remember_failed('write_not_persisted', f"ERROR: memory write was not persisted: {e}",
                                retryable=isinstance(e, StoreAccessBusyError))
    except (TypeError, ValueError) as e:
        return _remember_failed('invalid_request', f"ERROR: {e}")

    return _remember_result(outcome, notices=_uncited_files_notices(outcome))


def _uncited_files_notices(outcome) -> list[dict]:
    """The nudge for a new memory whose text names files of its workspace but
    cites none. The index is read only for a body that writes links; a check
    that cannot run is logged and leaves the nudge out, since the memory is
    saved either way."""
    from daecore.memory.records.remember import RememberDisposition
    from daecore.server.notices import tool_notice
    from daecore.server.search.links import mentions_uncited_files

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


def _remember_result(outcome, *, notices=()):
    """One projection of a committed write into its compact agent response,
    with any ``notices`` about the saved memory."""
    from daecore.memory.records.remember import ClassificationState
    from daecore.server.notices import tool_notices

    stored = outcome.record
    notices = [*tool_notices(outcome.warnings), *notices]
    if outcome.similar_memory_id is not None:
        notices.append({'code': 'similar_memory', 'memory_id': outcome.similar_memory_id, 'message':
                        'Saved separately. Inspect this possible duplicate; merge equivalent claims '
                        'or supersede an outdated one when appropriate.'})
    if outcome.workspace_id is None:
        notices.append({'code': 'workspace_unattributed', 'message':
                        'Saved without workspace attribution; the request directory is not registered.'})
    if outcome.classification is ClassificationState.PENDING:
        notices.extend(tool_notices(['classification_pending']))
    elif outcome.classification is ClassificationState.UNAVAILABLE:
        notices.append({'code': 'classification_unavailable', 'message':
                        'Memory saved without current classification. Run daecore memory reclassify to repair it.'})
    from daecore.memory.records.citations import citations_revision_for

    return PendingToolResult(remember_packet(
        outcome=outcome.disposition.value, duration_ms=0,
        memory_id=stored.id, citations_revision=citations_revision_for(stored) if stored.is_owned else None,
        notices=notices,
    ))


def _citations_failed(code: str, message: str, *, memory_id: str | None = None, refused: bool = True,
                      retryable: bool = False):
    return PendingToolResult(citations_packet(
        outcome='refused' if refused else 'error', ok=False, code=code, error=message,
        retryable=retryable, duration_ms=0, memory_id=memory_id,
    ))


@mcp.tool(structured_output=False)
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
    add: Citations = None,
    remove: Annotated[list[str] | None, Field(description=(
        "`edge_` ids of this memory's citations to retract, as inspect shows them. Omitted, null or [] removes nothing."
    ))] = None,
    ctx: Context | None = None,
) -> CitationsPacket:
    """Add, remove or renew selected citations on one current owned memory.

    Use when a memory's body is still right but the evidence behind it
    changed: a source was found or corrected, or should no longer be cited.
    It edits links only; the body, creator, classification, lifecycle and
    notes stay as they were. Change the text with `supersede_memory`; edit
    a note's citations with `annotate_memory`. Imported and source evidence
    cannot be edited here.

    `add` and `remove` are lists. Omitted, null or [] changes nothing on that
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
    when a lost response's change is still in force. `citations_revision_stale`
    means another change came first: inspect the memory for the current token
    and decide again. An identical retry within an hour replays the committed
    result (`retry.replayed`); `mutation_outcome_unconfirmed` or
    `mutation_in_progress` means retry the identical call. Other refusals,
    such as a citation target that is not current, name what to fix.
    """

    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        require_kind,
    )
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.records.citations import (
        CITATION_DELTA_MAX,
        CitationError,
        normalize_citation_inputs,
    )
    from daecore.memory.reference import resolve_record_reference
    from daecore.memory.store import MemoryStoreWriteError

    if not isinstance(id, str) or not id.strip():
        return _citations_failed('invalid_request', 'id must be a non-empty memory id.', refused=False)
    try:
        parsed = require_kind(id.strip(), EvidenceKind.MEMORY, operation='update_citations')
        memory_id = parsed.text if parsed.is_canonical else resolve_record_reference(
            get_context().memory_store(), parsed.text, expected=EvidenceKind.MEMORY, operation='update_citations',
        )
    except EvidenceIdentityError as exc:
        return _citations_failed('invalid_request', str(exc), refused=False)
    if not isinstance(citations_revision, str) or not citations_revision.strip():
        return _citations_failed('invalid_request', 'citations_revision must be the current token.', memory_id=memory_id, refused=False)
    try:
        declared = declared_model(model)
    except InvalidModelDeclaration as exc:
        return _citations_failed('invalid_model', str(exc), memory_id=memory_id)
    try:
        additions = normalize_citation_inputs(add)
    except CitationError as exc:
        return _citations_failed(exc.code, str(exc), memory_id=memory_id)
    removals: list[str] = []
    for edge in remove or []:
        try:
            parsed = require_kind(str(edge).strip(), EvidenceKind.EDGE, operation='update_citations')
            # Resolve under the writer lock and revision check. A lost
            # response may name a citation the proven earlier change removed.
            removals.append(parsed.text)
        except EvidenceIdentityError as exc:
            return _citations_failed('invalid_citation', str(exc), memory_id=memory_id)
    if len(additions) + len(removals) > CITATION_DELTA_MAX:
        return _citations_failed(
            'citation_limit', f'at most {CITATION_DELTA_MAX} additions and removals per request.',
            memory_id=memory_id,
        )
    agent_runtime, agent_session = extract_agent_attribution(ctx)
    store = get_context().memory_store()
    try:
        result = store.update_citations(
            memory_id, citations_revision=citations_revision.strip(), add=additions, remove=tuple(removals),
            corpus_resolver=corpus_citation_resolver(additions),
            client=declared_client(agent_runtime), model=declared, session=agent_session,
        )
    except (CitationError, MemoryWriteTimeError) as exc:
        return _citations_failed(exc.code, str(exc), memory_id=memory_id,
                                 refused=not exc.retryable, retryable=exc.retryable)
    except (MemoryStoreWriteError, StoreAccessBusyError, OSError) as exc:
        return PendingToolResult(citations_packet(
            outcome='error', ok=False, code='write_not_persisted', error=str(exc),
            retryable=isinstance(exc, StoreAccessBusyError), duration_ms=0, memory_id=memory_id,
        ))
    return PendingToolResult(citations_packet(
        outcome=result['outcome'], duration_ms=0, memory_id=memory_id,
        citations_revision=result['revision'], added=result['added'], removed=result['removed'],
        reasserted=result['reasserted'],
    ))
