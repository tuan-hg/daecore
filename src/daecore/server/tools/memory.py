"""Owned-memory remember tool.

Patchable parent-module helpers are resolved through the module at call time
so patch.object(server, ...) in tests works. The @mcp.tool(structured_output=False) decorator fires
at import time using the `mcp` instance created early in daecore.server.
"""
from __future__ import annotations

import logging

from mcp.server.mcpserver import Context

from daecore.memory.backend_errors import MemoryWriteTimeError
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
    content: str,
    model: str | None,
    citations: list[dict] | None = None,
    ctx: Context | None = None,
) -> RememberPacket:
    """Save a settled decision or verified finding that future work would reuse.

    Use when the point is settled during work: what is true or decided, why,
    and any condition that limits it. Skip transient progress, guesses, repeated
    context, and session summaries. No compulsory recall is needed before a
    write; the server checks duplicates. If known memory needs changing, use
    annotate_memory for added context, supersede_memory for a wrong core claim,
    or merge_memories for actual duplicates instead of writing a contradiction.

    Free-form prose is sufficient; the server classifies it and manages its
    lifecycle. Do not add type tags or make calls to increase usage credit.
    Dormant memory stays searchable. Only the user's terminal `daecore forget`
    command erases owned memory; no MCP tool performs erasure.

    **Workspace attribution:** the server stamps the record's origin
    workspace from the request's working directory, resolved against the
    workspace registry. A cwd outside every registered workspace stores the
    memory unattributed — visibly, never under an invented identity.
    Attribution is provenance only; it never ranks the memory or hides it
    from other workspaces.

    **Shape:** lead with the claim, then its reason; add a date only when the
    decision predates the write. One decision or finding per call: a bundle
    of several can only be corrected whole. Recall preserves selected passages
    and marks any rare budget truncation. No session narrative, plan-phase codes, or session identifiers;
    those describe the work, not what a future session must know. Store when
    the point is settled, in the same turn; a write deferred to wrap-up is the
    one that never happens.

    **Sources:** cite the files, headings, passages or memories a point rests
    on, so a later change to them reaches this memory. Store what they do not
    already say (the decision, its reason, how things connect) instead of
    copying a document; recall already returns document passages.

    Args:
        content: the memory body — coherent free-form prose in the shape
            above.
        model: the exact name of the model authoring this write, as the
            caller knows it, or null when it cannot be determined. Required;
            omission is an error. Declared provenance only, never verified
            or guessed.
        citations: optional evidence the body rests on, as objects with
            `target_id` (an exact `mem_`, `imp_`, `corp_`, or `doc_` id; a
            `doc_` id names a file or one heading) and optional
            `source_quote` / `target_quote`. Source quotes occur once in this
            body; document target quotes use the source's actual text, excluding
            added display titles. Without a quote, a passage cites its containing
            section, a heading its subtree, a file its whole contents, and owned
            memory its whole body. Cite only evidence actually returned by a read
            tool; a citation is a link, never proof. Up to 32 per memory.

    Returns: the authoritative created, reaffirmed, or near-duplicate
    outcome, exact memory reference, and any actionable notices. Full provenance
    and lifecycle details are available through inspect.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.citations import CitationError, normalize_citation_inputs
    from daecore.memory.remember import RememberWriteResult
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
    from daecore.memory.access_lock import StoreAccessBusyError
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
    from daecore.memory.remember import RememberDisposition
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
    from daecore.memory.remember import ClassificationState, RememberDisposition
    from daecore.server.notices import tool_notices

    stored = outcome.record
    notices = [*tool_notices(outcome.warnings), *notices]
    if outcome.disposition is RememberDisposition.NEAR_DUPLICATE:
        notices.append({'code': 'near_duplicate', 'message':
                        'Existing memory retained; your wording was saved as an alternate phrasing. '
                        'Use supersede_memory if it corrects the existing claim.'})
    if outcome.workspace_id is None:
        notices.append({'code': 'workspace_unattributed', 'message':
                        'Saved without workspace attribution; the request directory is not registered.'})
    if outcome.classification is ClassificationState.PENDING:
        notices.extend(tool_notices(['classification_pending']))
    elif outcome.classification is ClassificationState.UNAVAILABLE:
        notices.append({'code': 'classification_unavailable', 'message':
                        'Memory saved without current classification. Run daecore memory reclassify to repair it.'})
    from daecore.memory.citations import citations_revision_for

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
    id: str,
    citations_revision: str,
    model: str | None,
    add: list[dict] | None = None,
    remove: list[str] | None = None,
    ctx: Context | None = None,
) -> CitationsPacket:
    """Add or remove the evidence citations of one current owned memory.

    Use when a memory's body is still right but the evidence behind it
    changed: a source was found, corrected, or should no longer be cited.
    It edits links only: the body, creator, classification, lifecycle and
    notes stay untouched. To change the text use supersede_memory; to add
    context use annotate_memory.

    Args:
        id: the current owned `mem_` id or a unique abbreviation.
        citations_revision: the token inspect (or the last write) returned
            for this memory's citation set. A stale token refuses with a
            retry hint unless the requested change is already applied.
            An identical retry within an hour returns its committed outcome.
        model: the exact name of the model making this change, or null
            when unknown. Required; omission is an error.
        add: citation objects with `target_id` and optional `source_quote`
            / `target_quote`, each an exact passage occurring once.
        remove: active `edge_` ids of this memory's citations to retract,
            or unique abbreviations. Ambiguous IDs return full candidates.
        At least one of add/remove; at most 32 changes; the same edge
        cannot be added and removed together.

    Returns: the new citations_revision and the edge ids added, removed
    and reasserted. Retracting a citation is an auditable change to a
    link, not a statement about the memory's truth.
    """

    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        require_kind,
    )
    from daecore.memory.access_lock import StoreAccessBusyError
    from daecore.memory.citations import (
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
