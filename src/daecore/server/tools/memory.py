"""The remember MCP tool."""
from __future__ import annotations

import logging
from functools import partial
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
from daecore.memory.canonical.errors import MemoryRetiredError, MemoryWriteTimeError
from daecore.memory.citation_resolution import CitationsRefused, RefusedCitation
from daecore.memory.correction import CorrectionError, CurrentReplacementRequiredError
from daecore.memory.records.citations import CitationError, CitationInput
from daecore.memory.records.revisions import MemoryRevisionError

# mcp is bound before tools is imported
from daecore.server.lifecycle import get_context
from daecore.server.mutations import mutation_author
from daecore.server.packets import PendingToolResult, RememberPacket, remember_packet
from daecore.server.reads.refused_citations import RefusedCitations
from daecore.server.refusals import InvalidField
from daecore.server.tool_calls import mcp_tool_guard
from daecore.server.tools._arguments import MEMORY_WRITING, CitationList, Model, Readopt
from daecore.server.tools._evidence import corpus_citation_resolver
from daecore.server.tools._mutation_replies import (
    admit_model,
    failed,
    failed_from,
    preflight_refusal,
)

logger = logging.getLogger(__name__)


def _readoption(readopt):
    """The retained retirement a remember call adopts again, if any, or the readopt field it gets wrong."""
    from daecore.memory.records.remember import ReadoptionIntent

    if readopt is None:
        return None
    if not isinstance(readopt, dict) or set(readopt) != {'retirement_revision', 'correction_reason'}:
        raise InvalidField('readopt', 'readopt requires exactly retirement_revision and correction_reason')
    try:
        return ReadoptionIntent(**readopt)
    except MemoryRevisionError as exc:
        # The token is checked first, then the reason.
        raise InvalidField('readopt.retirement_revision', str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise InvalidField('readopt.correction_reason', str(exc)) from exc


@mcp_tool_guard('remember')
def remember(
    content: Annotated[str, Field(description=MEMORY_WRITING)],
    model: Model,
    citations: CitationList = (),
    readopt: Annotated[Readopt | None, Field(description=(
        'Deliberately make exact retained wording current again after reviewing its retirement. '
        'Omit it for ordinary saves. A current replacement requires correct_memory instead.'
    ))] = None,
    ctx: Context | None = None,
) -> RememberPacket:
    """Save one fact, decision, preference or insight to memory for future
    sessions, with citations to its sources. Returns the memory's id and
    `memory_revision`, and related memories to compare.

    Use in the same turn when a point settles, the user asks you to keep
    something, or work will continue in a later session. Use evidence already
    available: search first only when a material gap remains about the claim
    or a related memory. Skip guesses and unsettled proposals. A defect you
    are about to fix settles when the fix is checked: save it once, then. If
    the work stops first, save what you found. Not for changing what is saved:
    a wrong or duplicated claim takes `correct_memory`, added context on a
    claim that still holds `annotate_memory`, and changed evidence
    `update_citations`.

    What to save: what only this conversation knows, such as a decision or
    settled plan with its reason, a verified finding or lesson that would
    change later work, a dated observation, or a fact about a person, a
    place or a preference, even one mentioned in passing. Memory is not a
    task log: the progress, status and next steps of work in hand stay in
    its own record (files, version control, a plan document). When a source
    a later session can read keeps a value current, such as a version
    number in code, name where it lives instead of copying the value; a
    copy goes stale unnoticed. For work that continues later, save the
    decisions, constraints and open questions it will need, each on its
    own.

    Effective use: save one settled insight per call, citing the files,
    headings, passages or memories it rests on, so later changes to them
    surface as support flags. Then compare the reply's `related_memories`: if
    one states the same fact, merge them with `correct_memory`; if this memory
    overturns one, `replace` that one with this memory as its `replacement`.
    Closeness, even one marked `near_duplicate`, does not establish
    duplication by itself.

    Reading the reply: a reply with an `id` means the text is saved whole; it
    needs no read-back. `citations_refused` lists the citations it was saved
    without: repair them with the `update_citations` call in `next`, copying
    from each one's `choices` the place your claim rests on. `reaffirmed`
    means an exact current repeat, so nothing new was saved. Inspect a
    related memory shown `shortened` before you judge it. If a result is
    lost, repeat the identical call within the hour: it replays the saved
    result.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.records.citation_inputs import normalize_citation_inputs

    declared, refusal = admit_model(remember_packet, model)
    if refusal is not None:
        return refusal
    try:
        requested_citations = normalize_citation_inputs(None if citations is None else list(citations))
    except CitationError as exc:
        return failed(remember_packet, exc.code, str(exc), field=exc.field)
    # The request's own working directory attributes the write: the daemon serves sessions from several checkouts at
    # once, so anything resolved outside this request could name another session's workspace.
    author = mutation_author(ctx, declared)
    prepared = prepare_memory_action(MemoryActionIntent.REMEMBER, store=get_context().memory_store(), content=content,
                                     author=author)
    if isinstance(prepared, MemoryActionRefusal):
        return preflight_refusal(remember_packet, prepared)
    try:
        intent = _readoption(readopt)
    except InvalidField as exc:
        return failed(remember_packet, exc.code, str(exc), field=exc.field)
    return _save(prepared, requested_citations, intent)


def _save(prepared, citations: tuple[CitationInput, ...], readopt) -> PendingToolResult:
    """Save one admitted memory, and describe it or its refusal in the tool's reply."""
    from daecore.memory.records.remember import RememberWriteResult
    from daecore.memory.store import MemoryStoreWriteError

    try:
        outcome, left_out = _with_what_holds(prepared, citations, readopt)
    except (CitationError, MemoryRetiredError, MemoryWriteTimeError) as exc:
        return failed_from(remember_packet, exc, retirement=getattr(exc, 'retirement', None))
    except MemoryRevisionError as exc:
        return failed(remember_packet, exc.code, str(exc), field=exc.field)
    except CurrentReplacementRequiredError as exc:
        # The code's own step names a correction's targets, and a save has none.
        return failed(remember_packet, exc.code, str(exc),
                      action='Correct the memory the error names with correct_memory instead.')
    except CorrectionError as exc:
        return failed(remember_packet, getattr(exc, 'code', 'readoption_ineligible'), str(exc))
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (MemoryStoreWriteError, OSError) as e:
        return failed(remember_packet, 'write_not_persisted', f'memory write was not persisted: {e}', refused=False)
    # A writer that breaks its own contract is Daecore's failure, never the request's.
    if not isinstance(outcome, RememberWriteResult):
        raise TypeError("the memory writer did not return a typed result")
    return _remember_result(outcome, left_out)


def _with_what_holds(prepared, citations: tuple[CitationInput, ...], readopt):
    """Save a memory with the citations that can be made, and return those that cannot. The store refuses a write over
    any of them and names each, so every try leaves out the ones named before it."""
    store, refused = get_context().memory_store(), list[RefusedCitation]()
    resolver_for = partial(corpus_citation_resolver, home=prepared.author.workspace_id)
    resolver = resolver_for(citations)
    while True:
        left_out = {one.item.entry for one in refused}
        try:
            return store.remember(
                prepared.content, author=prepared.author, corpus_resolver=resolver, readopt=readopt,
                citations=tuple(item for item in citations if item.entry not in left_out),
            ), RefusedCitations(tuple(refused), resolver_for)
        except CitationsRefused as exc:
            refused += exc.refused


def _remember_result(outcome, left_out: RefusedCitations):
    """The committed write as its compact agent response. What the reply adds
    once the save has committed comes after, from ``complete_write_reply``."""
    from daecore.server.scoping import memory_only_home

    stored = outcome.record
    notices = []

    if outcome.workspace_id is None and not memory_only_home():
        notices.append({'code': 'workspace_unattributed', 'message':
                        'Saved without workspace attribution; the request directory is not registered.'})
    packet = remember_packet(
        outcome=outcome.disposition.value, duration_ms=0,
        memory_id=stored.id, memory_revision=outcome.memory_revision,
        adoption_event_id=outcome.adoption_event_id, notices=notices,
    )
    if not left_out.refused:
        return PendingToolResult(packet)
    packet['citations_refused'] = left_out.items()
    return PendingToolResult(packet, audit={'citations_refused': len(left_out.refused)}, refused_citations=left_out)
