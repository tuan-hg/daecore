"""The remember MCP tool."""
from __future__ import annotations

import logging
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
from daecore.memory.canonical.errors import MemoryRetiredError, MemoryWriteTimeError
from daecore.memory.correction import CorrectionError, CurrentReplacementRequiredError
from daecore.memory.records.citations import CitationError, CitationInput
from daecore.memory.records.revisions import MemoryRevisionError

# mcp is bound before tools is imported
from daecore.server.lifecycle import get_context
from daecore.server.mutations import mutation_author
from daecore.server.packets import PendingToolResult, RememberPacket, remember_packet
from daecore.server.refusals import InvalidField
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import WORK_NAMING, CitationList, Model, Readopt
from daecore.server.tools._evidence import corpus_citation_resolver, text_names, watched_files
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
    content: Annotated[str, Field(description=(
        'The memory body, which as new text must fit one search passage (about 4,000 characters of prose): '
        'coherent free-form prose, leading with '
        'the claim, then who it '
        'concerns, its reason and any condition that limits it. Include event or applicability dates, including '
        'future plans; Daecore records the write time. Distinguish what was reported from what was verified. '
        'One fact or decision per call: a bundle can only be corrected whole, so leave out details that will '
        'change before the decision does. '
        + WORK_NAMING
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
    memory's id and `memory_revision`, and related memories to compare.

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
    surface as support flags. Then compare the reply's `related_memories`:
    if one states the same fact, merge them with `correct_memory`; if this
    memory overturns one, `replace` that one with this memory as its
    `replacement`. Closeness, even one marked `near_duplicate`, does not
    establish duplication by itself.

    Reading the reply: a reply with an `id` means the memory is saved whole;
    it needs no read-back. `outcome` is `created`, `reaffirmed` (an exact current
    repeat) or `readopted`, with the short `id` and the `memory_revision`
    that later edits take. Readoption adds `adoption_event_id`: an audit
    handle, not an undo target. `outgoing_links` lists up to five citations
    and written links; mentions are not evidence.
    A new memory lists up to three owned `related_memories`, looked up once
    it is saved, never imported memory or documents: each with its
    similarity, dates, first 300 bytes (`shortened` with `original_chars`
    when cut), any `annotations` count and, when its citations need a
    look, their `citation_status` as recall flags it, read whole with
    `inspect`; a notice says when they could not be looked up.
    An exact repeat or a readoption shows the memory's `annotations` and
    `support` flags, as recall does. A notice lists indexed `files` the
    text names without citing them. Recall preserves selected passages and
    marks any cut. An identical retry within an hour replays the committed
    result (`retry.replayed`).

    Refusals: exact retired wording (`memory_retired`): read `retirement`.
    With a `current_id`, correct that replacement with `correct_memory`; with
    a `retirement_revision`, pass `readopt` with it and a new reason; or save
    different wording. A current replacement exists
    (`current_replacement_required`): correct that memory with
    `correct_memory` instead. A citation of a document, a passage or an
    imported memory without a `target_quote` (`quote_required`): quote the
    words the claim rests on. A quote missing from its text or repeated in it
    (`quote_not_found`, `ambiguous_quote`), or a citation target that is
    unknown (`not_found`), retired (`target_retired`) or no longer current
    (`stale_id`): fix or drop that citation. `invalid_model`: pass the model
    as named, or null. Errors say whether a retry can help.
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

    watched: dict[str, str] = {}
    try:
        outcome = get_context().memory_store().remember(
            prepared.content,
            author=prepared.author,
            citations=citations,
            corpus_resolver=corpus_citation_resolver(
                citations, home=prepared.author.workspace_id,
                names=text_names(prepared.content, citations), watched=watched),
            readopt=readopt,
        )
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
    return _remember_result(outcome, watched_files(citations, watched))


def _remember_result(outcome, watched):
    """The committed write as its compact agent response. What the reply adds
    once the save has committed comes after, from ``complete_write_reply``."""
    from daecore.server.scoping import memory_only_home

    stored = outcome.record
    notices = []

    if outcome.workspace_id is None and not memory_only_home():
        notices.append({'code': 'workspace_unattributed', 'message':
                        'Saved without workspace attribution; the request directory is not registered.'})
    return PendingToolResult(remember_packet(
        outcome=outcome.disposition.value, duration_ms=0,
        memory_id=stored.id, memory_revision=outcome.memory_revision,
        adoption_event_id=outcome.adoption_event_id,
        watched_files=watched, notices=notices,
    ))
