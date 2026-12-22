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
from daecore.server.lifecycle import get_context
from daecore.server.mutations import mutation_author
from daecore.server.packets import (
    CitationsPacket,
    PendingToolResult,
    RememberPacket,
    citations_packet,
    remember_packet,
)
from daecore.server.refusals import InvalidField
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import (
    WORK_NAMING,
    CitationEdits,
    CitationList,
    Citations,
    MemoryRevision,
    Model,
    Readopt,
    revision_problem,
)
from daecore.server.tools._evidence import corpus_citation_resolver, text_names, watched_files
from daecore.server.tools._mutation_replies import (
    admit_model,
    failed,
    failed_from,
    preflight_refusal,
)

logger = logging.getLogger(__name__)


def _readoption(readopt):
    """The retained retirement a remember call adopts again, or the readopt field it gets wrong."""
    from daecore.memory.records.remember import ReadoptionIntent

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
    from daecore.memory.records.citations import CitationError, normalize_citation_inputs
    from daecore.memory.records.remember import RememberWriteResult
    from daecore.memory.store import MemoryStoreWriteError

    declared, refusal = admit_model(remember_packet, model)
    if refusal is not None:
        return refusal
    try:
        requested_citations = normalize_citation_inputs(None if citations is None else list(citations))
    except CitationError as exc:
        return failed(remember_packet, exc.code, str(exc), field=exc.field)
    # Write provenance comes from the SAME per-request working directory the
    # transport stamps for recall. The daemon is a singleton serving concurrent
    # sessions from different checkouts; anything resolved outside this request
    # -- at drain time, or from a shared pointer -- attributes the write to
    # whichever session happened to run last. A request whose directory names
    # no registered workspace stores the memory unattributed, visibly.
    author = mutation_author(ctx, declared)

    store = get_context().memory_store()
    prepared = prepare_memory_action(MemoryActionIntent.REMEMBER, store=store, content=content, author=author)
    if isinstance(prepared, MemoryActionRefusal):
        return preflight_refusal(remember_packet, prepared)
    assert prepared.content is not None

    try:
        intent = None if readopt is None else _readoption(readopt)
    except InvalidField as exc:
        return failed(remember_packet, exc.code, str(exc), field=exc.field)
    watched: dict[str, str] = {}
    try:
        outcome = store.remember(
            prepared.content,
            author=prepared.author,
            citations=requested_citations,
            corpus_resolver=corpus_citation_resolver(
                requested_citations, home=prepared.author.workspace_id,
                names=text_names(prepared.content, requested_citations), watched=watched),
            readopt=intent,
        )
    except (CitationError, MemoryRetiredError, MemoryWriteTimeError) as exc:
        return failed_from(remember_packet, exc, retirement=getattr(exc, 'retirement', None))
    except MemoryRevisionError as exc:
        return failed(remember_packet, exc.code, str(exc), field=exc.field)
    except CorrectionError as exc:
        return failed(remember_packet, getattr(exc, 'code', 'readoption_ineligible'), str(exc))
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (MemoryStoreWriteError, OSError) as e:
        return failed(remember_packet, 'write_not_persisted', f'memory write was not persisted: {e}', refused=False)
    # A writer that breaks its own contract is Daecore's failure, never the request's.
    if not isinstance(outcome, RememberWriteResult):
        raise TypeError("the memory writer did not return a typed result")

    return _remember_result(outcome, watched_files(requested_citations, watched))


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


def _renewed_targets(held, renewals) -> tuple:
    """The targets of the citations ``renewals`` names among those ``held`` keeps, as read before the write.

    Only those sources are looked up. One that names no citation here is left for the write, which refuses it
    after checking the memory's revision.
    """
    from daecore.evidence_identity import EvidenceIdentityError, resolve
    from daecore.memory.citation_updates import renewal_sources
    from daecore.memory.records.citations import CitationInput

    entries = {entry['edge_id']: entry for entry in (held.citations if held is not None else ())}
    named = []
    for edge in renewals:
        try:
            named.extend(renewal_sources(entries[edge if edge in entries else
                                                 resolve(edge, list(entries), operation='update_citations')]))
        except (EvidenceIdentityError, KeyError):
            continue
    return tuple(CitationInput(target) for target in dict.fromkeys(named))


@mcp_tool_guard('update_citations')
def update_citations(
    id: Annotated[str, Field(description=(
        'The current owned `mem_` memory to change; the short form shown or a unique prefix of at least 8 '
        'characters works.'
    ))],
    model: Model,
    memory_revision: MemoryRevision,
    add: Citations = None,
    remove: Annotated[list[str] | None, Field(description=(
        "`edge_` ids of this memory's citations to retract, as a `support` block or inspect shows them. "
        'Omitted or [] removes nothing.'
    ))] = None,
    edit: CitationEdits = None,
    renew: Annotated[list[str] | None, Field(description=(
        "`edge_` ids of this memory's citations to bind again to their sources as they read now, each keeping its "
        'target and quotes, as a `support` block or inspect shows them. A document citation saved without a '
        '`target_quote`, other than of a records file, cannot be renewed: edit it, naming its target again with '
        'one. Omitted or [] renews nothing.'
    ))] = None,
    ctx: Context | None = None,
) -> CitationsPacket:
    """Add, edit, remove or renew citations on one current owned memory
    without changing its text: attach newly found evidence, renew one whose
    source changed but still supports the claim, repoint one whose source
    moved, or drop one that should no longer count.

    Use when a memory's claim still holds but the evidence behind it changed,
    including after a `support` flag from recall, browse, inspect or health.
    Not for wrong text (`correct_memory`), or imported and document
    evidence, which changes at its source. It edits links only; the
    body, creator and notes stay as they were.

    Effective use: read the memory's claim, unless already reviewed, and the
    cited source first; indexed targets are snapshots, not a live check. If
    the claim no longer holds, correct it with `correct_memory` instead. To
    repair a flagged citation: `changed`, renew it once the source still
    supports the claim, or, when it quotes nothing from a file other than a
    records file, edit it, naming its target again with the words the
    claim rests on; `moved`, edit it to the target and quotes it should
    have now; `gone`, remove it, which is the repair when the source no
    longer exists; `unresolved`, the cited target is missing or hidden from
    you, perhaps behind a disconnected source or workspace: check access
    before removing it. Renewing records support again; it cannot prove the
    source's claims. All changes in one call apply or none do, and each
    citation is named once. Citations you do not mention stay; removing one
    retracts only the link.

    Reading the reply: `outcome` is `updated`, or `unchanged` when the call
    named only watched files, with the new full
    `memory_revision`, the `edge_` ids `added`, `removed` and `reasserted`
    (renewed in place), `edited`, which pairs each citation's old id
    (`from`) with its id now (`to`) when an edit, or a renewal of respaced
    quoted words, changed it, and `active_citations`, the memory's citations
    now, at most 32. An identical retry within an hour replays the committed
    result (`retry.replayed`).

    Refusals name the citation where the call wrote it, such as `renew[0]`.
    No `add`, `remove`, `edit` or `renew` (`empty_request`): name a change. An `edge_id` that is not one of this
    memory's citations (`citation_edge_unknown`): copy it from inspect. A
    document citation without a `target_quote`, other than of a records
    file (`quote_required`), new or renewed: add it with the words the
    claim rests on, or edit it, naming its target again with them. A
    renewal whose source is gone, or whose quote no longer occurs exactly
    once in the section that held it: remove or edit that citation instead. A changed memory
    (`memory_changed`): read it again before deciding. A retired memory
    (`target_retired`): if the message names a citation, such as `add[0]`,
    keep this memory and revise or drop that citation, citing the
    `current_id` in `retirement` or other current evidence; otherwise this
    memory retired, so inspect `retirement` and any `current_id` before
    deciding whether the edit belongs there. Imported memory (`invalid_id`):
    its evidence changes at its source.
    Over 32 changes or 32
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
    if not isinstance(id, str) or not id.strip():
        return failed(citations_packet, 'invalid_request', 'id must be a non-empty memory id.', field='id')
    if (problem := revision_problem(memory_revision, 'memory_revision')) is not None:
        return failed(citations_packet, problem.code, str(problem), field=problem.field)
    try:
        parsed = require_kind(id.strip(), EvidenceKind.MEMORY, operation='update_citations')
        memory_id = parsed.text if parsed.is_canonical else resolve_record_reference(
            get_context().memory_store(), parsed.text, expected=EvidenceKind.MEMORY, operation='update_citations',
        )
    except EvidenceIdentityError as exc:
        return failed(citations_packet, exc.code, f'id: {exc}')
    declared, refusal = admit_model(citations_packet, model)
    if refusal is not None:
        return refusal
    try:
        additions = normalize_citation_inputs(add, field='add')
    except CitationError as exc:
        return failed(citations_packet, exc.code, str(exc), field=exc.field)
    removals: list[str] = []
    for index, edge in enumerate(remove or []):
        try:
            parsed = require_kind(str(edge).strip(), EvidenceKind.EDGE, operation='update_citations')
            # Resolved under the writer lock, against the citation set the
            # reviewed memory_revision names.
            removals.append(parsed.text)
        except EvidenceIdentityError as exc:
            return failed(citations_packet, exc.code, f'remove[{index}]: {exc}')
    renewals: list[str] = []
    for index, edge in enumerate(renew or []):
        try:
            renewals.append(require_kind(str(edge).strip(), EvidenceKind.EDGE, operation='update_citations').text)
        except EvidenceIdentityError as exc:
            return failed(citations_packet, exc.code, f'renew[{index}]: {exc}')
    replaced: list[str] = []
    for index, change in enumerate(edit or []):
        try:
            edge = change.get('edge_id') if isinstance(change, dict) else None
            replaced.append(require_kind(str(edge).strip(), EvidenceKind.EDGE, operation='update_citations').text)
        except EvidenceIdentityError as exc:
            return failed(citations_packet, exc.code, f'edit[{index}].edge_id: {exc}')
    try:
        # The new form of each edited citation is read exactly as an addition.
        changes = normalize_citation_inputs(
            [{key: value for key, value in change.items() if key != 'edge_id'} for change in edit or []], field='edit',
        )
    except CitationError as exc:
        return failed(citations_packet, exc.code, str(exc), field=exc.field)
    if len(additions) + len(removals) + len(changes) + len(renewals) > CITATION_DELTA_MAX:
        return failed(citations_packet, 'citation_limit',
                      f'at most {CITATION_DELTA_MAX} additions, removals, edits and renewals per request.')
    store = get_context().memory_store()
    # A renewal binds a citation's own target again, so its source joins the one lookup this write makes; a
    # path may name a file that only the memory's own text can keep watched. A current memory's text never
    # changes, and the reviewed memory_revision refuses the write if this one is no longer current.
    held = store.get(memory_id) if renewals or any(item.target_path for item in (*additions, *changes)) else None
    renewed = _renewed_targets(held, renewals)
    author = mutation_author(ctx, declared)
    watched: dict[str, str] = {}
    try:
        result = store.update_citations(
            memory_id, memory_revision=memory_revision,
            add=additions, remove=tuple(removals), edit=tuple(zip(replaced, changes, strict=True)),
            renew=tuple(renewals), author=author,
            corpus_resolver=corpus_citation_resolver(
                (*additions, *changes, *renewed), home=author.workspace_id,
                names=text_names(held.content if held is not None else None, (*additions, *changes)),
                watched=watched),
        )
    except (CitationError, MemoryWriteTimeError) as exc:
        return failed_from(citations_packet, exc)
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (MemoryStoreWriteError, OSError) as exc:
        return failed(citations_packet, 'write_not_persisted', str(exc), refused=False)
    return PendingToolResult(citations_packet(
        outcome=result['outcome'], duration_ms=0, memory_id=memory_id,
        memory_revision=result['memory_revision'],
        added=result['added'], removed=result['removed'],
        reasserted=result['reasserted'], edited=result['edited'], active_citations=result['active_citations'],
        watched_files=watched_files(additions, watched),
    ))
