"""The update_citations MCP tool."""
from __future__ import annotations

from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
from daecore.memory.canonical.errors import MemoryWriteTimeError
from daecore.memory.records.citations import CitationError

# mcp is bound before tools is imported
from daecore.server.lifecycle import get_context
from daecore.server.mutations import mutation_author
from daecore.server.packets import CitationsPacket, PendingToolResult, citations_packet
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import (
    CitationEdits,
    Citations,
    MemoryRevision,
    Model,
    revision_problem,
)
from daecore.server.tools._citation_changes import CitationChanges, read_changes
from daecore.server.tools._evidence import corpus_citation_resolver, text_names, watched_files
from daecore.server.tools._mutation_replies import admit_model, failed, failed_from


def _memory_named(reference: str) -> str:
    """The full id of the memory a call names."""
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind, require_kind
    from daecore.memory.reference import resolve_record_reference

    try:
        parsed = require_kind(reference, EvidenceKind.MEMORY, operation='update_citations')
        return parsed.text if parsed.is_canonical else resolve_record_reference(
            get_context().memory_store(), parsed.text, expected=EvidenceKind.MEMORY, operation='update_citations')
    except EvidenceIdentityError as exc:
        raise CitationError(exc.code, f'id: {exc}') from exc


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

    if not isinstance(id, str) or not id.strip():
        return failed(citations_packet, 'invalid_request', 'id must be a non-empty memory id.', field='id')
    if (problem := revision_problem(memory_revision, 'memory_revision')) is not None:
        return failed(citations_packet, problem.code, str(problem), field=problem.field)
    try:
        memory_id = _memory_named(id.strip())
        declared, refusal = admit_model(citations_packet, model)
        if refusal is not None:
            return refusal
        changes = read_changes(add, remove, edit, renew)
    except CitationError as exc:
        return failed(citations_packet, exc.code, str(exc), field=exc.field)
    return _change(memory_id, memory_revision, changes, mutation_author(ctx, declared))


def _change(memory_id: str, memory_revision: str, changes: CitationChanges, author) -> PendingToolResult:
    """Apply one admitted change to a memory's citations, and describe it or its refusal in the tool's reply."""
    from daecore.memory.store import MemoryStoreWriteError

    store = get_context().memory_store()
    # A renewal binds a citation's own target again, so its source joins the one lookup this write makes; a
    # path may name a file that only the memory's own text can keep watched. A current memory's text never
    # changes, and the reviewed memory_revision refuses the write if this one is no longer current.
    held = store.get(memory_id) if changes.renew or any(item.target_path for item in changes.targets) else None
    watched: dict[str, str] = {}
    try:
        result = store.update_citations(
            memory_id, memory_revision=memory_revision,
            add=changes.add, remove=changes.remove, edit=changes.edit, renew=changes.renew, author=author,
            corpus_resolver=corpus_citation_resolver(
                (*changes.targets, *changes.renewed_targets(held)), home=author.workspace_id,
                names=text_names(held.content if held is not None else None, changes.targets),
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
        watched_files=watched_files(changes.add, watched),
    ))
