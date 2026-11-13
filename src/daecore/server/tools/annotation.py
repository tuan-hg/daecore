"""The annotate_memory MCP tool: dated notes on a memory whose claim still holds, and acknowledgments of
code references that disappeared while the memory still holds."""
from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, get_args

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
from daecore.memory.canonical.errors import MemoryStoreWriteError, MemoryWriteTimeError
from daecore.server.lifecycle import get_context
from daecore.server.mutations import mutation_author
from daecore.server.packets import AnnotationPacket, annotation_packet
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import (
    WORK_NAMING,
    AnnotationOperation,
    MemoryRevision,
    Model,
)
from daecore.server.tools._mutation_replies import (
    admit_model,
    failed,
    failed_from,
    finish,
    preflight_refusal,
)


@dataclass(frozen=True)
class _NoteRequest:
    """One admitted annotate_memory call on a settled memory: its reply, store, memory and author, and what
    the call asks of the memory's notes or flagged code references."""

    packet: Callable
    store: Any
    memory_id: str
    author: Any
    operation: str
    memory_revision: str
    content: str | None
    note_id: str | None
    note_revision: str | None
    references: list[str] | None


def _change_name_reviews(request: _NoteRequest):
    """Acknowledge flagged code references, or withdraw acknowledgments, against the scans health reads."""
    from daecore.memory.records.schema import utc_now
    from daecore.retrieval.name_history import (
        NameReviewError,
        change_name_reviews,
        current_observation_epoch,
    )
    from daecore.storage.index import profiles

    withdraw = request.operation == 'withdraw'
    config = get_context().config()
    profile = profiles.read_index_profile(config.index_path)
    try:
        result = change_name_reviews(
            request.store, profile.resolved_index_path if profile.exists else None, request.memory_id,
            memory_revision=request.memory_revision, names=request.references, reason=request.content,
            withdraw=withdraw, author=request.author, config=config, boot_id=current_observation_epoch(),
            now=utc_now(),
        )
    except NameReviewError as exc:
        return failed(request.packet, exc.code, str(exc), references=exc.names)
    return finish(request.packet, outcome='withdrawn' if withdraw else 'acknowledged',
                 memory_revision=request.memory_revision, still_flagged=len(result['still_flagged']))


def _content_problem(operation, content) -> str | None:
    if operation == 'withdraw':
        return None if content is None else "withdraw takes no content."
    return None if content and isinstance(content, str) else "content must be a non-empty annotation."


def _references_problem(operation, references) -> str | None:
    if references is None:
        return "acknowledge needs the flagged references it covers." if operation == 'acknowledge' else None
    if not (isinstance(references, list) and references
            and all(isinstance(reference, str) and reference for reference in references)):
        return "references must list flagged code references as health or inspect shows them."
    return "references applies only to acknowledge and withdraw." if operation in {'add', 'edit'} else None


def _note_handle_problem(operation, note_id, note_revision, *, reviewing) -> str | None:
    named = note_id is not None or note_revision is not None
    if reviewing and named:
        return "an acknowledgment takes references, not a note_id or note_revision."
    if operation == 'add':
        return "add takes no note_id or note_revision; use edit or withdraw." if named else None
    complete = isinstance(note_id, str) and note_id.strip() and isinstance(note_revision, str) and note_revision.strip()
    if reviewing or complete:
        return None
    return f"{operation} needs the note's note_id and current note_revision."


def _note_target_refusal(packet, target, memory_id: str):
    """Why this memory takes no note, once its identity is settled."""
    from daecore.memory.records.origin_rights import is_annotate_denied

    if target is None:
        return failed(packet, 'not_found', f"memory record {memory_id!r} not found.")
    if is_annotate_denied(target):
        return failed(packet, 'source_anchored', (
            f"`{memory_id}` is corpus-anchored "
            f"({target.origin.value}) — its content re-syncs from a source "
            "document, so an annotation would be lost on reindex. Cite the "
            "source from a note on owned memory instead."
        ), refused=True)
    return None


def _write_note(request: _NoteRequest):
    """Add, edit or withdraw one note and describe the result."""
    from daecore.memory.annotation_writes import (
        annotate_record,
        edit_annotation,
        withdraw_annotation,
    )
    from daecore.memory.correction import CorrectionError
    from daecore.memory.records.annotations import AnnotationError

    store, memory_id, operation = request.store, request.memory_id, request.operation
    content, author, expected = request.content, request.author, {memory_id: request.memory_revision}
    note_id, note_revision = request.note_id, request.note_revision
    try:
        if operation == 'add':
            result = annotate_record(store, memory_id, content=content, author=author, expected_revisions=expected)
        elif operation == 'edit':
            result = edit_annotation(
                store, memory_id, note_id=note_id.strip(), note_revision=note_revision.strip(),
                content=content, author=author, expected_revisions=expected,
            )
        else:
            result = withdraw_annotation(store, memory_id, note_id=note_id.strip(),
                                         note_revision=note_revision.strip(), expected_revisions=expected)
    except (AnnotationError, MemoryWriteTimeError) as exc:
        return failed_from(request.packet, exc, notes=getattr(exc, 'notes', ()))
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (CorrectionError, MemoryStoreWriteError, OSError) as e:
        return failed(request.packet, 'correction_failed', str(e), refused=False)
    return finish(request.packet, outcome=result['outcome'],
                 memory_revision=result['memory_revisions'][memory_id],
                 note_id=result['note_id'],
                 note_revision=result['note_revision'],
                 active_notes=result['annotation_count'])


def _annotation_request_problem(id, operation, content, references, note_id, note_revision, *,
                                reviewing) -> str | None:
    """What this request's shape gets wrong, before anything is read."""
    if not id or not isinstance(id, str):
        return "id must be a non-empty string."
    if operation not in get_args(AnnotationOperation):
        return "operation must be 'add', 'edit', 'withdraw', or 'acknowledge'."
    return (_content_problem(operation, content) or _references_problem(operation, references)
            or _note_handle_problem(operation, note_id, note_revision, reviewing=reviewing))


@mcp_tool_guard('annotate_memory')
def annotate_memory(
    id: Annotated[str, Field(description=(
        'The owned `mem_` or imported `imp_` memory the note belongs to; the short form shown or a unique '
        'prefix of at least 8 characters works.'
    ))],
    model: Model,
    memory_revision: MemoryRevision,
    content: Annotated[str | None, Field(description=(
        'The note, at most 512 characters, for add and edit, or for acknowledge the reason the memory still '
        'holds; omit it when withdrawing. '
        + WORK_NAMING
    ))] = None,
    operation: Annotated[AnnotationOperation, Field(description=(
        '`add` (default), `edit`, `withdraw` or `acknowledge`.'
    ))] = 'add',
    note_id: Annotated[str | None, Field(description=(
        "For edit and withdraw: the note's `note_id`, as inspect's `notes` or its last result shows it."
    ))] = None,
    note_revision: Annotated[str | None, Field(description=(
        "For edit and withdraw: the note's full `note_revision`, as inspect's `notes` or its last result "
        "shows it."
    ))] = None,
    references: Annotated[list[str] | None, Field(description=(
        'For acknowledge, and for withdraw of an acknowledgment instead of a note: the missing code '
        'references exactly as health or inspect shows them.'
    ))] = None,
    ctx: Context | None = None,
) -> AnnotationPacket:
    """Add, edit or withdraw a dated note on a memory whose core claim still
    holds: a scope, an exception or a later confirmation that future readers
    need, leaving the memory's text unchanged.

    Use when the memory is right but incomplete. A recall or inspection alone
    does not justify a note, and one that repeats the record adds nothing.
    Not for a wrong or stale claim: correct owned memory with
    `correct_memory` and imported text at its source; a note must never keep
    a wrong claim alive. Owned `mem_` and imported `imp_` memory take notes; a
    note on `imp_` is local context and never rewrites its source text.
    `corp_` passages take none; change their source.

    Effective use: note a memory you have read whole; inspect one a reply
    showed `shortened` first. A note carries no citations: to point at a
    memory, passage or document, write its id in the note (a mention, never
    evidence); evidence for the claim belongs in the memory's own citations
    (`update_citations`). A memory holds at most four notes; to refine one,
    edit it in place instead of adding another. A note is there or gone: an
    edit overwrites its text and a withdrawal deletes it, and neither keeps
    the earlier text.

    Acknowledge: when health or inspect flags code references (written file,
    function or flag names) that disappeared but the memory still holds, such
    as a dated report or a lesson about code that later moved, `acknowledge`
    those `references` with the reason in `content`, after checking the code.
    The flag then leaves every view until the text changes or a reference is
    seen and disappears again. Correct a memory whose advice the change made
    wrong instead. `withdraw` with `references` undoes an acknowledgment. It
    needs no free note slot.

    Arguments: `id` (required): the owned `mem_` or imported `imp_` memory;
    the short form or a unique prefix of at least 8 characters works. `model`
    (required): the model making the change, as your request, session or
    instructions name it, or null when nothing names it. `memory_revision`
    (required): the token of the memory you reviewed. `operation` (default
    `add`): `add`, `edit`, `withdraw` or `acknowledge`. `content` (required
    for `add`, `edit` and `acknowledge`, omitted for `withdraw`): the note or
    the reason, at most 512 characters. `note_id` and `note_revision`
    (required for `edit` and for `withdraw` of a note): the note's handles,
    as inspect's `notes` or your last result show them. `references`
    (required to `acknowledge` or to `withdraw` an acknowledgment): the
    flagged ones.

    Reading the reply: `outcome` is `annotated`, `edited`, `withdrawn`,
    `acknowledged` or `unchanged` (a note with the same text, or no change),
    with the memory's short `id`, the note's `note_id`, unless withdrawn its
    new `note_revision`, and `active_notes`; an acknowledgment or its
    withdrawal instead counts the references `still_flagged` and leaves
    `memory_revision` unchanged. Notes leave the memory's body,
    lifecycle, tier and ranking unchanged; recall shows a
    bounded preview and inspect every note. An identical retry within an hour
    replays the committed result (`retry.replayed`); an acknowledgment or its
    withdrawal sets the references' state and runs again instead.

    Refusals: an unknown memory (`action_preflight.target_missing`) or a
    `corp_` passage (`action_preflight.invalid_target`): use an owned or
    imported memory id a read tool returned; a passage changes at its source.
    Four notes (`annotation_capacity`): the refusal lists them in `notes`
    with their handles; edit one, or withdraw one before adding. A note
    changed since you read it (`annotation_revision_stale`) or a changed
    memory (`memory_changed`): inspect again and decide again. An unknown
    note (`annotation_unknown`): copy its `note_id` from inspect's `notes`.
    References neither flagged nor acknowledged now
    (`code_references_not_flagged`) or unknown while scan coverage is
    (`code_references_unavailable`): the refusal lists them in `references`;
    inspect with include ["code_references"] again.
    """

    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )

    packet = annotation_packet
    reviewing = operation == 'acknowledge' or (operation == 'withdraw' and references is not None)
    problem = _annotation_request_problem(id, operation, content, references, note_id, note_revision,
                                          reviewing=reviewing)
    if problem is not None:
        return failed(packet, 'invalid_request', problem)

    model, refusal = admit_model(packet, model)
    if refusal is not None:
        return refusal

    store = get_context().memory_store()
    prepared = prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[id],
        content=content,
    )
    if isinstance(prepared, MemoryActionRefusal):
        return preflight_refusal(packet, prepared)
    target_memory_id = prepared.target_memory_ids[0]
    note_content = prepared.content
    packet = functools.partial(packet, memory_id=target_memory_id)
    refusal = _note_target_refusal(packet, store.get(target_memory_id), target_memory_id)
    if refusal is not None:
        return refusal

    request = _NoteRequest(packet, store, target_memory_id, mutation_author(ctx, model), operation,
                           memory_revision=memory_revision, content=note_content, note_id=note_id,
                           note_revision=note_revision, references=references)
    return _change_name_reviews(request) if reviewing else _write_note(request)
