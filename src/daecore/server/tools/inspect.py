"""Exact evidence-inspection MCP tool: the read-only detail surface.

One core (`daecore.memory.evidence_inspection.inspect_evidence`) serves this
tool and the operator `search --inspect` mode.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.server.packets import InspectionPacket
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import InspectSection, Workspaces


@mcp_tool_guard('inspect', breach_check=True)
def inspect(
    id: Annotated[str, Field(description=(
        'An id a read tool returned: `mem_`, `imp_`, `corp_`, a `doc_` file or heading, or a `corr_` correction. '
        'The short form shown '
        'works, as does any unique prefix of at least 8 characters after the underscore.'
    ))],
    memory_revision: Annotated[str | None, Field(description=(
        'Optional: read the memory only if it is still as an earlier read returned it; a changed one is refused. '
        'Omit to read it as it is now.'
    ))] = None,
    include: Annotated[Sequence[InspectSection], Field(description=(
        "Sections to add, each named once; a reply's `more` names any it left out. For a memory: events (what was "
        'done to it, with the total); delivered_queries (every reply Daecore wrote with it, newest first, with the '
        'asking app, its rank and whether it was a distinct return; no proof that the app used it); lineage (its '
        'corrections, earlier and later, merges included, with dates and reasons even where the earlier memory was '
        'erased); bodies (the exact wording of every other memory in that history, up to 32 a page); provenance '
        '(workspace, origin, saved metadata and whether it came from another device); hashes (of its revision, its '
        "citations' targets and an imported memory's file); code_references (each missing file its text names but "
        'does not cite, with workspaces and dates). lineage, bodies and code_references need a saved `mem_` memory. '
        'For a passage: context (its section and the passages around it), occurrence (its file, section, workspace '
        'and dates) and hashes. Keep include unchanged while a cursor continues. Leave it empty for a `doc_` or '
        'with links=true.'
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

    Use for exact wording, provenance or edit tokens. Find ids with `recall`,
    `browse` or `recent_context`; follow connections with `explore_link`.

    Effective use: request ["lineage", "bodies"] to see how a memory changed:
    correction reasons, dates, branches and every other retained wording;
    ["provenance", "events"] for authorship; ["occurrence"] for passage
    location. Follow `cursor` until absent; paged sections share it.
    links=true lists its citations and written links both ways, followed or
    not; `explore_link` also walks replacements and outlines, up to 3 hops.

    Reading the reply:
    - A retained memory's first page returns its whole body even when retired:
      `state` describes retention, not truth. Copy `memory_revision` into
      edits; a note edit also names its `note_id`.
    - `correction` separates the immediate `replaced_by` from the resolved
      `current_id`.
    - A citation shows `status` unless it is current, the file it cites
      (`target_path`) and `moved_to` when that file probably moved.
      `support` names citation problems and their repair route, or
      says the lookup was unavailable.
    - `support.code_references.missing` counts files the memory names, but does
      not cite, that no check has found since `since`; ["code_references"] lists
      them with exact-move hints. Check current code and Git history before
      correcting.
    - `more` lists omitted sections. A piece of a longer imported file names
      its `previous_id` and `next_id`.
    - A `doc_` pages the indexed file or heading: join `content` in
      `offset_chars` order.
    - A `corr_` id takes no other argument and shows one correction, with
      whether its `undo` is `possible`, `blocked` or `unchecked`.

    Sources are snapshots: check live files when currency matters. Dates and
    hashes establish neither currency nor truth. Read-only, and never a recall
    return.
    """

    from daecore.server.reply_contracts import IncludeError, validate_include
    from daecore.server.tools import _item_views as views

    asked = views.ItemRequest(id, cursor, memory_revision, time.perf_counter())
    identity, sections = str(id).strip(), frozenset()

    def refused(error: str, action: str, field: str):
        return asked.reply(outcome='refused', ok=False, code='invalid_request', error=error, action=action, field=field,
                           records_read=0)

    correction = identity.startswith('corr_')
    if not correction:
        try:
            sections = validate_include('inspect', None if include is None else list(include), id)
        except IncludeError as exc:
            return refused(str(exc), 'name only sections this id accepts', 'include')
    # Arguments a view does not take are refused before anything is read.
    given = {'include': bool(include), 'body': not body, 'links': links, 'cursor': cursor is not None,
             'memory_revision': memory_revision is not None, 'workspaces': workspaces is not None}
    if (problem := _misplaced(identity, given)) is not None:
        return refused(*problem)
    if correction:
        return views.correction_view(asked)
    if links:
        return views.links_view(asked, workspaces='current' if workspaces is None else workspaces, ctx=ctx)
    return views.evidence_view(asked, sections, body=body)


def _misplaced(identity: str, given: dict[str, bool]) -> tuple[str, str, str] | None:
    """The first argument the asked view does not take: what is wrong, the fix and its name. None when all apply."""
    if identity.startswith('corr_'):
        # A correction has one view, so any argument that shapes another one is misplaced.
        return next(((f'{name} does not apply to a correction', f'leave {name} out for a corr_ id', name)
                     for name, present in given.items() if present), None)
    links, passage = given['links'], identity.startswith(('corp_', 'doc_'))
    rules = (
        (passage and given['memory_revision'], 'memory_revision applies to a memory only',
         'leave memory_revision out for a passage or document', 'memory_revision'),
        (links and given['include'], 'include does not apply with links: true',
         'leave include empty for the link view', 'include'),
        (links and given['body'], 'body does not apply with links: true', 'leave body out for the link view', 'body'),
        (given['workspaces'] and not links, 'workspaces applies only with links: true',
         'leave workspaces out, or set links: true', 'workspaces'),
    )
    return next(((error, action, name) for wrong, error, action, name in rules if wrong), None)
