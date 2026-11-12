"""MCP tool for following written links: citations and document links from one known item.

The walk engine and graph live in ``daecore.server.reads``; this tool binds
one request to the reader's access, the serving index generation and the
daemon's continuation cache, and reports refusals with a stable code.
"""
from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Annotated, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.link_contract import DEFAULT_LINK_KINDS, LinkKind
from daecore.request_deadline import ReadBudgetExceeded, read_budget
from daecore.server.attribution import request_cwd as extract_request_cwd
from daecore.server.lifecycle import get_context
from daecore.server.notices import tool_notice
from daecore.server.packets import ExplorePacket, PendingToolResult, explore_packet, serialized_size
from daecore.server.reads.link_walks import Direction
from daecore.server.rendering import reply_view
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import Workspaces
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

logger = logging.getLogger(__name__)
_RESTART = 'call explore_link again without a cursor'
# What a caller can do about a starting item that cannot be walked.
_ROOT_ACTIONS = {
    'not_indexed': 'use browse with the named_file filter to find memories naming this file',
    'ambiguous_root': 'name the file through one workspace, or give a longer id',
}


def _lanes():
    """The serving index a walk reads, or a refusal, and the canonical store:
    None while no memory was ever written, when documents still link."""
    from daecore.server.reads.links import LinkReadError
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable

    try:
        searcher = get_context().searcher(allow_build=False)
    except (OSError, EncryptedDbUnavailable, *DB_ERRORS) as exc:
        raise LinkReadError('links_unavailable', 'the search index is not available; retry shortly',
                            retryable=True) from exc
    if searcher is None:
        raise LinkReadError('links_unavailable', 'the search index is not available; retry shortly', retryable=True)
    return searcher, get_context().memory_store(prepare=False)


@mcp_tool_guard('explore_link', breach_check=True)
@read_budget()
def explore_link(
    root: Annotated[str, Field(description=(
        'Exactly one starting item: an id a read tool returned (`mem_`, `imp_`, `corp_` or `doc_`; the short '
        'form shown or any unique prefix of at least 8 characters after the underscore), or an indexed '
        'file path (absolute, workspace-relative, unique suffix or filename), optionally `path#heading`.'
    ))],
    direction: Annotated[Direction, Field(description='`both` (default), `out` or `in`.')] = 'both',
    max_depth: Annotated[int, Field(description='Traversal depth, 1 to 3; default 2. Items at the limit are shown, not expanded.')] = 2,
    kinds: Annotated[list[LinkKind] | None, Field(description=(
        'Kinds to follow: cites, points_to, mentions, replaces (all four by default), contains and next. '
        'contains and next navigate document structure and must be requested.'
    ))] = None,
    include: Annotated[list[Literal['excerpts']] | None, Field(description='Use excerpts for longer item text; inspect reads whole items.')] = None,
    workspaces: Workspaces = 'current',
    cursor: Annotated[str | None, Field(description=(
        'The `cursor` the previous page returned, with every other argument unchanged. Omit to start.'
    ))] = None,
    ctx: Context | None = None,
) -> ExplorePacket:
    """Map links around one known memory, passage, file or heading, without
    ranking, a model or any write. Use to trace evidence, follow replacements,
    or find what relies on a file before editing it. Start from one useful
    item, not every recall result. inspect opens whole items; inspect with
    links=true lists individual citations and written links, including ones
    whose targets cannot be followed.

    Arguments: root (required) is one returned id, its unique prefix of at
    least eight characters after the underscore, or an indexed document path:
    absolute, workspace-relative, a unique suffix or filename, optionally
    path#heading. direction is out, in or both (default). max_depth is 1 to 3,
    default 2. kinds selects cites, points_to, mentions, replaces (the default
    four), contains or next. contains is parent-to-child document structure;
    next is earlier-to-later heading order. include accepts excerpts for
    longer content. workspaces is current (default), all or enabled workspace
    names. cursor continues a page with every other argument unchanged.

    Examples: a file root with direction=in finds references anywhere inside
    it; a memory root with direction=out traces its evidence; kinds=[replaces]
    follows correction history; kinds=[contains] navigates the outline.
    A heading or passage restricts written-link discovery to its own text.

    Reading the reply: items contain id, depth, recorded_at, time_basis and
    compact content; shortened marks a cut. Retired memories add state=retired
    and a proven current_id when one exists. lineage_members appears above
    one, annotations carries total only, and document items add source_path
    and section_path. Links are [from,kind,to], with an optional fourth object
    for quote, noncurrent citation status, moved_to, route=true, or
    occurrences when one row stands for several identical links. Their
    direction never reverses. A document-written link always names its file
    as writer. Naming an exact endpoint does not automatically add it to
    items or expand it; inspect opens that id. Each reached item and each
    link occurrence appears once across pages, with stable id spellings.

    levels counts reached items by depth; counts gives the root's links by
    kind and direction plus outside references, links into a file root's
    headings included. root_parts maps each heading of the root that this
    page's links name to its section path. attention lists up to five
    observed problems on this page, worst first, and a repair only where one
    exists. attention_total appears when more problems have been observed.
    levels, counts and attention_total accumulate across pages and are exact
    only when complete=true. skipped counts selected occurrences that could
    not be followed, including unresolved, pending and oversized ones.
    Outside files and web addresses are references, not graph items. A
    missing completed file scan produces a notice, not a guessed answer.

    Current items and the root expand every selected kind. Other retired
    items expand replacements only. Incoming sources must be current except
    for replacements. Items at max_depth are shown but not expanded; links
    among those leaves are not sought. A changed, gone or moved citation can
    still link to a visible held target and also appear in attention. A page
    holds at most 60 items. complete=false has a cursor to continue, or a
    reason such as limit_reached. links_changed means pages read changed
    links; completion then describes the links observed during this walk.
    A link records a written reference or structural relationship, never proof.

    Refusals: not_indexed means no indexed document matches the path in the
    selected workspaces; browse with named_file finds memories naming it.
    For ambiguous_root, narrow the workspace or give a longer path or id.
    For an unavailable root, use an id a read tool returned. Restart without
    the cursor after cursor_stale, invalid_cursor, walk_expired or path_changed.
    retrieval_changed and read_incomplete are retryable.
    """
    from daecore.server.reads.link_walks import WalkRequest, WalkRestart, WalkRootError
    from daecore.server.reads.links import LinkReadError, explore_page, reader_access
    from daecore.storage.database import ReadPoolRetired

    started = time.perf_counter()

    def failed(code: str, message: str, *, retryable: bool = False, action: str | None = None):
        return PendingToolResult(explore_packet(
            None, duration_ms=(time.perf_counter() - started) * 1000, code=code, error=message,
            retryable=retryable, action=action,
        ))

    try:
        access, notices = reader_access(workspaces, cwd=extract_request_cwd(ctx))
        request = WalkRequest(
            root, direction=direction, max_depth=max_depth,
            kinds=tuple(kinds) if kinds is not None else DEFAULT_LINK_KINDS, include=tuple(include or ()),
            workspaces=access.workspaces,
        )
    except LinkReadError as exc:
        return failed(exc.code, str(exc), retryable=exc.retryable)
    except ValueError as exc:
        return failed('invalid_request', str(exc))
    packet: ExplorePacket | None = None
    view = reply_view(workspaces, access.workspaces)

    class PacketRefused(Exception):
        """The assembled response cannot be served; keep the prior cursor."""

    def make_packet(page, *, enforce_size):
        return explore_packet(
            page.payload(), duration_ms=(time.perf_counter() - started) * 1000,
            notices=[*notices, *([tool_notice('files_unchecked')] if page.names_pending else [])],
            first_page=cursor is None, view=replace(view, reference_aliases=page.aliases), enforce_size=enforce_size,
        )

    def measure(page):
        return serialized_size({**make_packet(page, enforce_size=False), 'duration_ms': 0},
                               replace(view, reference_aliases=page.aliases), automatic=False) + 32

    def prepare(page):
        nonlocal packet
        packet = make_packet(page, enforce_size=True)
        if not packet['ok']:
            raise PacketRefused

    try:
        searcher, store = _lanes()
        page = explore_page(
            request, cursor=cursor, searcher=searcher, store=store, access=access, cache=get_context().link_walks,
            validate_page=prepare, measure_page=measure,
        )
    except PacketRefused:
        assert packet is not None
        return PendingToolResult(packet)
    except WalkRootError as exc:
        return failed(exc.code, str(exc), action=_ROOT_ACTIONS.get(
            exc.code, 'start from an id a read tool returned, or an indexed workspace file path',
        ))
    except WalkRestart as exc:
        busy = exc.code in ('retrieval_changed', 'read_incomplete')
        return failed(exc.code, str(exc), retryable=busy, action='retry shortly' if busy else _RESTART)
    except LinkReadError as exc:
        return failed(exc.code, str(exc), retryable=exc.retryable)
    except ReadPoolRetired as exc:
        return failed('retrieval_changed', str(exc), retryable=True)
    except ReadBudgetExceeded:
        return failed('read_incomplete', 'the read deadline was reached before a page could start; retry', retryable=True)
    except (SchemaMismatchError, EmbedderMismatchError):
        raise  # An unusable index refuses every tool with the same index-fault answer.
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        logger.exception('explore_link walk failed')
        return failed('links_unavailable', 'links could not be read; run daecore doctor')
    assert packet is not None
    return PendingToolResult(packet, audit={'records_read': len(page.items)}, view=replace(view, reference_aliases=page.aliases))


__all__ = ['explore_link']
