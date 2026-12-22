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
from daecore.server.refusals import DOCTOR, InvalidField
from daecore.server.rendering import reply_view
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import Workspaces
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

logger = logging.getLogger(__name__)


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
        "document's path (absolute, workspace-relative, unique suffix or filename), optionally `path#heading`."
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
    """Map the links around one known memory or indexed document: what it
    cites or names, what cites or names it, its replacements and its outline,
    up to 3 hops, without ranking, a model or any write.

    It cannot start from source code or another file no index holds: `browse`
    with `named_file` finds the memories naming that file.

    Use to trace a memory's evidence, follow a decision's replacements, or
    find what relies on an indexed document or a decision before changing it.
    Start from one returned id or indexed path, not every recall result. Not
    for finding items by topic (`recall`, `browse`). `inspect` reads one item
    whole; with links=true it lists the item's citations and written links
    both ways, including ones that cannot be followed.

    Effective use: a document root with `direction` `in` finds what refers to
    it or any of its headings; a memory root with `out` and `kinds`
    ["cites"] traces its evidence; ["replaces"] follows correction history;
    ["contains"] and ["next"] map the outline: `contains` points from parent
    to child, `next` from a heading to the following one. A heading root finds
    outgoing written links in its text and subsections, a passage root in its
    own text only. Continue only when a page returns a `cursor`.

    Reading the reply: `links` rows are [from, kind, to], with an optional
    fourth object of details; their direction never reverses, and `inspect`
    opens an end `items` does not hold. `counts` gives the root's links by
    kind and direction. `attention` lists up to five problems, worst first,
    with a repair only where one exists, and `skipped` counts what this page
    could not follow or show. Links into an item come only from current items,
    and a retired item other than the root expands only its replacements.
    Totals are exact only when `complete` is true; false comes with a `cursor`
    or a `reason`. A link records a written reference or structural
    relationship, never proof.
    """
    from daecore.server.reads.continuations import CursorRestart
    from daecore.server.reads.link_walks import WalkRequest, WalkRootError
    from daecore.server.reads.links import LinkReadError, explore_page, reader_access
    from daecore.storage.database import ReadPoolRetired

    started = time.perf_counter()

    def failed(code: str, message: str, *, retryable: bool = False, action: str | None = None,
               by: str | None = None, field: str | None = None):
        return PendingToolResult(explore_packet(
            None, duration_ms=(time.perf_counter() - started) * 1000, code=code, error=message,
            retryable=retryable, action=action, by=by, field=field,
        ))

    try:
        access, notices = reader_access(workspaces, cwd=extract_request_cwd(ctx))
        request = WalkRequest(
            root, direction=direction, max_depth=max_depth,
            kinds=tuple(kinds) if kinds is not None else DEFAULT_LINK_KINDS, include=tuple(include or ()),
            workspaces=access.workspaces,
        )
    except LinkReadError as exc:
        return failed(exc.code, str(exc), retryable=exc.retryable, field=exc.field)
    except InvalidField as exc:
        return failed(exc.code, str(exc), field=exc.field)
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
            request, cursor=cursor, searcher=searcher, store=store, access=access, cache=get_context().continuations,
            validate_page=prepare, measure_page=measure,
        )
    except PacketRefused:
        assert packet is not None
        return PendingToolResult(packet)
    except WalkRootError as exc:
        return failed(exc.code, str(exc))
    except CursorRestart as exc:
        return failed(exc.code, str(exc), retryable=exc.code in ('retrieval_changed', 'read_incomplete'),
                      field=exc.field)
    except LinkReadError as exc:
        return failed(exc.code, str(exc), retryable=exc.retryable, field=exc.field)
    except ReadPoolRetired as exc:
        return failed('retrieval_changed', str(exc), retryable=True)
    except ReadBudgetExceeded:
        return failed('read_incomplete', 'the read deadline was reached before a page could start; retry', retryable=True)
    except (SchemaMismatchError, EmbedderMismatchError):
        raise  # An unusable index refuses every tool with the same index-fault answer.
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        logger.exception('explore_link walk failed')
        # Unlike an index that is briefly unavailable, an unexpected fault needs the operator.
        return failed('links_unavailable', 'links could not be read', action=DOCTOR.action, by=DOCTOR.by)
    assert packet is not None
    return PendingToolResult(packet, audit={'records_read': len(page.items)}, view=replace(view, reference_aliases=page.aliases))


__all__ = ['explore_link']
