"""MCP tool for following written links: citations and document links from one known item.

The walk engine and graph live in ``daecore.server.reads``; this tool binds
one request to the reader's access, the serving index generation and the
daemon's continuation cache, and reports refusals with a stable code.
"""
from __future__ import annotations

import logging
import time
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.request_deadline import ReadBudgetExceeded, read_budget
from daecore.server.attribution import request_cwd as extract_request_cwd
from daecore.server.lifecycle import get_context
from daecore.server.notices import tool_notice
from daecore.server.packets import ExplorePacket, PendingToolResult, explore_packet
from daecore.server.reads.link_walks import Direction
from daecore.server.rendering import reply_view
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import Workspaces
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

logger = logging.getLogger(__name__)
_RESTART = 'call explore_link again without a cursor'
# What a caller can do about a starting item that cannot be walked.
_ROOT_ACTIONS = {
    'ambiguous_root': 'name the file through one workspace, or give a longer id',
    'root_too_large': 'start from a narrower heading, or explore without structure',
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
        'workspace-relative file path, optionally `path#heading`.'
    ))],
    direction: Annotated[Direction, Field(description='`both` (default), `outgoing` or `incoming`.')] = 'both',
    depth: Annotated[int, Field(description=(
        'Hops from the root, 1 (default) to 3; more hops also follow the links of the items reached.'
    ))] = 1,
    mentions: Annotated[bool, Field(description=(
        'Also follow resolvable file paths written in inline code and section references.'
    ))] = False,
    history: Annotated[bool, Field(description=(
        'Also reach noncurrent memories and follow replacement links '
        '(`replaced_by`). Each replacement link states how it was formed.'
    ))] = False,
    structure: Annotated[bool, Field(description=(
        'Also follow child headings (`contains`), the enclosing heading or file (`part_of`) and adjacent '
        'headings in file order (`next`, `previous`), with bounded outlines. From a passage, only the enclosing '
        'heading or file.'
    ))] = False,
    workspaces: Workspaces = 'current',
    cursor: Annotated[str | None, Field(description=(
        'The `cursor` the previous page returned, with every other argument unchanged. Omit to start.'
    ))] = None,
    ctx: Context | None = None,
) -> ExplorePacket:
    """Walk the links around one known memory, passage or file to find related
    evidence: what it cites, what cites it, and other memories citing the same
    source, up to three hops, without ranking, a model or any write.

    Use when recall's `support` flag says cited evidence changed, when one
    returned item needs its evidence trail, or when the memories relying on a
    file or section matter, for example before changing it. Start from one
    item; explore another with a separate call only when it matters, never
    every recall result. Not a search. `inspect` reads one item in full, and
    inspect(id, links=true) lists its citations and written links, including
    unresolved ones a walk does not follow.

    Effective use: to find what relies on a file before editing it, use its
    path as `root` with direction `incoming`; to trace a memory's evidence,
    its id with `outgoing` and depth 2; to follow a decision through its
    replacements, add history=true; to read a passage's whole section, add
    structure=true and inspect the `doc_` it reaches.

    Arguments: `root` (required): one id a read tool returned (`mem_`, `imp_`,
    `corp_` or `doc_`; the short form or a unique prefix of at least 8
    characters after the underscore), or an indexed workspace-relative file
    path, optionally `path#heading`. `direction` (default `both`): `outgoing`,
    `incoming` or `both`. `depth` (default 1): hops from the root, 1 to 3.
    `mentions` (default false): also follow file paths written in inline code
    and section references. `history` (default false): follow replacement links (`replaced_by`), including retained decisions
    whose successor routes are unavailable. Retired roots and targets are ordinary items. `structure` (default false): also follow child headings,
    the enclosing heading or file, and adjacent headings; from a passage, only
    the enclosing heading or file. `workspaces`
    (default `current`): whose documents count: `current`, `all` or a list of
    enabled workspace names. `cursor` (default none): the previous page's
    cursor, with every other argument unchanged.

    Reading the reply: by default the walk follows deliberate links one hop
    both ways: citations, explicit links, and from a memory the other memories
    citing the same passage or section (`shared`). Each item appears once, on
    one shortest path, with a short `id`, `kind`, `depth`, `recorded_at` and
    `time_basis`, exact `content`
    (`shortened` when cut), `via` (the ids from the root) and `links` (the hop
    that reached it). A memory with notes carries `annotations`: their
    `total`, the dated notes shown in `items` and, while some are not shown,
    a `hint`; no `annotations` means no notes. A citation carries its
    `status` (`current`, `modified` or `stale`) and `moved_to` when its file
    probably moved. Stale citations,
    mentions, links that do not resolve or await the index, and items too
    large for a page (`oversized`) are counted in `skipped`, not followed; outside files and web addresses are counted as `outside`. Unknown paths
    remain unresolved, with a notice when a completed file scan is unavailable.
    Incoming links come from current memories; retired targets remain reachable. A page holds at most 20
    items; `status` is `partial` with a `cursor`, `complete`, or
    `limit_reached` when the walk's allowance ran out. `links_changed` means
    links changed during the walk. A link is what an agent or a document
    wrote, never proof.

    Refusals: an ambiguous root (`ambiguous_root`): name the file through one workspace or
    give a longer id. A root too large (`root_too_large`): start from a
    narrower heading, or explore without structure. An unknown root: start
    from an id a read tool returned or an indexed file path. A cursor that no
    longer fits (`cursor_stale`, `invalid_cursor`, `walk_expired`,
    `path_changed`): call again without it. `retrieval_changed` is `retryable`: retry
    shortly.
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
            root, direction=direction, depth=depth,
            mentions=bool(mentions), history=bool(history), structure=bool(structure),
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

    def prepare(page):
        nonlocal packet
        packet = explore_packet({
            'root': page.root, 'items': [dict(item.presentation) for item in page.items],
            'skipped': page.skipped, 'status': page.status, 'cursor': page.cursor,
            'links_changed': page.links_changed,
        }, duration_ms=(time.perf_counter() - started) * 1000, notices=[*notices, *([tool_notice('names_unchecked')] if page.names_pending else [])],
           first_page=cursor is None, view=view)
        if not packet['ok']:
            raise PacketRefused

    try:
        searcher, store = _lanes()
        page = explore_page(
            request, cursor=cursor, searcher=searcher, store=store, access=access, cache=get_context().link_walks,
            validate_page=prepare,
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
    return PendingToolResult(packet, audit={'records_read': len(page.items)}, view=view)


__all__ = ['explore_link']
