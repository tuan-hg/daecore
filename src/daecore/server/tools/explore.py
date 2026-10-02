"""MCP tool for following written links: citations and document links from one known item.

The walk engine and graph live in ``daecore.server.search``; this tool binds
one request to the reader's access, the serving index generation and the
daemon's continuation cache, and reports refusals with a stable code.
"""
from __future__ import annotations

import logging
import time
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore.server.application import mcp
from daecore.server.attribution import request_cwd as extract_request_cwd
from daecore.server.lifecycle import get_context
from daecore.server.packets import ExplorePacket, PendingToolResult, explore_packet
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import Workspaces

logger = logging.getLogger(__name__)
_RESTART = 'call explore_link again without a cursor'
# What a caller can do about a starting item that cannot be walked.
_ROOT_ACTIONS = {
    'retired': 'call explore_link again with history=true',
    'ambiguous_root': 'name the file through one workspace, or give a longer id',
    'root_too_large': 'start from a narrower heading, or explore without structure',
}


def _lanes():
    """The serving index a walk reads, or a refusal, and the canonical store:
    None while no memory was ever written, when documents still link."""
    from daecore.server.search.links import LinkReadError
    from daecore.storage.database.encrypted import DB_ERRORS, EncryptedDbUnavailable
    from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

    try:
        searcher = get_context().searcher(allow_build=False)
    except (OSError, EncryptedDbUnavailable, SchemaMismatchError, EmbedderMismatchError, *DB_ERRORS) as exc:
        raise LinkReadError('links_unavailable', 'the search index is not available; retry shortly',
                            retryable=True) from exc
    if searcher is None:
        raise LinkReadError('links_unavailable', 'the search index is not available; retry shortly', retryable=True)
    return searcher, get_context().memory_store(prepare=False)


def _audit(*, items: int, started: float) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event('read_audit', 'info', tool='explore_link', records_read=items,
                         duration_ms=round((time.perf_counter() - started) * 1000, 1))
    except Exception:  # noqa: BLE001 - telemetry cannot break a successful read
        pass


@mcp.tool(structured_output=False)
@mcp_tool_guard('explore_link', breach_check=True)
def explore_link(
    root: Annotated[str, Field(description=(
        'Exactly one starting item: an id a read tool returned (`mem_`, `imp_`, `corp_` or `doc_`; the short '
        'form shown or any unique prefix of at least 8 characters after the underscore), or an indexed '
        'workspace-relative file path, optionally `path#heading`.'
    ))],
    direction: Annotated[str, Field(description='`both` (default), `outgoing` or `incoming`.')] = 'both',
    depth: Annotated[int, Field(description=(
        'Hops from the root, 1 (default) to 3; more hops also follow the links of the items reached.'
    ))] = 1,
    mentions: Annotated[bool, Field(description=(
        'Also follow file paths written in prose or code, which are otherwise only counted.'
    ))] = False,
    history: Annotated[bool, Field(description=(
        'Also reach retired memories and archived documents, and follow corrections (`replaced_by`, labeled '
        'replace or merge).'
    ))] = False,
    structure: Annotated[bool, Field(description=(
        'Also follow child headings (`contains`), the enclosing heading or file (`part_of`) and adjacent '
        'headings in file order (`next`, `previous`), with bounded outlines.'
    ))] = False,
    workspaces: Workspaces = 'current',
    cursor: Annotated[str | None, Field(description=(
        'The `cursor` the previous page returned, with every other argument unchanged. Omit to start.'
    ))] = None,
    ctx: Context | None = None,
) -> ExplorePacket:
    """Follow the links around one known item to discover further evidence.

    Use when one returned memory or passage needs its evidence trail, when
    the memories relying on a file or section matter, or when a `support`
    flag says cited evidence changed. Start from one item; explore another
    with a separate call only when it matters, never every recall result.
    Not a search: nothing is ranked, no model runs, nothing is written, and a
    link is only what an agent or a document wrote, never proof. `inspect`
    reads one item in full; `inspect(id, links=true)` lists every link around
    it, including those a walk does not follow.

    The default walks one hop both ways over deliberate links: citations,
    explicit links, and from a memory the other memories citing the same
    passage or section (labeled `shared`). Stale citations, mentions, and
    links that do not resolve or await the index are counted in `skipped`,
    not followed, as is an item too large for a page (`oversized`). What you
    may not see is neither followed nor counted.

    Each item appears once, on one shortest path: a short `id`, `kind`,
    `depth`, an exact `excerpt`, `via` (the ids from the root) and the links
    on that path: a discovery path, not every relationship among the items.
    A file shows its `file` path and a `corp_` root its exact `passage`. A
    citation carries its `status` (`current`, `modified` or `stale`, of the
    cited words against the indexed file) and `moved_to` when its file
    probably moved.

    A page holds at most 20 items. `status` is `partial` with a `cursor`,
    `complete` when the depth is exhausted, or `limit_reached` when the walk's
    allowance ran out, never reported complete. `links_changed` means links
    you can see changed during the walk. A refusal carries a `code`, and a
    root or cursor refusal an `action` saying what to do: `not_available`,
    `retired`, `ambiguous_root`, `root_too_large`, a cursor code (start again
    without it); also `invalid_request`, or retryable `index_busy` or
    `links_unavailable`.
    """
    from daecore.server.search.link_walks import WalkRequest, WalkRestart, WalkRootError
    from daecore.server.search.links import LinkReadError, explore_page, reader_access
    from daecore.storage.database.read_pool import ReadPoolUnavailable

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

    class PacketRefused(Exception):
        """The assembled response cannot be served; keep the prior cursor."""

    def prepare(page):
        nonlocal packet
        packet = explore_packet({
            'root': page.root, 'items': [dict(item.presentation) for item in page.items],
            'skipped': page.skipped, 'status': page.status, 'cursor': page.cursor,
            'links_changed': page.links_changed,
        }, duration_ms=(time.perf_counter() - started) * 1000, notices=notices)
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
        return failed(exc.code, str(exc), retryable=exc.code == 'index_busy', action=_RESTART)
    except LinkReadError as exc:
        return failed(exc.code, str(exc), retryable=exc.retryable)
    except ReadPoolUnavailable as exc:
        return failed('index_busy', str(exc), retryable=True)
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        logger.exception('explore_link walk failed')
        return failed('links_unavailable', 'links could not be read; run daecore doctor')
    _audit(items=len(page.items), started=started)
    assert packet is not None
    return PendingToolResult(packet)


__all__ = ['explore_link']
