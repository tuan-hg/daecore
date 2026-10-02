"""MCP tools for exact metadata browsing and statistics.

``browse`` and ``fetch_stats`` share one filter compiler and one eligible
population owner (``daecore.server.search.browse``). They read compact
metadata only: no relevance search, no return credit, no automatic context.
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
from daecore.server.packets import (
    BrowsePacket,
    PendingToolResult,
    StatsPacket,
    browse_packet,
    stats_packet,
)
from daecore.server.scoping import resolve_workspace_selection
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import Workspaces

_RETRYABLE_CODES = frozenset({'retrieval_busy', 'snapshot_changed', 'cursor_stale', 'links_unavailable'})
logger = logging.getLogger(__name__)


def _read_context(workspaces, ctx):
    """Resolve the request's workspace selection and the policy snapshot it binds to."""
    import dataclasses

    from daecore.memory.consent import consent_state
    from daecore.server.scoping import _load_registry_or_none
    from daecore.server.search.browse import BrowseError

    cwd = extract_request_cwd(ctx)
    try:
        selection = resolve_workspace_selection(workspaces, cwd=cwd)
    except ValueError as exc:
        raise BrowseError('invalid_request', str(exc)) from exc

    def policy_snapshot():
        registry = _load_registry_or_none()
        if registry is None:
            raise BrowseError('metadata_unavailable', 'the workspace registry could not be read')
        if resolve_workspace_selection(workspaces, cwd=cwd) != selection:
            raise BrowseError('cursor_stale', 'workspace access changed; restart without a cursor')
        return {'registry': dataclasses.asdict(registry), 'consent': consent_state()}

    def resolve_workspace(name: str) -> str:
        try:
            resolved = resolve_workspace_selection([name], cwd=cwd)
        except ValueError as exc:
            raise BrowseError('invalid_filter', f'origin_workspace: {exc}') from exc
        return resolved.workspace_ids[0]

    return selection, policy_snapshot, resolve_workspace


def _lanes(filters, *, links: bool):
    """Open only the authorities needed by the requested population, and the
    index when ``links`` are read: citation statuses and written links live
    there whatever lanes the population reads."""
    from daecore.storage.database.encrypted import DB_ERRORS, EncryptedDbUnavailable
    from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

    store = get_context().memory_store(prepare=False) if filters.wants_memory else None
    if not filters.wants_corpus and not links:
        return store, None
    try:
        searcher = get_context().searcher(allow_build=False)
    except (OSError, EncryptedDbUnavailable, SchemaMismatchError, EmbedderMismatchError, *DB_ERRORS):
        # Exact metadata still reads canonical memory when the independently
        # derived corpus index cannot be opened; the response says so.
        searcher = None
    return store, searcher


def _audit(tool: str, *, records_read: int, started: float) -> None:
    try:
        from daecore.observability.event_log import append_mcp_event

        append_mcp_event('read_audit', 'info', tool=tool, records_read=records_read,
                         duration_ms=round((time.perf_counter() - started) * 1000, 1))
    except Exception:  # noqa: BLE001 - telemetry cannot break a successful read
        pass


@mcp.tool(structured_output=False)
@mcp_tool_guard('browse', breach_check=True)
def browse(
    filters: Annotated[dict | None, Field(description=(
        'Optional closed object; an omitted key restricts nothing. `id_prefix`: a nonempty subset of `mem_`, '
        '`imp_`, `corp_`. `state`: `current` (default), `retired` or `all`. `created_by` and `contributed_by`: '
        'objects with `client` and/or `model`, where null matches unknown attribution; `contributed_by` also '
        'takes `action` (created, reaffirmed, reinforced, annotated, superseded, reverted, cited) and `from` / '
        '`to` dates, all matching one and the same retained event. `source_provider`: an exact provider string '
        'such as `codex`, for imported memory. `recorded_from` / '
        "`recorded_to`: inclusive YYYY-MM-DD dates; for memory the day it was recorded, for a source passage its "
        "document's own date (undated passages sort last). `facet`: trap, decision, constraint, mechanism, "
        "procedure or observation, with `strict` (default true: the current classifier's contract cut over "
        'stored scores, which only '
        'records it scored can pass; false: the broader stored labels). `scored`: true for records the current '
        'classifier scored, false for the rest, stamped by an older or foreign classifier or by none; with a '
        '`facet`, false needs `strict: false`. `lifecycle` (`active`, `dormant`) and `tier` (`short`, `long`): '
        'owned memory only. `origin_workspace`: a workspace name, meaning memory attribution and corpus '
        'membership. `contains`: up to 200 characters; memory whose text holds those words in that order, '
        'ignoring case, accents and the punctuation between them (source passages are not searched). `links` '
        '(memory only): `type` cites, links_to, replaced_by or any (default); `direction` out (default), in or '
        'both; for citations a memory makes (cites, out) `status` current, modified, stale or unresolved as '
        'the index last judged it, or `moved: true`; `absent: true` lists memory without such a link.'
    ))] = None,
    workspaces: Workspaces = 'current',
    order: Annotated[str, Field(description=(
        '`recorded_desc` (default) or `recorded_asc`; ties go by id and undated records come last.'
    ))] = 'recorded_desc',
    cursor: Annotated[str | None, Field(description=(
        'The `cursor` the previous page returned, with every other argument unchanged. Omit to start.'
    ))] = None,
    ctx: Context | None = None,
) -> BrowsePacket:
    """List records that exactly match metadata filters, by recorded time, without relevance.

    Use when the question is "what is there" rather than "what is relevant":
    which memories a client or model wrote, what was recorded in a period,
    what one import provider holds, which memories have stale citations,
    every current decision. `recall` ranks by relevance, `fetch_stats`
    counts the same populations, and `inspect` reads one record in full.

    By default the population is every current eligible record: memory
    (installation-global) and the selected workspaces' source passages.
    `population` names the lanes actually read; a filter only memory can
    carry leaves passages out. Each item has a short `id`, `recorded_at`
    (when memory was written, or a passage's own document date, so both order
    together), `current`, `content_types`, a bounded `excerpt` (`shortened`
    when cut), `workspace_id` and `created_by` (client and model, null when
    unknown). Where they apply: `source_path` and `section_path` for a
    passage, `source_provider` for imported memory, and for owned memory its
    `classification` (`complete`, `pending` or `unavailable`), `citations`
    count, `lifecycle` and `tier` at the time of the read. Nothing is ranked.

    A page holds at most 20 items and a `cursor` when more may remain. An
    unreadable record is omitted with a notice but keeps its place, so a
    short or empty page can still carry a cursor; continue it rather than
    reading the page as the end. `cursor_stale` or `snapshot_changed`
    (retryable) means start again without the cursor; `invalid_filter` names
    the filter to fix; `response_limit` means narrow the filters. To see which
    values a population holds, use `fetch_stats` with `group_by`.
    """
    from daecore.server.search.browse import BrowseError, browse_page, compile_filters

    started = time.perf_counter()

    def failed(code: str, message: str):
        return PendingToolResult(browse_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                              code=code, error=message, retryable=code in _RETRYABLE_CODES))

    try:
        selection, policy_snapshot, resolve_workspace = _read_context(workspaces, ctx)
        compiled = compile_filters(filters, resolve_workspace=resolve_workspace)
        store, searcher = _lanes(compiled, links=compiled.links is not None)
        page = browse_page(
            compiled, searcher=searcher, memory_backend=store.backend if store else None,
            selection=selection, policy_snapshot=policy_snapshot, order=order, cursor=cursor,
        )
    except BrowseError as exc:
        return failed(exc.code, str(exc))
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        logger.exception('browse metadata read failed')
        return failed('metadata_unavailable', 'metadata could not be read; run daecore doctor')
    _audit('browse', records_read=len(page['items']), started=started)
    return PendingToolResult(browse_packet(page, duration_ms=(time.perf_counter() - started) * 1000))


@mcp.tool(structured_output=False)
@mcp_tool_guard('fetch_stats', breach_check=True)
def fetch_stats(
    filters: Annotated[dict | None, Field(description=(
        "The closed filter object `browse` takes. Its `strict` decides which records a `facet` filter "
        'selects; the report counts both cuts either way.'
    ))] = None,
    workspaces: Workspaces = 'current',
    group_by: Annotated[list[str] | None, Field(description=(
        'At most two of record_type, creator_client, creator_model, contributor_client, contributor_model, '
        'contributor_action, source_provider, facet (stored labels), strict_facet (contract cut), lifecycle, '
        'tier, origin_workspace. Contributor dimensions keep same-event correlation and can overlap, so their '
        'buckets need not sum to the total. Unknown attribution, or the strict facet of a record the current '
        'classifier never scored, is an explicit null bucket; a value a record kind cannot carry is '
        '`inapplicable`.'
    ))] = None,
    ctx: Context | None = None,
) -> StatsPacket:
    """Count a population exactly: totals, attribution, classification, citations, facets and links.

    Use for questions such as how many memories exist, how many a model
    wrote, how many carry citations or a complete classification, or how a
    population splits by provider, facet, lifecycle, tier or workspace.
    `browse` lists the same populations item by item. This is not relevance
    search and not a report on one query's retrieval.

    Returns `totals` by record type, `attribution` (creator coverage), and
    `classification` and `citations` coverage, each naming the population it
    counts: classification covers every owned revision the population holds,
    citations only current bodies. `facets` gives both cuts, `loose` (stored
    labels) and `strict` (the current classifier's contract cut, with
    `unscored` for items without usable scores from that classifier; `scored: false` in browse lists
    them). `links` counts citations by status and written links by what they
    resolve to, as this reader may see them. `snapshot` names the state the
    counts came from and `groups` holds the requested buckets. Counts are
    exact for the named population and snapshot: an aggregate that could not
    finish, or a lane that could not be opened, reports `complete: false`
    with its `reason`, never an estimate.

    `invalid_filter` or `invalid_group` names what to fix; `group_cardinality`
    or `response_limit` means narrow the filters or grouping; `retrieval_busy`
    or `snapshot_changed` (retryable) means ask again. Archived source per
    workspace is counted by `health`.
    """
    from daecore.server.search.browse import BrowseError, compile_filters, compile_group_by
    from daecore.server.search.browse import fetch_stats as _fetch_stats

    started = time.perf_counter()

    def failed(code: str, message: str):
        return PendingToolResult(stats_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                             code=code, error=message, retryable=code in _RETRYABLE_CODES))

    try:
        selection, policy_snapshot, resolve_workspace = _read_context(workspaces, ctx)
        compiled = compile_filters(filters, resolve_workspace=resolve_workspace)
        dimensions = compile_group_by(group_by)
        store, searcher = _lanes(compiled, links=True)
        result = _fetch_stats(
            compiled, searcher=searcher, memory_backend=store.backend if store else None,
            selection=selection, policy_snapshot=policy_snapshot, group_by=dimensions,
        )
    except BrowseError as exc:
        return failed(exc.code, str(exc))
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        logger.exception('fetch_stats metadata read failed')
        return failed('metadata_unavailable', 'metadata could not be read; run daecore doctor')
    _audit('fetch_stats', records_read=int((result.get('totals') or {}).get('records', 0)), started=started)
    return PendingToolResult(stats_packet(result, duration_ms=(time.perf_counter() - started) * 1000))


__all__ = ['browse', 'fetch_stats']
