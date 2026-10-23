"""MCP tools for exact search, metadata browsing and statistics.

``browse`` and ``fetch_stats`` share one filter compiler and the exact-search
engine's confirmed population (``daecore.server.reads.exact``). Nothing is
ranked: no relevance search, no return credit, no automatic context.
"""
from __future__ import annotations

import logging
import time
from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from daecore import read_posture
from daecore.server.attribution import request_cwd as extract_request_cwd
from daecore.server.lifecycle import get_context
from daecore.server.packets import (
    BrowsePacket,
    PendingToolResult,
    StatsPacket,
    browse_packet,
    fitted_browse_packet,
    stats_packet,
)
from daecore.server.rendering import reply_view
from daecore.server.scoping import resolve_workspace_selection
from daecore.server.tool_runtime import mcp_tool_guard
from daecore.server.tools._arguments import (
    BrowseSection,
    Filters,
    GroupDimension,
    Order,
    StatsSection,
    Workspaces,
)

_RETRYABLE_CODES = frozenset({'retrieval_busy', 'snapshot_changed', 'cursor_stale', 'links_unavailable'})
logger = logging.getLogger(__name__)


def _read_context(workspaces, ctx):
    """Resolve the request's workspace selection and the policy snapshot it binds to."""
    import dataclasses

    from daecore.memory.consent import consent_state
    from daecore.server.reads.pagination import PageError
    from daecore.server.scoping import WorkspaceRegistryUnavailable, load_registry_or_none

    cwd = extract_request_cwd(ctx)
    try:
        selection = resolve_workspace_selection(workspaces, cwd=cwd)
    except WorkspaceRegistryUnavailable as exc:
        raise PageError('metadata_unavailable', str(exc)) from exc
    except ValueError as exc:
        raise PageError('invalid_request', str(exc)) from exc

    def policy_snapshot():
        registry = load_registry_or_none()
        if registry is None:
            raise PageError('metadata_unavailable', 'the workspace registry could not be read')
        if resolve_workspace_selection(workspaces, cwd=cwd) != selection:
            raise PageError('cursor_stale', 'workspace access changed; restart without a cursor')
        return {'registry': dataclasses.asdict(registry), 'consent': consent_state()}

    def resolve_workspace(name: str) -> str:
        from daecore.memory.filtering import resolve_origin_workspace, retained_origin_exists
        from daecore.workspace.scope import (
            AmbiguousWorkspaceError,
            WorkspaceSuffixCollision,
            display_label,
            named_workspaces,
        )

        def retained_origin(workspace_id):
            store = get_context().memory_store(prepare=False)
            if store is None:
                raise PageError('metadata_unavailable', 'retained workspace provenance could not be read')
            with store.backend.metadata_snapshot() as connection:
                return retained_origin_exists(connection, workspace_id)

        registry = load_registry_or_none()
        if registry is None:
            raise PageError('metadata_unavailable', 'the workspace registry could not be read')
        try:
            workspace_id, _label = resolve_origin_workspace(registry, name, retained_origin=retained_origin)
        except PageError:
            raise
        except WorkspaceSuffixCollision as exc:
            raise PageError('metadata_unavailable', 'the workspace registry is damaged; run `daecore doctor`') from exc
        except AmbiguousWorkspaceError as exc:
            names = ', '.join(sorted(display_label(entry, registry) for entry in exc.matches))
            raise PageError('invalid_filter', f'origin_workspace names more than one workspace: {names}') from exc
        except ValueError as exc:
            names = named_workspaces(tuple(sorted(display_label(entry, registry) for entry in registry.workspaces)))
            raise PageError('invalid_filter',
                            f'origin_workspace names no workspace; registered workspaces: {names}') from exc
        return workspace_id

    return selection, policy_snapshot, resolve_workspace


def _lanes(filters, *, links: bool):
    """Open only the authorities needed by the requested population, and the
    index when ``links`` are read: citation statuses and written links live
    there whatever lanes the population reads. Passage labels live in the
    canonical store, so a staged classifier needs it for passages too."""
    from daecore.inference.roles.classifier import current_contract
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable
    from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

    store = None
    if filters.wants_memory:
        store = get_context().memory_store(prepare=False)
    elif current_contract() is not None:
        try:
            store = get_context().memory_store(prepare=False)
        except Exception:  # noqa: BLE001 -- passages still read; their labels report unavailable
            store = None
    if not filters.wants_corpus and not links:
        return store, None
    try:
        searcher = get_context().searcher(allow_build=False)
    except (OSError, EncryptedDbUnavailable, SchemaMismatchError, EmbedderMismatchError, *DB_ERRORS):
        # Exact metadata still reads canonical memory when the independently
        # derived corpus index cannot be opened; the response says so.
        searcher = None
    return store, searcher


@mcp_tool_guard('browse', breach_check=True)
def browse(
    filters: Annotated[Filters | None, Field(description=(
        'An omitted key restricts nothing. `id_prefix`: a nonempty subset. `state`: default `current`. '
        '`created_by` and `contributed_by`: `client` and/or `model`, where null matches unknown attribution; '
        '`contributed_by` also takes `action` and `from` / `to` dates, all matching one retained event. '
        '`source_provider`: an exact provider such as `codex`, for imported memory. `recorded_from` / '
        '`recorded_to`: inclusive YYYY-MM-DD local days; owned memory when saved, imports when their text was '
        "written, passages by document date (undated ones fall outside). `facet`, with `strict` (default "
        "true: the current classifier's contract cut, which only records it scored can pass; false: the "
        'broader stored labels). `scored`: whether the current classifier scored the record; with a `facet`, '
        'false needs `strict: false`. `lifecycle` (`dormant`: outside the active working set, not wrong or '
        'erased) and `tier`: owned memory only. `origin_workspace`: a workspace name, meaning memory '
        "attribution and corpus membership. `contains`: words a record's own text holds, up to 2,000 "
        'characters and 32 distinct words, ignoring case, accents and punctuation; a word with `_`, `.`, `/` '
        'or `-` matches only that whole identifier; null or blank adds no word filter. `match`, with '
        '`contains`: `all` (default: every word, any order), `any` (one or more) or `phrase` (the words in '
        'order). `links` (memory only): `type` (default any) and `direction` (default out); for citations a '
        'memory makes (cites, out) `status` as the index last judged it, or `moved: true`; `absent: true` '
        'lists memory without such a link. `archived` (source passages only): true adds passages of archived '
        'documents (an `archive` or `archived` folder, configuration, or an opening status such as '
        'Superseded), each marked `archived: true`.'
    ))] = None,
    workspaces: Workspaces = 'current',
    order: Annotated[Order, Field(description=(
        'By `recorded_at`; equal times go by id the same way, and undated passages come last either way.'
    ))] = 'newest_first',
    include: Annotated[list[BrowseSection] | None, Field(description=(
        'Distinct names. `record_facts` adds, by item id in item order, each applicable classification state, '
        'citation count, lifecycle and tier; a complete classification is a stored stamp, not a claim about '
        'truth or currency. `full_text` adds each item\'s whole body in place of its preview, so a page may '
        'hold fewer items. `totals` counts every page exactly, or says why it could not.'
    ))] = None,
    cursor: Annotated[str | None, Field(description=(
        'The `cursor` the previous page returned, with the same filters, order and workspaces; `include` may '
        'change. Omit to start.'
    ))] = None,
    ctx: Context | None = None,
) -> BrowsePacket:
    """The first choice for exact selection and chronology: list records that
    meet exact criteria, such as words in their own text, author, time,
    workspace, labels, lifecycle or links. Use it when every match matters
    rather than the best, to trace a topic over time, or when recall falls
    short. Nothing is ranked by relevance. `fetch_stats` counts and groups the
    same population; `include: ["totals"]` gives a listing's exact size;
    `inspect` reads one item whole.

    By default it lists current eligible memory (installation-global) and the
    selected workspaces' source passages, archived documents only with
    `archived`. A memory-only filter leaves passages out. `contains` searches
    each record's own text, never generated titles or headings.

    For a topic's history, pass `order="oldest_first"` and
    `filters={"contains": "retry limit", "state": "all"}`: retired revisions
    then show `current: false`, `invalid_at` and, when a replacement exists,
    `replaced_by`.

    Each item gives its short `id`, `content` (a preview centered on the first
    match; `shortened` when cut), `roles` and `recorded_at` with `time_basis`:
    when owned memory was saved or an import's text written (`source_written`),
    a passage's own or document date, else when the index first saw it
    (`first_indexed`: sorted last, outside date filters); `time_precision: day`
    marks a date known only to the day. Passages carry `source_path` and
    `section_path`; owned memory names its known creator in `created_by`,
    imports their `source_provider`. `roles`: the
    classifier's labels, strongest first; `observation` when none clears the
    cut, null when unscored. `more` names the optional `record_facts` and
    `full_text`; a body too large for one page is shortened with
    `original_chars`.

    A page holds at most 20 items. A `cursor` means more may remain, even after
    a short or empty page. No cursor ends the scan; its notices name what it
    could not read, and nothing outside the selection was searched. An empty
    listing's `next` names filter changes to try. Errors say whether to retry
    or what to fix.
    """
    from daecore.memory.filtering import FilterError, compile_filters
    from daecore.server.reads.browse import browse_projection, browse_request
    from daecore.server.reads.exact import read_exact_page
    from daecore.server.reads.pagination import PageError
    from daecore.server.reply_views import IncludeError, validate_include
    from daecore.time_utils import calendar as process_calendar

    started = time.perf_counter()
    # One calendar resolves this request's dates and shows its times.
    calendar = process_calendar()

    def failed(code: str, message: str):
        return PendingToolResult(browse_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                              code=code, error=message, retryable=code in _RETRYABLE_CODES))

    try:
        sections = validate_include('browse', include)
    except IncludeError as exc:
        return failed('invalid_request', str(exc))
    try:
        selection, policy_snapshot, resolve_workspace = _read_context(workspaces, ctx)
        compiled = compile_filters(filters, resolve_workspace=resolve_workspace, calendar=calendar)
        request = browse_request(compiled, order=order)
        store, searcher = _lanes(compiled, links=compiled.links is not None)
        page = read_exact_page(
            request, searcher=searcher, memory_backend=store.backend if store else None,
            selection=selection, policy_snapshot=policy_snapshot, cursor=cursor,
            count_totals='totals' in sections, calendar=calendar,
        )
    except (PageError, FilterError) as exc:
        return failed(exc.code, str(exc))
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        if not read_posture.active():
            logger.exception('browse metadata read failed')
        return failed('metadata_unavailable', 'metadata could not be read; run daecore doctor')
    view = reply_view(workspaces, selection.workspace_ids, include=sections)
    packet = fitted_browse_packet(lambda count: browse_projection(page.prefix(count), calendar=calendar),
                                  len(page.matches), duration_ms=(time.perf_counter() - started) * 1000, view=view)
    return PendingToolResult(packet, audit={'records_read': packet['count']}, view=view)


@mcp_tool_guard('fetch_stats', breach_check=True)
def fetch_stats(
    filters: Annotated[Filters | None, Field(description=(
        "The closed filter object `browse` takes; as there, `state` defaults to `current`, so retired "
        'revisions count only under `retired` or `all`. Its `strict` decides which records a `facet` filter '
        'selects; the report counts both cuts either way.'
    ))] = None,
    workspaces: Workspaces = 'current',
    group_by: Annotated[list[GroupDimension] | None, Field(description=(
        'At most two of id_prefix, creator_client, creator_model, contributor_client, contributor_model, '
        'contributor_action, source_provider, facet (stored labels), strict_facet (contract cut), lifecycle, '
        'tier, origin_workspace. Contributor dimensions keep same-event correlation and can overlap, so their '
        'buckets need not sum to the total. Unknown attribution, or the strict facet of a record the current '
        'classifier never scored, is an explicit null bucket; a value a record kind cannot carry is '
        '`inapplicable`.'
    ))] = None,
    include: Annotated[list[StatsSection] | None, Field(description=(
        'Optional distinct names: attribution (known, unknown and inapplicable creator coverage; a generic '
        'host-agent fallback is unknown unless a retained event names the client); classification (owned '
        'revisions in any selected state carrying a complete stamp from any classifier); citations (current '
        'owned bodies with at least one citation); facets (loose stored labels, strict current-classifier '
        'contract labels and unscored records; one record can carry several); links (body and note citations '
        'by indexed status, including pending and probable moves, and written links in owned bodies, active '
        'notes and selected source files by what they resolve to for this reader); snapshot (the memory and '
        'index revisions read). Each report\'s `population` field is its denominator; `more` names omitted reports. '
        'Duplicates are invalid_request.'
    ))] = None,
    ctx: Context | None = None,
) -> StatsPacket:
    """When recall falls short, every match must be counted rather than the best
    shown, or an investigation needs exact counts, count matching records and
    optionally group them: how many records hold exact words, how many memories a
    model wrote, what one provider holds, how records split by facet, lifecycle,
    tier or workspace. `browse` lists the same population item by item; these
    counts say nothing about one query's relevance.

    The default returns `totals` by id prefix and any requested `groups`, and
    `population` lanes only when filters leave out a requested lane. Memory is
    installation-global; source passages come from the selected workspaces. Counts
    are exact for the population and read snapshot: an aggregate that could not
    finish reports `complete: false` with its `reason`, never an estimate. `more`
    lists available report names; each report is computed when `include` requests it.
    Unknown counts and null grouping
    buckets stay distinct from zero; `inapplicable` means that kind of record cannot
    carry the grouped value. Overlapping labels or contributions need not sum to
    the totals.

    Errors say whether to retry or what to narrow or fix. Passages of archived
    documents count only with `archived`; `health` counts them per workspace.
    Read-only: no lifecycle credit.
    """
    from daecore.memory.filtering import FilterError, compile_filters
    from daecore.server.reads.exact import compile_group_by
    from daecore.server.reads.exact import fetch_stats as _fetch_stats
    from daecore.server.reads.pagination import PageError
    from daecore.server.reply_views import IncludeError, validate_include

    started = time.perf_counter()

    def failed(code: str, message: str):
        return PendingToolResult(stats_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                             code=code, error=message, retryable=code in _RETRYABLE_CODES))

    try:
        sections = validate_include('fetch_stats', include)
    except IncludeError as exc:
        return failed('invalid_request', str(exc))
    try:
        selection, policy_snapshot, resolve_workspace = _read_context(workspaces, ctx)
        from daecore.time_utils import calendar as process_calendar

        compiled = compile_filters(filters, resolve_workspace=resolve_workspace, calendar=process_calendar())
        dimensions = compile_group_by(group_by)
        store, searcher = _lanes(compiled, links=compiled.links is not None or 'links' in sections)
        result = _fetch_stats(
            compiled, searcher=searcher, memory_backend=store.backend if store else None,
            selection=selection, policy_snapshot=policy_snapshot, group_by=dimensions, include=sections,
        )
    except (PageError, FilterError) as exc:
        return failed(exc.code, str(exc))
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        if not read_posture.active():
            logger.exception('fetch_stats metadata read failed')
        return failed('metadata_unavailable', 'metadata could not be read; run daecore doctor')
    view = reply_view(workspaces, selection.workspace_ids, include=sections)
    return PendingToolResult(stats_packet(result, duration_ms=(time.perf_counter() - started) * 1000, view=view),
                             audit={'records_read': int((result.get('totals') or {}).get('records', 0))}, view=view)


__all__ = ['browse', 'fetch_stats']
