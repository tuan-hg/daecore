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
from daecore.memory.name_files import NameFileError
from daecore.request_deadline import ReadBudgetExceeded, read_budget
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
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

_RETRYABLE_CODES = frozenset({'retrieval_changed', 'snapshot_changed', 'cursor_stale', 'links_unavailable', 'names_unavailable', 'read_incomplete'})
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
            with store.database.metadata_snapshot() as connection:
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


def _lanes(filters, *, links: bool, support: bool = False, names: bool = False):
    """Open only the authorities needed by the requested population, and the
    index when ``links`` are read: citation statuses and written links live
    there whatever lanes the population reads. Passage labels live in the
    canonical store, so a staged classifier needs it for passages too."""
    from daecore.classifier.labels import current_contract
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable

    store = None
    if filters.wants_memory:
        store = get_context().memory_store(prepare=False)
    elif current_contract() is not None:
        try:
            store = get_context().memory_store(prepare=False)
        except Exception:  # noqa: BLE001 -- passages still read; their labels report unavailable
            store = None
    if not filters.wants_corpus and not links and not ((support or names) and filters.wants_memory):
        return store, None
    try:
        searcher = get_context().searcher(allow_build=False)
    except (OSError, EncryptedDbUnavailable, *DB_ERRORS):
        # Exact metadata still reads canonical memory when the independently
        # derived corpus index cannot be opened; the response says so. An
        # unusable index is a fault instead, refused for every tool.
        searcher = None
    return store, searcher


@mcp_tool_guard('browse', breach_check=True)
@read_budget()
def browse(
    filters: Annotated[Filters | None, Field(description=(
        'Omitted keys add no restriction. `id_prefix`: nonempty subset. `state`: default `current`. '
        '`created_by` and `contributed_by`: `client` and/or `model`, where null matches unknown attribution; '
        '`contributed_by` also takes `action` and `from` / `to` dates, all matching one retained event, or '
        'for `annotated` one current note by its last writer and write time. '
        '`source_provider`: exact imported memory provider, such as `codex`. `recorded_from` / '
        '`recorded_to`: inclusive YYYY-MM-DD local days; owned memory when saved, imports when their text was '
        'written, passages by document date (undated ones fall outside). `lifecycle` (`dormant`: outside the '
        'active working set, not wrong or erased) and `tier`: current owned memory only. `origin_workspace`: a '
        'workspace name, meaning memory '
        "attribution and corpus membership. `contains`: words a record's own text holds, up to 2,000 "
        'characters and 32 distinct words, ignoring case, accents and punctuation; a word with `_`, `.`, `/` '
        'or `-` matches only that whole identifier; blank adds no word filter. `match`, with '
        '`contains`: `all` (default: every word, any order), `any` (one or more) or `phrase` (the words in '
        'order). `links` (memory only): `kind` (default any) and `direction` (default out); for citations a '
        'memory makes (cites, out) `status` as the index last judged it, including moved and pending; `absent: true` '
        'lists memory without such a link. `named_file`: a file path or filename in the selected workspaces; '
        'matches may be clear or possible. With it, `named_file_match` selects `clear` or `possible`.'
    ))] = None,
    workspaces: Workspaces = 'current',
    order: Annotated[Order, Field(description=(
        'By `recorded_at`; equal times go by id the same way, and undated passages come last either way.'
    ))] = 'newest_first',
    include: Annotated[list[BrowseSection] | None, Field(description=(
        'Distinct names. `record_facts` adds, by item id in item order, each applicable citation count, '
        'lifecycle and tier. `full_text` adds each item\'s whole body in place of its preview, so a page may '
        'hold fewer items. `totals` counts every page exactly, or says why it could not.'
    ))] = None,
    cursor: Annotated[str | None, Field(description=(
        'The `cursor` the previous page returned, with the same filters, order and workspaces; `include` may '
        'change. Omit to start.'
    ))] = None,
    ctx: Context | None = None,
) -> BrowsePacket:
    """List saved memory and document passages that exactly match filters,
    20 per page in date order. Use for exhaustive lists, authorship or history.
    Use recall for relevant answers, fetch_stats for counts, and inspect for
    one item in full.

    Arguments: filters defaults to none and accepts only the keys below.
    workspaces defaults to current; use all or enabled workspace names to
    select document and named-file evidence. Memory itself comes from every
    workspace. order is newest_first (default) or oldest_first by recorded_at;
    equal times sort by id and undated passages come last. include accepts
    record_facts (citation count, lifecycle, tier), full_text (whole bodies;
    fewer items per page), and totals (exact counts or why unavailable).
    cursor continues a page with the same filters, order and workspaces;
    include may change. Omit cursor to start.

    Filters: id_prefix selects mem_, imp_, corp_; state is current (default),
    retired or all. created_by accepts client and/or model; null matches unknown
    attribution. contributed_by also takes action and from/to dates, all
    matching one retained event, or one current note for annotated. Actions:
    created, reaffirmed, readopted, reinforced, annotated, corrected, reverted,
    cited. source_provider names an imported provider. origin_workspace names
    memory attribution or corpus membership. lifecycle (active, dormant) and
    tier (short, long) apply to current owned memory; dormant means outside
    the working set, not wrong or erased.

    contains matches the body's words, ignoring case, accents and punctuation:
    up to 2,000 characters and 32 distinct words. An identifier containing _,
    ., / or - matches only as a whole. match is all (default), any or phrase;
    blank contains adds no restriction. recorded_from/to are inclusive local
    days: memory save time, imported text's write time or document date;
    undated passages fall outside. links is memory-only: kind (cites,
    points_to, mentions, replaces, any), direction (out by default, in or both),
    status for outgoing cites (current, changed, gone, moved, pending,
    unresolved), or absent:true to find records without that relationship.

    named_file is a path or filename in the selected workspaces, including code
    files; a name is not a link. Bare names in memory apply only to its own
    workspace; unscoped memory needs a path. Results include clear and possible
    matches. With named_file, named_file_match selects clear or possible.

    Replies: items carry id, memory_revision for edits, content, recorded_at
    and time_basis. Passages name source_path and section_path; owned memories
    name created_by, imports source_provider. Retired items show state:retired,
    retired_at and replaced_by. correction shows recorded decisions separately
    from the current replacement; support offers citation repair handles;
    annotations holds notes. inspect or full_text opens shortened text;
    oversized bodies show original_chars.
    File matches show named_file and named_file_match; use the memory's context
    to judge possible matches. names_as_of is the oldest finished scan used;
    a notice counts unchecked memories, whose missing matches remain unknown.

    A `cursor` means more may remain, even after a short or empty page.
    No cursor ends the scan; its notices name what it could not read, and
    nothing outside the selection was searched. Request totals before a long
    listing. Refusals name invalid arguments/filters/sections to fix.
    ambiguous_name needs a longer path or one workspace. names_unavailable needs
    a finished background scan, usually a few minutes after startup. Restart
    without a stale or mismatched cursor. Unavailable data is disclosed; an empty
    page with notices is not proof of absence.
    """
    from daecore.memory.filtering import FilterError, compile_filters
    from daecore.server.reads.browse import browse_projection, browse_request
    from daecore.server.reads.exact import read_exact_page
    from daecore.server.reads.pagination import PageError
    from daecore.server.reply_contracts import IncludeError, validate_include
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
        store, searcher = _lanes(compiled, links=compiled.links is not None, support=True)
        page = read_exact_page(
            request, searcher=searcher, memory_database=store.database if store else None,
            selection=selection, policy_snapshot=policy_snapshot, cursor=cursor,
            count_totals='totals' in sections, calendar=calendar,
        )
    except (PageError, FilterError, NameFileError) as exc:
        return failed(exc.code, str(exc))
    except ReadBudgetExceeded:
        return failed('read_incomplete', 'the read deadline was reached before a page could start; retry')
    except (SchemaMismatchError, EmbedderMismatchError):
        raise  # An unusable index refuses every tool with the same index-fault answer.
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        if not read_posture.active():
            logger.exception('browse metadata read failed')
        return failed('metadata_unavailable', 'metadata could not be read; run daecore doctor')
    view = reply_view(workspaces, selection.workspace_ids, include=sections)
    packet = fitted_browse_packet(lambda count: browse_projection(page.prefix(count), calendar=calendar),
                                  len(page.matches), duration_ms=(time.perf_counter() - started) * 1000, view=view)
    return PendingToolResult(packet, audit={'records_read': packet['count']}, view=view)


@mcp_tool_guard('fetch_stats', breach_check=True)
@read_budget()
def fetch_stats(
    filters: Annotated[Filters | None, Field(description=(
        "The closed filter object `browse` takes; as there, `state` defaults to `current`, so retired "
        'revisions count only under `retired` or `all`.'
    ))] = None,
    workspaces: Workspaces = 'current',
    cursor: Annotated[str | None, Field(description='Continue the previous group page with every other argument unchanged.')] = None,
    group_by: Annotated[list[GroupDimension] | None, Field(description=(
        'At most two of id_prefix, creator_client, creator_model, contributor_client, contributor_model, '
        'contributor_action, source_provider, lifecycle, '
        'tier, origin_workspace, named_file. File buckets separate clear and possible memory matches. '
        'Contributor dimensions keep same-event or same-note correlation and can '
        'overlap, so their buckets need not sum to the total. Unknown attribution is an explicit null bucket; '
        'a value a record kind cannot carry is `inapplicable`.'
    ))] = None,
    include: Annotated[list[StatsSection] | None, Field(description=(
        'Optional distinct names: attribution (known, unknown and inapplicable creator coverage; a generic '
        'host-agent fallback is unknown unless a retained event names the client); citations (owned '
        'bodies of the population with at least one citation); links (body citations '
        'by indexed status, including pending and probable moves, and written links in owned bodies, active '
        'notes and selected source files by what they resolve to for this reader); snapshot (the memory and '
        'index revisions read). Each report\'s `population` field is its denominator; `more` names omitted reports. '
        'Duplicates are invalid_request.'
    ))] = None,
    ctx: Context | None = None,
) -> StatsPacket:
    """Count matching memory and document passages exactly, optionally grouped
    by up to two dimensions. Use for how many, who recorded it, or how records
    split; use browse with the same filters to list them. For relevant answers
    use recall instead.

    Arguments: filters defaults to none and takes the same closed keys as
    browse. state defaults to current; retired revisions require retired or
    all. workspaces defaults to current, or use all/enabled workspace names
    for document and named-file evidence; memory comes from every workspace.
    group_by defaults to none and accepts up to two distinct dimensions:
    id_prefix, creator_client, creator_model, contributor_client,
    contributor_model, contributor_action, source_provider, lifecycle, tier,
    origin_workspace, named_file. include defaults to none; choose attribution,
    citations, links or snapshot. cursor continues a group page with every
    other argument unchanged; omit it to start.

    Filters include id_prefix (mem_, imp_, corp_), created_by and contributed_by
    (client/model, null for unknown; contributions also take action and from/to
    dates), source_provider, origin_workspace, lifecycle (active/dormant),
    tier (short/long), contains, match, recorded_from/to, links, named_file and
    named_file_match. contains matches body words case/accent/punctuation
    insensitively; identifiers containing _, ., / or - match only whole.
    match is all (default), any or phrase. Date bounds are inclusive local days
    by memory save time, imported text's write time or document date; undated
    passages fall outside. links selects memory by kind, direction, outgoing
    citation status or absence. named_file is a path or filename; with it,
    named_file_match selects clear or possible matches.

    Reading the reply: totals counts records by id prefix. Each group bucket
    counts records once; overlapping dimensions may sum above the total.
    Contributor dimensions refer to the same event or note. Unknown attribution
    is null; inapplicable means the record kind cannot carry that fact. Model
    names ignore case/separators; the most frequent spelling is shown.
    Named-file buckets count memory only and separate clear from possible
    matches. Use a bucket's path with named_file_match in browse to list either
    set. A possible match needs investigation, not a guessed destination.
    Files with no matching memory form no bucket. names_as_of gives the oldest
    finished scan used; a notice counts unchecked memories rather than calling
    their names absent.

    Reports state their population. attribution separates known, unknown and
    inapplicable creators; a generic host-agent fallback is unknown without an
    explicit retained author. citations counts the selected owned bodies with a
    citation. links counts citation conditions and written references, including
    outside references; pending means no cached judgment yet. snapshot names
    the memory/index revisions read. more names available optional reports.

    Counts are exact for the reported population and snapshot. complete:false
    means the aggregate could not finish and returns no partial total. A large
    report may be omitted with a notice. Group pages hold at most 100 buckets,
    largest first, and a cursor reaches every remaining bucket. A change between
    pages makes that cursor stale. No cursor means the group listing is complete.

    Refusals name invalid arguments, filters or groups to fix. ambiguous_name
    needs a longer file path or one workspace; names_unavailable needs a finished
    background scan. Restart stale/mismatched cursors without the cursor.
    Changing data retries within the original deadline; if snapshot_changed or
    retrieval_changed remains, retry. Other notices state unavailable evidence.
    """
    from daecore.memory.filtering import FilterError, compile_filters
    from daecore.server.reads.exact import compile_group_by
    from daecore.server.reads.exact import fetch_stats as _fetch_stats
    from daecore.server.reads.pagination import PageError
    from daecore.server.reply_contracts import IncludeError, validate_include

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
        store, searcher = _lanes(compiled, links=compiled.links is not None or 'links' in sections,
                                 names=compiled.named_file is not None or 'named_file' in dimensions)
        result = _fetch_stats(
            compiled, searcher=searcher, memory_database=store.database if store else None,
            selection=selection, policy_snapshot=policy_snapshot, group_by=dimensions, include=sections,
            cursor=cursor,
        )
    except (PageError, FilterError, NameFileError) as exc:
        return failed(exc.code, str(exc))
    except ReadBudgetExceeded:
        return failed('read_incomplete', 'the read deadline was reached before counting could start; retry')
    except (SchemaMismatchError, EmbedderMismatchError):
        raise  # An unusable index refuses every tool with the same index-fault answer.
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        if not read_posture.active():
            logger.exception('fetch_stats metadata read failed')
        return failed('metadata_unavailable', 'metadata could not be read; run daecore doctor')
    view = reply_view(workspaces, selection.workspace_ids, include=sections)
    return PendingToolResult(stats_packet(result, duration_ms=(time.perf_counter() - started) * 1000, view=view),
                             audit={'records_read': int((result.get('totals') or {}).get('records', 0))}, view=view)


__all__ = ['browse', 'fetch_stats']
