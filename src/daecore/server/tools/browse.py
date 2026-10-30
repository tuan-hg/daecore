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
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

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


def _lanes(filters, *, links: bool, support: bool = False):
    """Open only the authorities needed by the requested population, and the
    index when ``links`` are read: citation statuses and written links live
    there whatever lanes the population reads. Passage labels live in the
    canonical store, so a staged classifier needs it for passages too."""
    from daecore.inference.roles.classifier import current_contract
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable

    store = None
    if filters.wants_memory:
        store = get_context().memory_store(prepare=False)
    elif current_contract() is not None:
        try:
            store = get_context().memory_store(prepare=False)
        except Exception:  # noqa: BLE001 -- passages still read; their labels report unavailable
            store = None
    if not filters.wants_corpus and not links and not (support and filters.wants_memory):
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
def browse(
    filters: Annotated[Filters | None, Field(description=(
        'Omitted keys add no restriction. `id_prefix`: nonempty subset. `state`: default `current`. '
        '`created_by` and `contributed_by`: `client` and/or `model`, where null matches unknown attribution; '
        '`contributed_by` also takes `action` and `from` / `to` dates, all matching one retained event, or '
        'for `annotated` one current note by its last writer and write time. '
        '`source_provider`: exact imported memory provider, such as `codex`. `recorded_from` / '
        '`recorded_to`: inclusive YYYY-MM-DD local days; owned memory when saved, imports when their text was '
        "written, passages by document date (undated ones fall outside). `label`, with `strict` (default "
        "true: the current classifier's contract cut, which only records it scored can pass; false: the "
        'broader stored labels). `scored`: whether the current classifier scored the record; with a `label`, '
        'false needs `strict: false`. `lifecycle` (`dormant`: outside the active working set, not wrong or '
        'erased) and `tier`: owned memory only. `origin_workspace`: a workspace name, meaning memory '
        "attribution and corpus membership. `contains`: words a record's own text holds, up to 2,000 "
        'characters and 32 distinct words, ignoring case, accents and punctuation; a word with `_`, `.`, `/` '
        'or `-` matches only that whole identifier; blank adds no word filter. `match`, with '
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
    """List saved memory and document passages that exactly match words, author,
    date, origin, labels, lifecycle or links, 20 per page in date order, with ids,
    `memory_revision` tokens and, on request, exact totals. No relevance ranking.

    Use for questions about all, which, when, who or how something changed:
    every record naming an identifier, what a host or model recorded on a day,
    traps or constraints before risky work, a topic's history, or when
    `recall` misses exact terms or returns a full 20. Not for the best few answers (`recall`), counts alone (`fetch_stats`,
    same filters) or one record in full (`inspect`).

    Effective use: for every record holding given words or an identifier,
    filter with `contains`, request `totals` first, and follow `cursor` until
    none returns; past about 60, narrow by date, label or workspace first.
    That covers the words chosen, not every record on the topic: other
    wording needs another search. For how a decision changed, use order
    `oldest_first` with filters {"contains": "retry limit", "state": "all"};
    retired items show `current: false`, `retired_at` and `replaced_by`. For
    one author's work use `created_by`; for stale citations, `links`
    {"type": "cites", "status": "stale"}; for memory citing nothing, `links`
    {"type": "cites", "absent": true}. Read a `shortened` preview with
    `inspect` or `full_text`.

    Arguments: `filters` (default none): a closed object of the keys below.
    Without filters it lists current memory and the selected workspaces'
    passages, archived documents excluded.
    `workspaces` (default `current`): `current`, `all` or enabled workspace
    names, for documents; memory comes from every workspace. `order` (default
    `newest_first`, or `oldest_first`): by `recorded_at`, undated passages
    last. `include` (default none): `record_facts` (citation count, lifecycle,
    tier), `full_text` (whole bodies; fewer items per page) and `totals`.
    `cursor` (default none): the previous page's, with the same filters,
    workspaces and order; `include` may change.

    Filter keys, detailed in the argument: `contains`, the
    words a record's own text holds, with `match` `all` (default), `any` or
    `phrase`; `state` `current` (default), `retired` or `all`; `created_by` and
    `contributed_by` by `client` or `model`, where null matches unknown;
    `source_provider`; `recorded_from` and `recorded_to`, inclusive local days;
    `label` with `strict`, and `scored`;
    `lifecycle` (`active` or `dormant`) and `tier` (`short` or `long`);
    `origin_workspace`; `links` by `type`, `direction`, `status`, `moved` or
    `absent`; `archived`; `id_prefix`.

    Reading the reply: items carry a short `id`, `memory_revision` for edits,
    a content preview, labels, and `recorded_at` with its `time_basis`: memory
    save time, imported text's write time, document date, or first indexed,
    which sorts last and falls outside date filters. Passages name
    `source_path` and `section_path`; owned memory names `created_by`, imports
    their `source_provider`. Short bodies may arrive whole; `more` names
    `record_facts` and `full_text`; a full body too large for a page is
    `shortened` with `original_chars`. `correction` separates recorded
    decisions from the current replacement; `support` gives citation problems
    with repair handles. Workspaces name origins, not where items apply.
    Labels come from the classifier, strongest first: `observation` when none
    clears the cut, null when unscored.
    A `cursor` means more may remain, even after a short or empty page. No
    cursor ends the scan; its notices name what it could not read, and nothing
    outside the selection was searched.

    Refusals: an unknown filter key or value, order or section fails
    validation (`invalid_arguments`), naming the accepted values. A
    broken filter rule (`invalid_filter`) or a repeated section
    (`invalid_request`): fix what the message names. A changed selection's
    cursor (`invalid_cursor`, `cursor_stale`): start again without it. A busy
    read (`retrieval_busy`) is `retryable`: retry shortly. An empty listing's
    `next` suggests filter changes.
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
            request, searcher=searcher, memory_backend=store.backend if store else None,
            selection=selection, policy_snapshot=policy_snapshot, cursor=cursor,
            count_totals='totals' in sections, calendar=calendar,
        )
    except (PageError, FilterError) as exc:
        return failed(exc.code, str(exc))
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
def fetch_stats(
    filters: Annotated[Filters | None, Field(description=(
        "The closed filter object `browse` takes; as there, `state` defaults to `current`, so retired "
        'revisions count only under `retired` or `all`. Its `strict` decides which records a `label` filter '
        'selects; the report counts both cuts either way.'
    ))] = None,
    workspaces: Workspaces = 'current',
    group_by: Annotated[list[GroupDimension] | None, Field(description=(
        'At most two of id_prefix, creator_client, creator_model, contributor_client, contributor_model, '
        'contributor_action, source_provider, label (stored labels), strict_label (contract cut), lifecycle, '
        'tier, origin_workspace. Contributor dimensions keep same-event or same-note correlation and can '
        'overlap, so their buckets need not sum to the total. Unknown attribution, or the strict label of a '
        'record the current classifier never scored, is an explicit null bucket; a value a record kind cannot '
        'carry is `inapplicable`.'
    ))] = None,
    include: Annotated[list[StatsSection] | None, Field(description=(
        'Optional distinct names: attribution (known, unknown and inapplicable creator coverage; a generic '
        'host-agent fallback is unknown unless a retained event names the client); classification (current '
        'records labeled under the current classifier contract); citations (current '
        'owned bodies with at least one citation); labels (loose stored labels, strict current-classifier '
        'contract labels and unscored records; one record can carry several); links (body citations '
        'by indexed status, including pending and probable moves, and written links in owned bodies, active '
        'notes and selected source files by what they resolve to for this reader); snapshot (the memory and '
        'index revisions read). Each report\'s `population` field is its denominator; `more` names omitted reports. '
        'Duplicates are invalid_request.'
    ))] = None,
    ctx: Context | None = None,
) -> StatsPacket:
    """Count matching memory and document passages exactly, optionally grouped
    by up to two dimensions such as author, model, provider, label, lifecycle,
    tier or workspace: how many records hold given words, how many memories a
    model wrote, how records split.

    Use when a question needs exact numbers rather than the best matches, or
    to size a population before listing it. Not for relevance (`recall`) or
    the items themselves (`browse`, which takes the same filters); counts say
    nothing about one query's relevance.

    Effective use: count before an exhaustive browse to learn its size; group
    by creator_model or contributor_client to see who wrote what; request
    `links` to size citation upkeep; pass the same filters to `browse` to list
    the records behind a count.

    Arguments: `filters` (default none): the closed filter object `browse`
    takes, where `state` defaults to `current`, so retired revisions count
    only under `retired` or `all`. `workspaces` (default `current`): whose
    project documents count: `current`, `all` or a list of enabled workspace
    names; memory counts from every workspace. `group_by` (default none): at
    most two distinct dimensions from id_prefix, creator_client,
    creator_model, contributor_client, contributor_model, contributor_action,
    source_provider, label, strict_label, lifecycle, tier and
    origin_workspace. `include` (default none): extra reports, any of
    attribution, classification, citations, labels, links and snapshot.
    Filters mean what they mean in `browse`: `contains` matches words in a
    record's own text, ignoring case, accents and punctuation, and a word
    with `_`, `.`, `/` or `-` only as that whole identifier, with `match`
    `all`, `any` or `phrase`; `recorded_from` and `recorded_to` are
    inclusive local days by save time for memory, source write time for
    imports and document date for passages, undated passages outside.
    `label` with `strict` (default true) counts the classifier's contract cut.

    Reading the reply: `totals` by id prefix and any `groups`; `population`
    lanes appear only when filters leave out a requested lane. Counts are
    exact for the read snapshot: an aggregate that could not finish reports
    `complete: false` with its `reason`, never an estimate. Unknown counts and
    null buckets stay distinct from zero; `inapplicable` means that kind of
    record cannot carry the value. Overlapping labels or contributions need not
    sum to the totals. Passages of archived documents count only with
    `archived`; `health` counts them per workspace. `more` names the reports
    not requested.

    Refusals: an unknown dimension or report fails argument validation
    (`invalid_arguments`), which names the accepted values. A repeated
    dimension (`invalid_group`) or more than two (`group_cardinality`): fix
    `group_by`; more buckets than a reply holds
    (`group_cardinality`): narrow the filters; a repeated report
    (`invalid_request`) or a broken filter rule (`invalid_filter`): fix what
    the message names; `snapshot_changed` or a busy read: retry. Read-only: no
    lifecycle credit.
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
        store, searcher = _lanes(compiled, links=compiled.links is not None or 'links' in sections)
        result = _fetch_stats(
            compiled, searcher=searcher, memory_backend=store.backend if store else None,
            selection=selection, policy_snapshot=policy_snapshot, group_by=dimensions, include=sections,
        )
    except (PageError, FilterError) as exc:
        return failed(exc.code, str(exc))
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
