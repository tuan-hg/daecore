"""MCP tools for exact search, metadata browsing and statistics.

``browse`` and ``fetch_stats`` take one ``query`` each, read by one request
compiler, and share the exact-search engine's confirmed population
(``daecore.server.reads.exact``). Nothing is ranked: no relevance search, no
return credit, no automatic context.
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
from daecore.server.tools._arguments import BrowseQuery, ReadWorkspaces, StatsQuery
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

_RETRYABLE_CODES = frozenset({'retrieval_changed', 'cursor_stale', 'links_unavailable', 'file_checks_unavailable', 'read_incomplete'})
logger = logging.getLogger(__name__)


def _read_context(workspaces, ctx):
    """Resolve the request's workspace selection and the policy snapshot it binds to."""
    import dataclasses

    from daecore.memory.consent import consent_state
    from daecore.server.reads.pagination import PageError
    from daecore.server.refusals import InvalidField
    from daecore.server.scoping import WorkspaceRegistryUnavailable, require_registry

    cwd = extract_request_cwd(ctx)
    try:
        selection = resolve_workspace_selection(workspaces, cwd=cwd)
    except WorkspaceRegistryUnavailable as exc:
        raise PageError(exc.code, str(exc)) from exc
    except InvalidField as exc:
        raise PageError(exc.code, str(exc), field=exc.field) from exc

    def read_registry():
        try:
            return require_registry()
        except WorkspaceRegistryUnavailable as exc:
            raise PageError(exc.code, str(exc)) from exc

    def policy_snapshot():
        registry = read_registry()
        if resolve_workspace_selection(workspaces, cwd=cwd) != selection:
            raise PageError('cursor_stale', 'workspace access changed; restart without a cursor')
        return {'registry': dataclasses.asdict(registry), 'consent': consent_state()}

    def resolve_workspace(name: str) -> str:
        from daecore.memory.filter_request import resolve_origin_workspace
        from daecore.memory.filter_sql import retained_origin_exists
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

        registry = read_registry()
        try:
            workspace_id, _label = resolve_origin_workspace(registry, name, retained_origin=retained_origin)
        except PageError:
            raise
        except WorkspaceSuffixCollision as exc:
            raise PageError(WorkspaceRegistryUnavailable.code,
                            'the workspace registry is damaged; run `daecore doctor`') from exc
        except AmbiguousWorkspaceError as exc:
            names = ', '.join(sorted(display_label(entry, registry) for entry in exc.matches))
            raise PageError('invalid_filter', f'origin_workspace names more than one workspace: {names}') from exc
        except ValueError as exc:
            names = named_workspaces(tuple(sorted(display_label(entry, registry) for entry in registry.workspaces)))
            raise PageError('invalid_filter',
                            f'origin_workspace names no workspace; registered workspaces: {names}') from exc
        return workspace_id

    return selection, policy_snapshot, resolve_workspace


def _lanes(filters, *, linked: bool, reported: bool = False, support: bool = False, names: bool = False):
    """Open only the authorities needed by the requested population.

    ``linked`` says link conditions or splits read each record's links, and
    ``reported`` that the links report counts them; citation statuses and
    written links live in the index whatever lanes the population reads.
    Passage labels live in the canonical store, so a staged classifier needs
    it for passages too.
    """
    from daecore.classifier.labels import current_contract
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable

    store = None
    # Links of whole documents include the citations memory makes of them.
    if filters.wants_memory or linked:
        store = get_context().memory_store(prepare=False)
    elif current_contract() is not None:
        try:
            store = get_context().memory_store(prepare=False)
        except Exception:  # noqa: BLE001 -- passages still read; their labels report unavailable
            store = None
    if not filters.wants_sources and not (linked or reported) and not ((support or names) and filters.wants_memory):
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
    query: Annotated[BrowseQuery | None, Field(description=(
        'What to list: conditions that must all hold, the order and what to show beside each item.'
    ))] = None,
    workspaces: ReadWorkspaces = 'current',
    cursor: Annotated[str | None, Field(description=(
        "The previous page's `cursor`, with the same `where`, `order` and workspaces; `include` may change. "
        'Omit to start.'
    ))] = None,
    ctx: Context | None = None,
) -> BrowsePacket:
    """List saved memory and document passages that exactly match a query, 20
    per page in date order; no relevance ranking. Use when the answer is the
    records themselves: every record holding given words, what a host
    recorded, which memories have a broken citation. Use fetch_stats when the
    answer is a number or a split, recall for the best few answers, and
    inspect for one item in full.

    query holds from, where, order and include; the schema names every key
    and value. Without a query it lists current memory and the selected
    workspaces' passages, newest first. workspaces selects whose documents
    and named files count; memory comes from every workspace. Broaden it
    only for a reason in the task; an empty result alone is not one.

    What the schema cannot say:
    - Every key in where must hold; a kind of record that cannot carry a
      key is left out.
    - A whole document (doc_) is read only when id_prefix names it; contains
      then searches its whole text.
    - state is current unless given. lifecycle and tier belong to current
      owned memory; dormant means outside the working set, not wrong or
      erased. inapplicable selects the records such a field cannot describe.
    - contains matches words in a record's own text, ignoring case, accents
      and punctuation; a word with _ . / or - matches only as that whole
      identifier. match is all unless given.
    - created_by is who recorded an owned memory; source_provider is the
      tool an import came from. A client matches its stored name or that
      name's first word, or with exact true that name alone; null matches
      unknown attribution. The parts of contributed_by all match one retained
      event, or for annotated one current note.
    - recorded_from and recorded_to are inclusive local days, YYYY-MM-DD:
      memory save time, imported text's write time or document date. dated
      false selects undated passages and documents.
    - size is a record's own text in characters; lineage_members counts the
      memories sharing its correction history.
    - links is a list of conditions, each met on its own by memory or a
      whole document: links of a kind (any unless given) and direction
      (both unless given), held target or not; an outside reference only
      when resolution names it. status, resolution, target and target_in (a
      doc_ id) describe links the record writes. items bounds the distinct
      held items linked, occurrences the links; absent true means none.
    - from links lists one row per link, under every selected record it
      joins: from, to, direction, owner, status or resolution, and the text
      written.
    - named_file is a path or filename in the selected workspaces; a bare
      name in a memory applies only to its own workspace and is never a
      clear match. source_path is a file's exact path; format and heading
      (an exact title) hold for whole documents only.
    - order is by recorded_at, undated passages last either way; or by a
      number, largest first unless desc is false, among the kinds of record
      that carry it. Each item then shows that number.
    - include: record_facts adds citation count, lifecycle and tier;
      link_counts, each condition's items and occurrences; full_text gives
      whole bodies and fewer items per page; totals sizes the listing
      exactly before paging it, or says why it cannot.

    Reading the reply: items carry id, memory_revision, a preview, and
    recorded_at with its time_basis. A retired item shows state retired,
    retired_at and replaced_by. inspect or full_text opens shortened text.
    A cursor means more may remain, even after a short or empty page. No
    cursor ends the listing; its notices name what it could not read, and
    nothing outside the selection was searched.

    Refusals name the key, value or rule to fix. Restart a stale or mismatched
    cursor without it.
    """
    from daecore.memory.filtering import FilterError
    from daecore.server.reads.browse import browse_projection, links_projection
    from daecore.server.reads.exact import compile_request, read_exact_page
    from daecore.server.reads.pagination import PageError
    from daecore.time_utils import calendar as process_calendar

    started = time.perf_counter()
    # One calendar resolves this request's dates and shows its times.
    calendar = process_calendar()

    def failed(code: str, message: str, field: str | None = None):
        return PendingToolResult(browse_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                              code=code, error=message, retryable=code in _RETRYABLE_CODES,
                                              field=field))

    try:
        selection, policy_snapshot, resolve_workspace = _read_context(workspaces, ctx)
        request = compile_request('browse', query, resolve_workspace=resolve_workspace, calendar=calendar)
        store, searcher = _lanes(request.where, linked=request.where.links is not None, support=True)
        page = read_exact_page(
            request, searcher=searcher, memory_database=store.database if store else None,
            selection=selection, policy_snapshot=policy_snapshot, cursor=cursor,
        )
    except (PageError, FilterError, NameFileError) as exc:
        return failed(exc.code, str(exc), getattr(exc, 'field', None))
    except ReadBudgetExceeded:
        return failed('read_incomplete', 'the read deadline was reached before a page could start; retry')
    except (SchemaMismatchError, EmbedderMismatchError):
        raise  # An unusable index refuses every tool with the same index-fault answer.
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        if not read_posture.active():
            logger.exception('browse metadata read failed')
        return failed('metadata_unavailable', 'metadata could not be read; run daecore doctor')
    view = reply_view(workspaces, selection.workspace_ids, include=request.include)
    if request.of_links:
        packet = fitted_browse_packet(lambda count: links_projection(page.prefix(count)), len(page.links),
                                      duration_ms=(time.perf_counter() - started) * 1000, view=view)
    else:
        packet = fitted_browse_packet(lambda count: browse_projection(page.prefix(count), calendar=calendar),
                                      len(page.matches), duration_ms=(time.perf_counter() - started) * 1000, view=view)
    return PendingToolResult(packet, audit={'records_read': packet['count']}, view=view)


def _rows_read(totals: dict) -> int:
    """The rows a count read: its records, or with from links its links."""
    return int(totals.get('records', totals.get('links', 0)))


@mcp_tool_guard('fetch_stats', breach_check=True)
@read_budget()
def fetch_stats(
    query: Annotated[StatsQuery | None, Field(description=(
        'What to count: conditions that must all hold, up to two groupings, a measure and reports.'
    ))] = None,
    workspaces: ReadWorkspaces = 'current',
    cursor: Annotated[str | None, Field(description=(
        "The previous group page's `cursor`, with the same query and workspaces. Omit to start."
    ))] = None,
    ctx: Context | None = None,
) -> StatsPacket:
    """Count saved memory and document passages exactly, optionally grouped by
    up to two dimensions; it returns numbers, never the records. Use when the
    answer is a number or a split: how many match, how they divide by author,
    kind, state, workspace or link. Use browse with the same where to list
    what a count counted, and recall for relevant answers.

    query holds from, where, group, measure and reports; the schema names
    every key and its allowed values. where means what it means in browse:
    state is current unless given, so retired memory counts only under
    retired or all. Without a query it counts current memory and the selected
    workspaces' passages; whole documents (doc_) count only when id_prefix
    names them. workspaces selects whose documents and named files
    count; memory comes from every workspace. Broaden it only for a reason in
    the task; an empty result alone is not one.

    What the schema cannot say:
    - A record counts once per bucket. Buckets of named_file,
      origin_workspace, recorded_within, contributor and link dimensions
      overlap, so they may sum above the total.
    - week, month and year split by local date, a week named by its Monday;
      undated records form a null bucket.
    - size and lineage_members split into the buckets their where keys take,
      so a bucket lists by its own name.
    - Two link dimensions read one link; paired, link_items counts held
      items within the other's value. status, resolution and target read
      links a record writes, the others both directions.
    - from links counts each link once in every bucket of its own and its
      record's values.
    - measure gives the sum, average, least or greatest of one number over
      the kinds that carry it, overall and per bucket, largest value first.
    - Contributor dimensions refer to one retained event or note. named_file
      buckets count memory only, rank by clear matches and keep possible ones
      apart. document splits passages by their file, format whole documents.
    - Unknown attribution is a null bucket, and inapplicable means that kind
      of record cannot carry the fact. Model names ignore case and
      separators; the most frequent spelling is shown.
    - To list a bucket, call browse with the same where plus the bucket's
      value: a creator or contributor bucket goes in created_by or
      contributed_by with exact true, a named_file bucket in named_file with its
      named_file_match, a document bucket in source_path, a date bucket in
      recorded_from and recorded_to (the null one is dated false). A link
      bucket is one links condition of its values, none being absent true; a
      link_items 0 beside another value adds occurrences min 1. lifecycle, tier
      and retired_how take inapplicable as a value; any other inapplicable
      bucket is the kinds that cannot carry the fact, listed by id_prefix.
    - reports: links counts citations by status and written links by
      resolution; citations, the owned memories citing at least one source;
      attribution, known, unknown and inapplicable creators;
      snapshot, the revisions read. Each report states its population.

    Reading the reply: totals counts records by kind. Group pages hold at
    most 100 buckets, largest first, and a cursor reaches the rest. complete
    false means the count could not finish, and no partial total is given. A
    notice names a report left out.

    Refusals name the key, value or rule to fix. Restart a stale or mismatched
    cursor without it. If retrieval_changed remains after the built-in retry,
    retry.
    """
    from daecore.memory.filtering import FilterError
    from daecore.server.reads.exact import compile_request
    from daecore.server.reads.exact import fetch_stats as _fetch_stats
    from daecore.server.reads.pagination import PageError
    from daecore.time_utils import calendar as process_calendar

    started = time.perf_counter()

    def failed(code: str, message: str, field: str | None = None):
        return PendingToolResult(stats_packet(None, duration_ms=(time.perf_counter() - started) * 1000,
                                             code=code, error=message, retryable=code in _RETRYABLE_CODES,
                                             field=field))

    try:
        selection, policy_snapshot, resolve_workspace = _read_context(workspaces, ctx)
        request = compile_request('fetch_stats', query, resolve_workspace=resolve_workspace,
                                  calendar=process_calendar())
        selected = request.where
        store, searcher = _lanes(selected, linked=selected.links is not None or request.link_split is not None,
                                 reported='links' in request.reports,
                                 names=selected.named_file is not None or 'named_file' in request.group)
        result = _fetch_stats(
            request, searcher=searcher, memory_database=store.database if store else None,
            selection=selection, policy_snapshot=policy_snapshot, cursor=cursor,
        )
    except (PageError, FilterError, NameFileError) as exc:
        return failed(exc.code, str(exc), getattr(exc, 'field', None))
    except ReadBudgetExceeded:
        return failed('read_incomplete', 'the read deadline was reached before counting could start; retry')
    except (SchemaMismatchError, EmbedderMismatchError):
        raise  # An unusable index refuses every tool with the same index-fault answer.
    except Exception:  # noqa: BLE001 - preserve the public refusal and the local diagnosis
        if not read_posture.active():
            logger.exception('fetch_stats metadata read failed')
        return failed('metadata_unavailable', 'metadata could not be read; run daecore doctor')
    view = reply_view(workspaces, selection.workspace_ids, include=request.reports)
    return PendingToolResult(stats_packet(result, duration_ms=(time.perf_counter() - started) * 1000, view=view),
                             audit={'records_read': _rows_read(result.get('totals') or {})}, view=view)


__all__ = ['browse', 'fetch_stats']
