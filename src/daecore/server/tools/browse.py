"""MCP tools for exact search, metadata browsing and statistics.

``browse`` and ``fetch_stats`` take one ``query`` each, read by one request
compiler, and share the exact-search engine's confirmed population
(``daecore.server.reads.exact``). Nothing is ranked: no relevance search, no
recall return, no automatic context.
"""
from __future__ import annotations

import logging
import time
from functools import partial
from inspect import cleandoc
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


def _describe_returns(tool):
    """Both exact reads publish the same definitions and limits."""
    tool.__doc__ = cleandoc(tool.__doc__).replace('{recall_returns}', _RECALL_RETURNS)
    return tool


_RECALL_RETURNS = """Recall returns: completed replies that ranked a saved memory 1–20, once per reply and memory id, so a
correction's new wording starts at zero. Cursor pages, other reads and replies to writes never count; before this
version recall recorded only replies it marked confident.
- `returned_by_recall`: a return within these local days, optionally to one exact `client` (null: unknown).
- `last_returned_by_recall`: the local days of the latest return.
- `times_returned_by_recall`: replies; a maximum of 0 means never returned by recall.
- `distinct_returns`: confident results of confident replies at ranks 1–10, current wording, 24 hours apart."""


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
        if registry != initial:
            raise PageError('cursor_stale', 'project registrations changed; restart without a cursor')
        return {'registry': dataclasses.asdict(registry), 'consent': consent_state(),
                'project_registry': registry}

    from daecore.workspace.project_links import ProjectView

    initial = read_registry()
    names = ProjectView(initial).labels
    return selection, policy_snapshot, names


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
    if filters.wants_memory or linked or filters.origin_workspace is not None:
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
@_describe_returns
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
    """List exact matches. Use `fetch_stats` to count, `recall` for relevance and `inspect` for one item in full.

    Default: current memory and selected passages, newest first. Memory is global; `workspaces` scopes documents and
    named files. Broaden it only for a reason in the task; an empty result alone is not one.

    {recall_returns}

    What the schema cannot say:
    - Records that cannot carry a `where` key are left out.
    - Name `doc_` in `id_prefix` for whole documents, including whole-text search.
    - `state` is `current` unless given. `inapplicable` selects records a field cannot describe.
    - `contains` matches words in a record's own text or one note
      (`matched_note`), ignoring case, accents and punctuation; a word with
      `_`, `.`, `/` or `-` matches only as that whole identifier. `match` is
      `all` unless given.
    - `created_by` is who recorded an owned memory; `source_provider` is an
      import's tool. A `client` matches its stored name or that name's first
      word, or with `exact` true that name alone; null matches unknown
      attribution. The parts of `contributed_by` all match one retained
      event, or for `annotated` one current note.
    - Day bounds are inclusive local days, YYYY-MM-DD. Recorded dates use save, import write or document time.
      `dated` false selects undated sources.
    - `size` counts own-text characters; `lineage_members` counts memories sharing a correction history.
    - Each `links` condition matches independently. Defaults: any kind, both directions, held or missing targets.
      Outside references need `resolution`. `status`, `resolution`, `target` and `target_in` (a `doc_` ID)
      describe outgoing links. `items` counts distinct held items, `occurrences` counts links, `absent` means none.
    - `from` `links` lists one row per link under each selected record it
      joins: its ends, direction, owner, status or resolution, and text.
    - `named_file` is a path or filename in the selected workspaces; a bare
      name in a memory applies only to its own workspace and is never a
      `clear` match. `source_path` is a file's exact path; `format` and
      `heading` (an exact title) hold for whole documents only.
    - Order by recorded time (undated last), `last_returned_by_recall_first` (missing times last), or `by` a number
      (largest first unless `desc` is false), among records carrying it.
    - `include`: `record_facts` adds citation count and recall return facts;
      `link_counts`, each condition's `items` and `occurrences`;
      `full_text`, whole bodies and fewer items per page; `totals` sizes the
      listing exactly, or says why it cannot; past about 60, narrow by date
      or workspace.

    Rows carry `id`, `recorded_at`, `time_basis` and a preview; memories `memory_revision` and recall's
    `support`, retired ones their retirement and successor.
    With `full_text`, bodies replace previews; inspect a `shortened` one whole.
    A cursor means more may remain, even after
    a short or empty page. No cursor ends the listing; its notices name what
    it could not read, and nothing outside the selection was searched.

    Refusals: fix what `invalid_request` or `invalid_filter` names. Restart
    without the cursor after `cursor_stale` or `invalid_cursor`; retry one
    marked `retryable`.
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
        selection, policy_snapshot, names = _read_context(workspaces, ctx)
        request = compile_request('browse', query, calendar=calendar)
        store, searcher = _lanes(request.where, linked=request.where.links is not None, support=True)
        page = read_exact_page(
            request, searcher=searcher, memory_database=store.database if store else None,
            selection=selection, policy_snapshot=policy_snapshot, cursor=cursor, on_projects=names.update,
        )
        view = reply_view(workspaces, selection.workspace_ids, names=names, include=request.include,
                          checkout_name=selection.checkout_name)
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
@_describe_returns
def fetch_stats(
    query: Annotated[StatsQuery | None, Field(description=(
        'What to count.'
    ))] = None,
    workspaces: ReadWorkspaces = 'current',
    cursor: Annotated[str | None, Field(description=(
        "Same query and workspaces."
    ))] = None,
    ctx: Context | None = None,
) -> StatsPacket:
    """Count exact matches, optionally grouped by up to two dimensions; it returns numbers, never the records. Use
    `recall` for relevant answers.

    `where` means what it means in `browse`: `state` is `current` unless
    given, so retired memory counts only under `retired` or `all`. Without a
    query it counts current memory and the selected workspaces' passages;
    whole documents (`doc_`) count only when `id_prefix` names them. Memory
    is global; `workspaces` scopes documents and named files. Broaden it
    only for a reason in the task; an empty result alone is not one.

    {recall_returns}

    To list what a count counted, call `browse` with the same
    `from`, `where` and `workspaces`, adding a bucket's values; a bucket of a
    field `where` already sets must meet both. Where copying would list other
    records and `browse` can express the bucket, the reply's `next` gives its
    query and how to write the others.

    What the schema cannot say:
    - A record counts once per bucket. Buckets of `recall_returns_to_client`, `named_file`,
      `origin_workspace`, `recorded_within`, contributor and link dimensions
      overlap, so they may sum above the total.
    - Recall returns group as 0, 1, 2-4, 5-9, 10+.
    - `last_returned_by_recall_month`, `week`, `month` and `year` split by local date, a week named by its
      Monday; undated records form a null bucket.
    - Two link dimensions read one link; paired, `link_items` counts held
      items within the other's value. `link_status`, `link_resolution` and
      `link_target` read links a record writes, the others both directions.
    - With `from` `links`, a link counts once in every bucket of its own and
      its record's values, under each selected record it joins, so one link
      can count at both ends.
    - `measure` aggregates its number over the kinds that carry it, overall
      and per bucket, largest value first.
    - Contributor dimensions refer to one retained event or note.
      `named_file` buckets count memory only, rank by `clear` matches and
      keep `possible` ones apart. `document` splits passages by their file,
      `format` whole documents.
    - Unknown attribution is a null bucket, and `inapplicable` means that
      kind of record cannot carry the fact. Model names ignore case and
      separators; the most frequent spelling is shown.
    - `reports`: `links` counts citations by status and written links by
      resolution; `citations`, the owned memories citing at least one
      source; `attribution`, known, unknown and inapplicable creators;
      `snapshot`, the revisions read. Each report states its population.

    Reading the reply: `totals` counts records by kind, or with `from`
    `links` link occurrences. Group pages hold at most 100 buckets, largest
    first (without a `measure`, `named_file` puts most `clear` matches
    first), and a `cursor` reaches the rest. `complete` false means the count
    could not finish, and no partial total is given. A notice names a report
    left out.

    Refusals: fix what `invalid_request`, `invalid_filter` or
    `invalid_group` names. Restart without the cursor after `cursor_stale`
    or `invalid_cursor`; retry one marked `retryable`.
    """
    from daecore.memory.filtering import FilterError
    from daecore.server.reads.bucket_listing import count_next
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
        selection, policy_snapshot, names = _read_context(workspaces, ctx)
        request = compile_request('fetch_stats', query,
                                  calendar=process_calendar())
        selected = request.where
        store, searcher = _lanes(selected, linked=selected.links is not None or request.link_split is not None,
                                 reported='links' in request.reports,
                                 names=selected.reads_names or 'named_file' in request.group)
        result = _fetch_stats(
            request, searcher=searcher, memory_database=store.database if store else None,
            selection=selection, policy_snapshot=policy_snapshot, cursor=cursor, on_projects=names.update,
        )
        view = reply_view(workspaces, selection.workspace_ids, names=names, include=request.reports,
                          checkout_name=selection.checkout_name)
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
    return PendingToolResult(stats_packet(result, duration_ms=(time.perf_counter() - started) * 1000, view=view,
                                          listing=partial(count_next, query, workspaces)),
                             audit={'records_read': _rows_read(result.get('totals') or {})}, view=view)


__all__ = ['browse', 'fetch_stats']
