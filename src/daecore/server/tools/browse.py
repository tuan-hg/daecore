"""MCP tools for exact metadata browsing and statistics.

``browse`` and ``fetch_stats`` share one filter compiler and one eligible
population owner (``daecore.server.search.browse``). They read compact
metadata only: no relevance search, no return credit, no automatic context.
"""
from __future__ import annotations

import logging
import time

from mcp.server.mcpserver import Context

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

_RETRYABLE_CODES = frozenset({'retrieval_busy', 'snapshot_changed', 'cursor_stale', 'links_unavailable'})
logger = logging.getLogger(__name__)


def _read_context(workspaces, ctx):
    """Resolve the request's workspace selection and the policy snapshot it binds to."""
    import dataclasses

    from daecore.memory.native_import import consent_state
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
    from daecore.storage import EmbedderMismatchError, SchemaMismatchError
    from daecore.storage.encrypted import DB_ERRORS, EncryptedDbUnavailable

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
    filters: dict | None = None,
    workspaces: str | list[str] = 'current',
    order: str = 'recorded_desc',
    cursor: str | None = None,
    ctx: Context | None = None,
) -> BrowsePacket:
    """List exact matching records by recorded time, without relevance.

    Use when the question is "what is there" rather than "what is relevant":
    which memories a client or model wrote, what was recorded in a period,
    which imported memories came from one provider, or every current
    decision. The default population is every current eligible record; the
    page holds at most 20 compact items with bounded excerpts, and `cursor`
    continues the same population. Use `inspect` for one record's detail.

    Args:
        filters: optional closed object; missing fields are unrestricted.
            `id_prefix` (nonempty subset of `mem_`, `imp_`, `corp_`),
            `state` (`current`, `retired`, `all`), `created_by` and
            `contributed_by` (objects with `client` and/or `model`; a null
            value matches unknown attribution; `contributed_by` also takes
            `action` from created, reaffirmed, reinforced, annotated,
            superseded, reverted, cited, plus `from`/`to` dates, and every
            field must match one and the same retained event),
            `source_provider`, `recorded_from`/`recorded_to` (dates: for
            memory the day Daecore recorded it, for a source passage the
            document's own date, which is the useful answer to what a
            period held; a passage without a date sorts last),
            `facet` (one of trap, decision, constraint, mechanism,
            procedure, observation) with `strict` (default true: the facet
            is decided by the current classifier's contract thresholds
            over each record's stored posteriors, the high-precision cut,
            so only memory that classifier scored can match; false: the
            stored labels, the recall-leaning cut every record carries),
            `scored` (true: only memory and passages the classifier this
            installation currently runs has scored, the records the
            strict cut can label; false: everything else, whether an
            older or foreign classifier stamped them or none did, the
            `unscored` count `fetch_stats` reports; with a `facet`, false
            needs `strict: false`),
            `lifecycle` (`active` or `dormant`)
            and `tier` (`short` or `long`, the durability the memory has
            earned or been pinned to), both owned memory only,
            `origin_workspace` (a public workspace name: memory
            attribution, corpus membership),
            `contains` (up to 200 characters: memory whose text carries
            that exact sequence of words, in that order; case, accents and
            the punctuation between words are ignored, and source passages
            are not searched because their index keeps no word order),
            `links` (memory only: `type` cites, links_to, replaced_by or
            any, default any; `direction` out, in or both, default out;
            for the citations a memory makes, type cites and direction
            out, `status` current, modified, stale or unresolved as the
            index last judged it, or `moved: true` for a cited file that
            probably moved; `absent: true` lists memory with no such
            link).
            To discover which values a
            population holds, call `fetch_stats` with `group_by`.
        workspaces: `current`, `all`, or a nonempty list of exact public
            workspace names; selects corpus membership only, memory stays
            installation-global.
        order: `recorded_desc` (default) or `recorded_asc`; ties by id and
            missing recorded times last.
        cursor: the continuation an earlier page returned; a stale one asks
            for a fresh start rather than guessing.

    The population reports the lanes actually read: a filter only memory can
    carry leaves source passages out, whatever `id_prefix` asked for.

    Returns: exact items with their recorded time, state, type, facets,
    attribution, a bounded excerpt and, for owned memory, the lifecycle
    and tier at the time of the read. `recorded_at` is when memory was
    written down and a source passage's own document date, so the two
    lanes order together without either standing in for the other; the population read; and
    a cursor when more remain. A record that cannot be read is omitted with
    a notice but still holds its place, so a short or empty page can still
    carry a cursor; continue it rather than reading an empty page as the
    end. Nothing here is ranked or scored.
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
    filters: dict | None = None,
    workspaces: str | list[str] = 'current',
    group_by: list[str] | None = None,
    ctx: Context | None = None,
) -> StatsPacket:
    """Count the eligible population exactly, with attribution coverage.

    Use for questions such as how many memories exist, how many a model
    wrote, how many carry citations or a complete classification, or how the
    population splits by provider, facet, lifecycle, tier or workspace.
    Facets are always reported under both cuts: `facets.loose` counts the
    stored labels, `facets.strict` the current classifier's contract cut
    over the stored posteriors, with what it never scored as `unscored`
    (`browse` with `scored: false` lists them). Counts
    are exact for the named population and snapshot; an aggregate that
    cannot finish, or a requested lane that cannot be opened, is reported
    incomplete, never estimated.

    Args:
        filters: the same closed object `browse` accepts; `strict` there
            selects the population a `facet` filter names, the report
            covers both cuts regardless.
        workspaces: `current`, `all`, or exact public workspace names.
        group_by: at most two of record_type, creator_client, creator_model,
            contributor_client, contributor_model, contributor_action,
            source_provider, facet (stored labels), strict_facet (contract
            cut), lifecycle, tier, origin_workspace. Contributor dimensions
            keep same-event correlation and can overlap, so their bucket
            sums need not equal the total; missing attribution, or a strict
            facet of a record the current classifier never scored, is an
            explicit null bucket and a value a record kind cannot carry is
            `inapplicable`.

    Returns: totals by record type, creator attribution coverage,
    classification and citation coverage, each naming the population it
    counts over, because classification covers every owned revision the
    population holds while citations cover current bodies only; `links`:
    citations by status and written links by what they resolve to, both
    for this reader; both facet cuts, the
    snapshot the counts came from, and the requested buckets. An aggregate
    that could not finish carries only the population, the snapshot, and
    the reason it stopped.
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
