"""One daemon-owned execution boundary for relevance search and inspection."""
from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

from daecore import exception_text, read_posture
from daecore.evidence_identity import EvidenceKind, require_kind
from daecore.inference.sequence_budget import QueryWindowExceeded
from daecore.memory.records.origin_rights import recorded_time
from daecore.relay_support.diagnostics import stderr_note
from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse
from daecore.retrieval.prefix_selection import MAX_SELECTED
from daecore.retrieval.presentation import evidence_kind, evidence_reference
from daecore.retrieval.reranking import RERANK_TIME_LIMITED, rerank_requested
from daecore.server.lifecycle import ServingWarming, get_context
from daecore.server.reads.clamps import validate_query
from daecore.server.reads.degradation import (
    CORPUS_EMBEDDER_UNAVAILABLE,
    CORPUS_INDEX_UNAVAILABLE,
    MEMORY_EMBEDDER_UNAVAILABLE,
    MEMORY_INDEX_UNAVAILABLE,
    SearchFaults,
    embed_query_or_degrade,
)
from daecore.server.reads.recall import search_channels
from daecore.server.scoping import (
    WorkspaceRegistryUnavailable,
    load_registry_or_none,
    require_registry,
    resolve_workspace_selection,
)
from daecore.time_utils import (
    UTC_CALENDAR,
    Calendar,
    DateSelection,
    civil_date,
    sortable_time,
    utc_now,
)

CLI_RESULT_LIMIT = 10


class InspectionUnavailable(RuntimeError):
    """The requested inspection snapshot cannot currently be served."""


@dataclass(slots=True)
class RetrievalExecution:
    """Public response plus the exact internal material recall composes.

    The HTTP adapter publishes only :attr:`response`.  MCP recall consumes the
    retained bundle and channel evidence so it does not run a second retrieval
    or infer ranking state from rendered text.
    """

    request: RetrievalRequest
    response: RetrievalResponse
    query: str | None = None
    operation_now: object | None = None
    bundle: dict[str, Any] | None = None
    corpus_results: list[dict[str, Any]] | None = None
    memory_context: dict[str, Any] | None = None
    corpus_selection: object | None = None
    stages: dict[str, Any] | None = None
    # Candidates at or above the bar that the result limit left out; None when the limit did not bind.
    omitted_qualifying: int | None = None
    # MCP recall's hold on the ranked results past this reply: the cursor to show and the step that keeps it.
    page: Any = None
    # The request argument a refused search names; MCP recall shows it, the HTTP adapter does not.
    failure_field: str | None = None
    project_names: dict[str, str] | None = None


class _SearchEnded(Exception):
    """A search stopped early with this reply."""

    def __init__(self, execution: RetrievalExecution) -> None:
        super().__init__(execution.response.code)
        self.execution = execution


@dataclass(frozen=True, slots=True)
class _SearchRun:
    """One request's question, clock and reply shape, which each step reads."""

    request: RetrievalRequest
    query: str
    operation_now: object
    bounded: bool
    result_limit: int
    selection_calendar: Calendar
    display_calendar: Calendar
    # Where a reply's unshown qualifying results are kept for a cursor; None keeps none.
    continuations: Any = None

    def ended(self, *, code: str, error: str, retryable: bool = False, field: str | None = None) -> _SearchEnded:
        """The one way a search stops before it can reply with evidence."""
        return _SearchEnded(RetrievalExecution(
            request=self.request, query=self.query, operation_now=self.operation_now,
            response=RetrievalResponse.failure(self.request, mode='search', code=code, error=error,
                                               retryable=retryable),
            failure_field=field,
        ))

    def query_too_long(self, exc: QueryWindowExceeded) -> _SearchEnded:
        """Refuse a question a ranking model would read only in part, saying how far to shorten it."""
        query = self.query
        words = len(query.split())
        # Writing without spaces between words (Chinese, Japanese, Thai) is measured in characters.
        unit, size = ('words', words) if words > 1 and len(query) <= 20 * words else ('characters', len(query))
        readable = max(1, size * exc.limit // exc.tokens)
        return self.ended(code='query_too_long', error=(
            f'Recall reads about {readable} {unit} of one question; this one has about {size} '
            f'({exc.tokens} {exc.model} tokens, limit {exc.limit}). Ask one shorter question that keeps '
            'the names, dates and conditions that matter, or split it into separate recalls.'))


@dataclass(frozen=True, slots=True)
class _RankedChannels:
    """What the ranked channels returned, and which index failed them."""

    corpus: list[dict[str, Any]]
    memory_hits: Any
    memory_ranks: dict[str, dict[str, int]]
    corpus_index_fault: str | None = None
    memory_index_fault: str | None = None

    @property
    def rerank_served(self) -> bool:
        return (any(row.get('fused_rank') is not None for row in self.corpus)
                or any(rank.get('fused_rank') is not None for rank in self.memory_ranks.values()))

    @property
    def ranking_read(self) -> tuple[int, int] | None:
        """(scored, candidates) when a slow device reranked only part of the head."""
        return getattr(self.corpus, 'ranking_read', None)

    def rerank_fault(self):
        """A successful rerank is the strongest evidence about this request. A
        sticky breaker record from an earlier request must not overwrite it,
        and an explicit operator-off posture is not a model degradation."""
        if self.rerank_served or not rerank_requested():
            return None
        return getattr(self.corpus, 'rerank_degradation', None)


def execute_search(
    request: RetrievalRequest, *, bounded: bool = True,
    result_limit: int = MAX_SELECTED, selection_calendar: Calendar | None = None,
    display_calendar: Calendar | None = None, continuations=None,
) -> RetrievalExecution:
    """Run one current-state relevance request through the fused authority.

    ``selection_calendar`` resolves the request's dates and ``display_calendar``
    shows the reply's times; each is UTC unless the caller passes one. With
    ``continuations``, the qualifying results past the limit are held there
    for a cursor.
    """
    from daecore.inference.execution import inference_request

    # MCP and HTTP supply their execution deadlines. Direct internal callers
    # receive the availability allowance without a transport timeout policy.
    with inference_request(deadline=None):
        if request.mode != 'search':
            raise ValueError('execute_search requires search mode')
        run = _SearchRun(
            request=request, query=validate_query(request.query or ''),
            operation_now=read_posture.content_time(utc_now), bounded=bounded,
            result_limit=result_limit, selection_calendar=selection_calendar or UTC_CALENDAR,
            display_calendar=display_calendar or UTC_CALENDAR, continuations=continuations,
        )
        try:
            return _search(run)
        except _SearchEnded as ended:
            return ended.execution


def continue_search(request: RetrievalRequest, cursor: str, *, continuations,
                    display_calendar: Calendar | None = None) -> RetrievalExecution:
    """Read the next page of the results an earlier search ranked and held.

    No search runs and nothing is ranked again: each held result is checked
    as it stands now, and one that no longer holds is left out and counted.
    """
    from daecore.memory.canonical.errors import MemoryQueryChanged, MemoryStoreReadError
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.server.reads.continuations import CursorRestart
    from daecore.server.reads.recall_pages import next_page
    from daecore.storage.database import ReadPoolRetired

    if request.mode != 'search':
        raise ValueError('continue_search requires search mode')
    run = _SearchRun(
        request=request, query=validate_query(request.query or ''),
        operation_now=read_posture.content_time(utc_now), bounded=True, result_limit=MAX_SELECTED,
        selection_calendar=UTC_CALENDAR, display_calendar=display_calendar or UTC_CALENDAR,
    )
    try:
        selection = _corpus_selection(run)
        try:
            page = next_page(request, cursor, scope=selection, cache=continuations)
        except CursorRestart as exc:
            raise run.ended(code=exc.code, error=str(exc), field=exc.field) from exc
        # A page changes nothing kept, so after either refusal the same cursor reads this page again.
        except WorkspaceRegistryUnavailable as exc:
            raise run.ended(code=exc.code, error=str(exc)) from exc
        except (MemoryQueryChanged, MemoryStoreReadError, RetrievalStateChanged, ReadPoolRetired) as exc:
            raise run.ended(code='retrieval_changed', retryable=True,
                            error='Evidence changed during this request; retry with the same cursor.') from exc
        memory_context = _no_memory(attempted=bool(request.memory_prefixes))
        bundle = _composed_bundle(run, page.selected, page.selection, memory_context, first_rank=page.first_rank)
        items = _public_items(bundle)
        response = RetrievalResponse.success_search(
            request, items=items, ranking=page.ranking,
            channels=SearchFaults().channels(items, corpus_attempted=selection is not None and bool(
                selection.workspace_ids), memory_context=memory_context),
            selection=page.selection, pending=[], notices=list(page.notices),
        )
        return RetrievalExecution(request=request, response=response, query=run.query,
                                  operation_now=run.operation_now, bundle=bundle, corpus_results=[],
                                  memory_context=memory_context, corpus_selection=selection, stages={}, page=page)
    except _SearchEnded as ended:
        return ended.execution


def _search(run: _SearchRun) -> RetrievalExecution:
    """Select, embed, rank, hydrate, choose and compose, then report what each step lost."""
    config = get_context().config()
    selection = _corpus_selection(run)
    # A selection with no workspace searches no corpus: a memory-only setup, or none enabled under `all`.
    corpus_attempted = selection is not None and bool(selection.workspace_ids)
    query_pairs, embedder_fault = _embedded_query(
        run, memory_only=bool(run.request.memory_prefixes) and not corpus_attempted)
    dates = _requested_dates(run)
    ranked = _ranked_channels(run, query_pairs, selection=selection, corpus_attempted=corpus_attempted, dates=dates)
    faults = SearchFaults(embedder=embedder_fault, corpus_index=ranked.corpus_index_fault,
                          memory_index=ranked.memory_index_fault, rerank=ranked.rerank_fault())
    query_embedding = query_pairs[0][1]
    memory_context = _memory_context(run, ranked, query_embedding=query_embedding, dates=dates)
    prefix, calibration_error, tail, pool_qualified = _selected_evidence(run, ranked, memory_context, faults)
    bundle = _composed_bundle(run, prefix.items, prefix.metadata(), memory_context)
    items = _public_items(bundle)
    ranking = _ranking_identity(config, items=items, ranked=ranked, faults=faults, memory_context=memory_context,
                                query_embedding=query_embedding)
    ranking_notices = _ranking_notices(faults, memory_context, ranking_read=ranked.ranking_read,
                                       index_building=getattr(ranked.corpus, 'index_building', False),
                                       calibration_error=calibration_error)
    page = None
    if run.continuations is not None:
        from daecore.server.reads.recall_pages import first_page

        page = first_page(run.request, tail, selection=prefix.metadata(), ranking=ranking, cache=run.continuations,
                          dates=dates, notices=ranking_notices)
    response = RetrievalResponse.success_search(
        run.request,
        items=items,
        ranking=ranking,
        channels=faults.channels(items, corpus_attempted=corpus_attempted, memory_context=memory_context),
        selection=prefix.metadata(),
        pending=_pending_items(bundle),
        notices=_search_notices(run, prefix, ranking_notices, selection=selection, at_least=pool_qualified,
                                continued=page is not None and page.cursor is not None),
    )
    return RetrievalExecution(
        request=run.request,
        response=response,
        query=run.query,
        operation_now=run.operation_now,
        bundle=bundle,
        corpus_results=ranked.corpus,
        memory_context=memory_context,
        corpus_selection=selection,
        stages=dict(getattr(ranked.corpus, 'stages', None) or {}),
        omitted_qualifying=prefix.omitted_qualifying,
        page=page,
    )


def _corpus_selection(run: _SearchRun):
    """The workspaces whose documents count, or None when this search reads no documents.

    A name is checked on every search, since one that matches no workspace is
    a mistake either way; `current` and `all` need the registry only when
    documents are searched, so an unreadable registry never stops a memory search.
    """
    request = run.request
    if not (request.searches_corpus or isinstance(request.workspaces, tuple)):
        return None
    try:
        selection = resolve_workspace_selection(request.workspaces, cwd=request.cwd)
    except ValueError as exc:
        # An unreadable registry carries its own code and is Daecore's failure.
        raise run.ended(code=getattr(exc, 'code', 'invalid_request'), error=str(exc),
                        field=getattr(exc, 'field', None)) from exc
    return selection if request.searches_corpus else None


def _embedded_query(run: _SearchRun, *, memory_only: bool):
    try:
        return embed_query_or_degrade(
            run.query,
            degradation_code=MEMORY_EMBEDDER_UNAVAILABLE if memory_only else CORPUS_EMBEDDER_UNAVAILABLE,
            staging_as_degradation=memory_only,
        )
    except QueryWindowExceeded as exc:
        raise run.query_too_long(exc) from exc


def _requested_dates(run: _SearchRun) -> DateSelection | None:
    """One selection serves the indexed search and the just-saved check alike."""
    first, last = civil_date(run.request.recorded_from), civil_date(run.request.recorded_to)
    return None if first is None and last is None else run.selection_calendar.select(first, last)


def _ranked_channels(run: _SearchRun, query_pairs, *, selection, corpus_attempted: bool,
                     dates: DateSelection | None) -> _RankedChannels:
    from daecore._exclusive_lock import ExecutionQueueLockError
    from daecore.inference.failures import AcceleratorError
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolRetired
    from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

    request = run.request
    period = None
    if dates is not None:
        from daecore.retrieval.selection import ChunkSelection

        period = ChunkSelection.recorded_between(dates)
    try:
        return _RankedChannels(*search_channels(
            run.query,
            query_pairs,
            cwd=request.cwd,
            workspace_selector=request.workspaces,
            resolved_scoping=selection,
            corpus=request.searches_corpus,
            memory_prefixes=request.memory_prefixes,
            period=period,
        ))
    except (ServingWarming, ExecutionQueueLockError):
        # The request adapter publishes the same retryable refusal as startup
        # admission. Cold resources do not mean a search found no evidence. A
        # model-queue lock fault reaches the operator as itself: no index or
        # model failed.
        raise
    except QueryWindowExceeded as exc:
        # The reranker's window can end before the embedder's, as code and
        # paths spend more of its tokens.
        raise run.query_too_long(exc) from exc
    except AcceleratorError as exc:
        raise run.ended(code=exc.code, error=str(exc), retryable=exc.fault_kind != 'non_retryable') from exc
    except (MemoryQueryChanged, RetrievalStateChanged, ReadPoolRetired) as exc:
        raise run.ended(code='retrieval_changed', retryable=True,
                        error='Evidence changed during this request; retry the search.') from exc
    except (SchemaMismatchError, EmbedderMismatchError):
        # An unusable index is a fault that makes Daecore unavailable, never a
        # degraded channel; the request adapter returns the index-fault refusal.
        raise
    except Exception as exc:  # noqa: BLE001 - derived state can degrade independently
        # Ranked corpus and memory share the derived index. Its failure cannot
        # introduce unscored canonical records; only the pending-write sidecar
        # remains available from the store.
        stderr_note(
            'daecore: derived retrieval index unavailable; '
            f'serving available channels ({exception_text.reason(exc)})',
        )
        return _RankedChannels(
            [], None, {},
            corpus_index_fault=CORPUS_INDEX_UNAVAILABLE if corpus_attempted else None,
            memory_index_fault=MEMORY_INDEX_UNAVAILABLE if request.memory_prefixes else None,
        )


def _no_memory(*, attempted: bool, **facts) -> dict[str, Any]:
    return {
        'items': [],
        'ranking_pipeline': None,
        'score_kind': None,
        'degraded': False,
        'degradation_reason': None,
        'dropped': [],
        'filtered_total': 0,
        'filtered_reasons': {},
        'attempted': attempted,
        **facts,
    }


def _memory_unavailable(reason: str, detail: str, *, cause: Exception | None = None) -> dict[str, Any]:
    if cause is not None:
        stderr_note(
            f'daecore: retrieval memory channel {reason} '
            f'({exception_text.reason(cause)}); corpus served when available',
        )
    return _no_memory(attempted=True, degraded=True, degradation_reason=reason, filtered_total=1,
                      filtered_reasons={reason: detail})


def _memory_context(run: _SearchRun, ranked: _RankedChannels, *, query_embedding,
                    dates: DateSelection | None) -> dict[str, Any]:
    """Hydrate the fused memory rows and run live store-side eligibility."""
    context = _hydrated_memory(run, ranked, query_embedding=query_embedding, dates=dates)
    channel_fault = getattr(ranked.corpus, 'memory_degradation', None)
    if channel_fault:
        context['degraded'] = True
        context['degradation_reason'] = channel_fault
    return context


def _hydrated_memory(run: _SearchRun, ranked: _RankedChannels, *, query_embedding,
                     dates: DateSelection | None) -> dict[str, Any]:
    from daecore.server.reads.recall import MEMORY_STORE_UNAVAILABLE

    if not run.request.memory_prefixes:
        return _no_memory(attempted=False)
    if ranked.memory_hits is MEMORY_STORE_UNAVAILABLE:
        return _memory_unavailable('memory_store_unavailable',
                                   'the store could not be opened to hydrate ranked memory rows')
    try:
        store = get_context().memory_store()
    except Exception as exc:  # noqa: BLE001 - corpus can still answer
        return _memory_unavailable('memory_store_unavailable', 'the store could not be opened; see the daemon log',
                                   cause=exc)
    try:
        if ranked.memory_hits is None and not store.database.has_records():
            return _no_memory(attempted=False, pending=[])
        context = _prepared_memory(run, store, ranked, dates=dates)
    except Exception as exc:  # noqa: BLE001 - corpus can still answer
        context = _memory_unavailable('memory_context_unavailable', 'memory retrieval raised; see the daemon log',
                                      cause=exc)
    context['attempted'] = True
    if ranked.memory_index_fault:
        context['degraded'] = True
        context['degradation_reason'] = ranked.memory_index_fault
    if query_embedding is None and not context.get('degraded'):
        context['degraded'] = True
        context['degradation_reason'] = MEMORY_EMBEDDER_UNAVAILABLE
    return context


def _prepared_memory(run: _SearchRun, store, ranked: _RankedChannels, *, dates: DateSelection | None) -> dict[str, Any]:
    from daecore.memory.search import pending_context_hit
    from daecore.retrieval.context_composer import PENDING_SCAN, prepare_memory_context

    request = run.request

    def pending_admits(record) -> bool:
        # A just-saved memory answers only the kinds asked for and a period that includes it, by the
        # same selection the indexed search applies; one without a time sorts before every date.
        at, _basis = recorded_time(record.origin, record.created_at, record.metadata)
        position = sortable_time(at) or ''
        return record.id.startswith(request.memory_prefixes) and (dates is None or dates.contains(position))

    context = prepare_memory_context(
        hits=ranked.memory_hits,
        pending_hit=pending_context_hit(store, request.query or '', limit=PENDING_SCAN, admits=pending_admits,
                                        seen={hit.record.id for hit in ranked.memory_hits or ()}),
    )
    for item in context.get('items') or []:
        metadata = ranked.memory_ranks.get(item.get('memory_id'), {})
        item.update(metadata)
        if 'score_kind' in metadata:
            item.setdefault('evidence', {})['score_kind'] = metadata['score_kind']
    return context


def _selected_evidence(run: _SearchRun, ranked: _RankedChannels, memory_context: dict[str, Any], faults: SearchFaults):
    """The qualifying prefix of the candidates, why calibration was refused, if it was, the
    qualifying candidates the limit left out, in their ranked order, and whether every candidate of a
    full ranking qualified, so that more may qualify than were ranked."""
    from daecore.retrieval.context_composer import context_items
    from daecore.retrieval.prefix_selection import (
        CalibrationRejectedError,
        registered_calibration,
        select_prefix,
    )

    binding = getattr(ranked.corpus, 'calibration_binding', None)
    calibration_error = None
    try:
        calibration = registered_calibration(binding)
    except CalibrationRejectedError as exc:
        calibration, calibration_error = None, str(exc)
    candidates = context_items(ranked.corpus, memory_context)
    prefix = select_prefix(
        candidates,
        calibration=calibration, calibration_error=calibration_error,
        binding=binding,
        limit=run.result_limit,
        healthy=ranked.rerank_served and faults.clear,
        reranker_configured=ranked.rerank_served or rerank_requested(),
        # Without the query embedder no channel ran dense search, so keyword
        # matching alone found the candidates.
        lexical_only=faults.embedder is not None,
    )
    # The selector counted them; they follow its limit in the order it read.
    tail = [{**item, 'usefulness_probability': calibration.probability(item['rerank_score']),
             'selection_confident': True}
            for item in candidates[run.result_limit:run.result_limit + (prefix.omitted_qualifying or 0)]]
    from daecore.retrieval.channel_fusion import RERANK_MAX

    pool_qualified = len(candidates) >= RERANK_MAX and run.result_limit + len(tail) >= len(candidates)
    return prefix, calibration_error, tail, pool_qualified


def _composed_bundle(run: _SearchRun, selected, selection: dict[str, Any], memory_context: dict[str, Any], *,
                     first_rank: int = 1) -> dict[str, Any]:
    from daecore.retrieval.context_composer import CompositionBudgetExceeded, compose_context_bundle

    try:
        return compose_context_bundle(
            run.query, selected, selection=selection, memory_context=memory_context,
            focus=run.request.focus, bounded=run.bounded, calendar=run.display_calendar,
            labels=_selected_labels(selected), first_rank=first_rank,
        )
    except CompositionBudgetExceeded as exc:
        raise run.ended(code='composition_failed',
                        error='The selected evidence exceeds the response budget; use a more specific query.') from exc


def _pending_items(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    return [{'reference': item['memory_id'], 'excerpt': item['excerpt'], 'memory_revision': item['memory_revision'],
             'recorded_at': item['recorded_at'], 'time_basis': item['time_basis']}
            for item in bundle['pending']]


def _ranking_notices(faults: SearchFaults, memory_context: dict[str, Any], *,
                     ranking_read: tuple[int, int] | None, calibration_error: str | None,
                     index_building: bool) -> list[dict[str, Any]]:
    """What a reply says about how its results were found and ranked; each later page of them says it again."""
    from daecore.inference.execution import request_budget
    from daecore.server.notices import tool_notice

    notices = faults.notices(memory_context)
    if index_building:
        notices.append(tool_notice('source_index_building'))
    if ranking_read is not None:
        scored, candidates = ranking_read
        notices.append(tool_notice('ranking_partial', count=scored, limit=candidates))
    budget = request_budget()
    for failure in budget.failures if budget is not None else ():
        notice = tool_notice(failure.code, reason='Available evidence is returned with reduced retrieval quality.',
                             provider=failure.provider)
        if notice not in notices:
            notices.append(notice)
    if calibration_error:
        notices.append(tool_notice('calibration_rejected', reason=calibration_error))
    return notices


def _search_notices(run: _SearchRun, prefix, ranking_notices: list[dict[str, Any]], *, selection, at_least: bool,
                    continued: bool) -> list[dict[str, Any]]:
    from daecore.server.notices import tool_notice

    notices = list(ranking_notices)
    if prefix.omitted_qualifying is not None:
        notices.append(tool_notice('recall_limit_reached', count=prefix.omitted_qualifying, limit=run.result_limit,
                                   at_least=at_least, continued=continued))
    if selection is not None and selection.state == 'unresolved':
        from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE

        notices.append(tool_notice(CORPUS_UNRESOLVED_CODE, reason=selection.reason,
                                   display_name=selection.display_name))
    return notices


def _reranker_state(items: list[dict[str, Any]], ranked: _RankedChannels, faults: SearchFaults) -> str:
    if faults.rerank is not None:
        # A device too slow for the call is not a failed reranker.
        return 'time_limited' if getattr(faults.rerank, 'code', None) == RERANK_TIME_LIMITED else 'degraded'
    if ranked.ranking_read:
        # Part of the head was ranked, whichever of its candidates later failed to read.
        return 'partial'
    if ranked.rerank_served:
        return 'served'
    if not items:
        return 'not_run_no_candidates'
    if not rerank_requested():
        return 'operator_off'
    return 'unavailable'


def _ranking_identity(config, *, items: list[dict[str, Any]], ranked: _RankedChannels, faults: SearchFaults,
                      memory_context: dict[str, Any], query_embedding) -> dict[str, Any]:
    """Describe the ranking that actually served, then bind it by digest."""
    from daecore.retrieval.evidence import served_pipeline

    identity = {
        'pipeline': served_pipeline(embedded=query_embedding is not None, reranked=ranked.rerank_served),
        'fusion': 'rrf',
        'embedder': getattr(config, 'embedder_model', None),
        'reranker': getattr(config, 'reranker_model', None),
        'reranker_state': _reranker_state(items, ranked, faults),
        'generation': getattr(ranked.corpus, 'served_generation', None),
        'index_signature': getattr(ranked.corpus, 'served_index_signature', None),
        'memory_pipeline': memory_context.get('ranking_pipeline'),
    }
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    identity['identity'] = hashlib.sha256(encoded).hexdigest()
    return identity


def _selected_labels(items) -> dict:
    """Stored classifier labels for the selected items under the current contract.

    Labels describe evidence already chosen; an unavailable label store leaves
    every item's labels unknown rather than failing or changing the recall.
    """
    digests = [item['classifier_input_digest'] for item in items if item.get('classifier_input_digest')]
    if not digests:
        return {}
    from daecore.classifier.labels import current_contract

    try:
        contract = current_contract()
        store = get_context().memory_store(prepare=False) if contract is not None else None
        return {} if store is None else store.facet_labels(digests, contract=contract)
    except Exception:  # noqa: BLE001 - unknown labels stay unknown; recall still answers
        return {}


def _public_items(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Project composed passages into the CLI result shape."""
    output: list[dict[str, Any]] = []
    for rank, atom in enumerate(bundle.get('items') or (), start=1):
        reference = evidence_reference(atom)
        output.append({
            'reference': reference,
            'memory_revision': atom.get('memory_revision'),
            'kind': evidence_kind(reference),
            'channel': (
                'memory'
                if atom.get('channel') == 'generated_memory'
                else 'corpus'
            ),
            'rank': rank,
            'score': atom.get('score'),
            'score_kind': atom.get('score_kind'),
            'excerpt': atom.get('excerpt') or '',
            'source': atom.get('source'),
            'source_path': atom.get('source_path'),
            'section_path': atom.get('section_path'),
            'origin': atom.get('origin'),
            'annotations': atom.get('annotations_summary') or [],
            'evidence': atom.get('evidence') or {},
            'fused_rank': atom.get('fused_rank'),
            'hybrid_rank': atom.get('hybrid_rank'),
            'pending_projection': False,
            'usefulness_probability': atom.get('usefulness_probability'),
            'selection_confident': bool(atom.get('selection_confident')),
            'search_text_id': atom.get('search_text_id'),
            'provenance': atom.get('provenance') or [],
            'provenance_count': atom.get('provenance_count') or 1,
            **({'also_in': atom['also_in']} if atom.get('also_in') else {}),
            'original_length': atom['original_length'],
            'truncated': not atom['excerpt_exact'],
            'created_at': atom.get('created_at'),
            'recorded_at': atom.get('recorded_at'),
            'time_basis': atom.get('time_basis'),
            'origin_workspace_ids': atom.get('origin_workspace_ids'),
        })
    return output


def _inspection_workspace_root(config, workspace_id: str | None) -> str | None:
    """Resolve a stored relative source path's base without probing source files.

    Never borrow the daemon's working directory for a different workspace.
    The root is registered location metadata, not a freshness or access claim.
    """
    if not getattr(config, 'is_global', False):
        if (getattr(config, 'workspace_id', None) or None) != (workspace_id or None):
            return None
        root = getattr(config, 'repo_root', None)
        return str(root) if root is not None else None
    if not workspace_id:
        return None
    # Access was checked before inspection. A later registry read can only
    # enrich the location; it cannot authorize another workspace's root.
    registry = load_registry_or_none()
    workspace = registry.get(workspace_id) if registry is not None else None
    if workspace is None or workspace.disabled or workspace.availability != 'available':
        return None
    return workspace.root_path


def _visible_passages(config) -> tuple[str, tuple]:
    """Current source passages accessible by either full or shortened id."""
    current = 'SELECT id FROM chunks WHERE memory_id IS NULL AND invalid_at IS NULL'
    if not getattr(config, 'is_global', False):
        return current, ()
    registry = require_registry()
    enabled = sorted(entry.workspace_id for entry in registry.workspaces if not entry.disabled)
    if not enabled:
        return current + ' AND 0', ()
    return current + f" AND workspace_id IN ({','.join('?' * len(enabled))})", tuple(enabled)


def _inspection_document_scope(conn, config, *, projects=None):
    """Exact-handle reads share one admitted document population."""
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import consented_source_ids

    roots = {}
    if getattr(config, 'is_global', False):
        from daecore.workspace.project_links import ProjectView

        projects = projects if projects is not None else ProjectView(require_registry())
        enabled = [entry.workspace_id for entry in projects.registered.values() if not entry.disabled]
        roots = projects.roots()
    else:
        enabled = [str(row[0]) for row in conn.execute("SELECT DISTINCT workspace_id FROM documents WHERE origin='corpus'")]
    return enabled, roots, tuple(consented_source_ids(consent_state()))


def _visible_documents(conn, config) -> tuple[str, tuple]:
    """Exact document handles follow passage access and imported-source consent."""
    from daecore.storage.index.link_view import IndexLinkView

    enabled, roots, imports = _inspection_document_scope(conn, config)
    return IndexLinkView(conn, enabled, roots=roots, imports=imports).document_selection()


@dataclass(slots=True)
class _InspectionReaders:
    """The read-only boundaries one inspection opened for its evidence kind."""

    store: Any = None
    index: Any = None
    support_index: Any = None
    project_names: dict[str, str] | None = None

    def citations(self, reader):
        from daecore.storage.index.citation_reading import IndexCitationView

        registry = load_registry_or_none()
        if registry is None:
            return None
        projects = reader.project_view(registry)
        self.project_names = projects.labels
        if self.support_index is not None:
            enabled, roots, imports = _inspection_document_scope(self.support_index, get_context().config(), projects=projects)
            return IndexCitationView(self.support_index, (*enabled, *imports), roots=roots)
        return None


def _memory_readers(readers: ExitStack) -> _InspectionReaders:
    """The store, with source support when the index can give it.

    Source support is optional to the exact canonical read. A missing index
    is disclosed by the shared support projection.
    """
    opened = _InspectionReaders(store=readers.enter_context(get_context().inspection_store()))
    try:
        from daecore.server.reads.links import optional_support_index

        opened.support_index = readers.enter_context(optional_support_index())
    except Exception:  # noqa: BLE001 -- exact memory remains readable without source judgments
        opened.support_index = None
    return opened


def _source_readers(kind: EvidenceKind, readers: ExitStack) -> _InspectionReaders:
    """The published index, with the store only for a passage's optional labels.

    Never construct a searcher here. Its first-access path may start a
    rebuild. Inspection reads only the already-published generation: through
    a reader an open searcher lends, or the read-only boundary.
    """
    index = readers.enter_context(get_context().inspection_index())
    if index is None and kind is EvidenceKind.DOCUMENT:
        raise InspectionUnavailable('no serving document index is available; retry when indexing is ready')
    opened = _InspectionReaders(index=index)
    if kind is EvidenceKind.CORPUS:
        # Corpus labels share the canonical store. An unavailable label
        # store leaves these display fields unknown; the passage still reads.
        from daecore.classifier.labels import current_contract

        if current_contract() is not None:
            try:
                opened.store = readers.enter_context(get_context().inspection_store())
            except Exception:  # noqa: BLE001 -- optional display enrichment
                opened.store = None
    return opened


def _visible_evidence(kind: EvidenceKind, index) -> dict | None:
    """Per kind, what this request may name, so hidden evidence can be neither read nor ambiguous."""
    if kind is EvidenceKind.CORPUS:
        return {EvidenceKind.CORPUS: _visible_passages(get_context().config())}
    if kind is EvidenceKind.DOCUMENT:
        return {EvidenceKind.DOCUMENT: _visible_documents(index, get_context().config())}
    return None


def execute_inspection(request: RetrievalRequest, *, show=None, lineage_after: int | str | None = None,
                       sections: frozenset[str] | None = None, bodies_after: str = '',
                       bodies_limit: int | None = None, delivery_cursor: str | None = None,
                       first_page: bool = True) -> RetrievalExecution:
    """Resolve one exact typed reference without models, logs, or mutation.

    ``show`` renders the times the inspection's sentences name; an MCP reply
    passes its calendar's, and the HTTP protocol keeps stored text. An MCP
    page names the ``sections`` it shows and the bodies it can hold; the
    defaults read everything.
    """
    if request.mode != 'inspect':
        raise ValueError('execute_inspection requires inspect mode')

    from daecore.agent_use.features import current_features
    from daecore.memory.canonical.errors import MemoryQueryChanged, MemoryStoreReadError
    from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
    from daecore.memory.name_support import current_name_support
    from daecore.storage.database import DB_ERRORS, ReadPoolRetired, is_database_interruption

    reference = request.reference or ''
    kind = require_kind(
        reference,
        {EvidenceKind.MEMORY, EvidenceKind.IMPORTED, EvidenceKind.CORPUS, EvidenceKind.DOCUMENT},
        operation='evidence inspection',
    ).kind
    with ExitStack() as readers:
        memory_kind = kind in {EvidenceKind.MEMORY, EvidenceKind.IMPORTED}
        opened = _memory_readers(readers) if memory_kind else _source_readers(kind, readers)
        features = current_features()
        try:
            payload = inspect_evidence(
                reference,
                store=opened.store,
                index_conn=opened.index,
                options=InspectionOptions(
                    include_bodies=request.include_bodies,
                    cursor=request.cursor,
                    show=show,
                    classifier_installed=features.classifier_installed if features is not None else None,
                    lineage_after=lineage_after,
                    sections=sections,
                    bodies_after=bodies_after,
                    bodies_limit=bodies_limit,
                    delivery_cursor=delivery_cursor,
                    first_page=first_page,
                    citations_factory=opened.citations,
                    names_factory=current_name_support,
                    selections=_visible_evidence(kind, opened.index),
                ),
            )
        except (MemoryQueryChanged, ReadPoolRetired) as exc:
            raise InspectionUnavailable('Memory or its reader generation changed; retry the inspection.') from exc
        except MemoryStoreReadError as exc:
            raise InspectionUnavailable(str(exc)) from exc
        except DB_ERRORS as exc:
            if is_database_interruption(exc):
                raise
            raise InspectionUnavailable('The evidence could not be read. Retry the inspection.') from exc
        if kind is EvidenceKind.CORPUS:
            occurrence = payload['occurrence']
            occurrence['workspace_root'] = _inspection_workspace_root(
                get_context().config(), occurrence.get('workspace_id'),
            )
    return RetrievalExecution(request=request, response=RetrievalResponse.success_inspection(request, payload),
                              project_names=opened.project_names)


def execute_retrieval(request: RetrievalRequest) -> RetrievalExecution:
    if request.mode == 'search':
        from daecore.time_utils import calendar

        # The CLI receives whole selected passages, including pending memory.
        # Only the MCP adapter packs evidence into a host context allowance.
        # Its dates are local days; the protocol payload keeps canonical times.
        return execute_search(request, bounded=False, result_limit=CLI_RESULT_LIMIT, selection_calendar=calendar())
    return execute_inspection(request)


__all__ = [
    'RetrievalExecution',
    'execute_inspection',
    'execute_retrieval',
    'execute_search',
]
