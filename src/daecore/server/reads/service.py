"""One daemon-owned execution boundary for relevance search and inspection."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from daecore import exception_text, read_posture
from daecore.inference.sequence_budget import QueryWindowExceeded
from daecore.memory.records.origin_rights import recorded_time
from daecore.relay_support.diagnostics import stderr_note
from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse
from daecore.retrieval.prefix_selection import MAX_SELECTED
from daecore.retrieval.presentation import evidence_kind, evidence_reference
from daecore.retrieval.reranking import rerank_configured, rerank_requested
from daecore.server.lifecycle import ServingWarming, get_context
from daecore.server.reads.clamps import validate_query
from daecore.server.reads.degradation import (
    CORPUS_EMBEDDER_UNAVAILABLE as _CORPUS_EMBEDDER_DEGRADATION,
)
from daecore.server.reads.degradation import (
    CORPUS_INDEX_UNAVAILABLE as _CORPUS_INDEX_DEGRADATION,
)
from daecore.server.reads.degradation import (
    MEMORY_EMBEDDER_UNAVAILABLE as _MEMORY_EMBEDDER_DEGRADATION,
)
from daecore.server.reads.degradation import (
    MEMORY_INDEX_UNAVAILABLE as _MEMORY_INDEX_DEGRADATION,
)
from daecore.server.reads.degradation import (
    RERANK_DEGRADED as _RERANK_DEGRADED,
)
from daecore.server.reads.degradation import (
    embed_query_or_degrade as _embed_query_or_degrade,
)
from daecore.server.reads.recall import search_channels
from daecore.server.scoping import load_registry_or_none, resolve_workspace_selection
from daecore.time_utils import Calendar, DateSelection, sortable_time, utc_now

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
    embedder_degradation: str | None = None
    rerank_degradation: object | None = None
    elapsed_ms: float = 0.0
    stages: dict[str, Any] | None = None


def _memory_unavailable(reason: str, detail: str, exc: Exception) -> dict[str, Any]:
    stderr_note(
        f'daecore: retrieval memory channel {reason} '
        f'({exception_text.reason(exc)}); corpus served when available',
    )
    return {
        'items': [],
        'ranking_pipeline': None,
        'score_kind': None,
        'degraded': True,
        'degradation_reason': reason,
        'dropped': [],
        'filtered_total': 1,
        'filtered_reasons': {reason: detail},
    }


def _memory_context(
    request: RetrievalRequest,
    *,
    memory_hits,
    memory_rank_metadata: dict[str, dict[str, int]],
    operation_now,
    query_embedding,
    index_degradation: str | None = None,
    dates: DateSelection | None = None,
) -> dict[str, Any]:
    """Hydrate the fused memory rows and run live store-side eligibility.

    ``dates`` is the request's date selection, if it has one.
    """

    from daecore.memory.search import pending_context_hit
    from daecore.retrieval.context_composer import PENDING_SCAN, prepare_memory_context
    from daecore.server.reads.links import optional_name_support
    from daecore.server.reads.recall import MEMORY_STORE_UNAVAILABLE

    if not request.memory_prefixes:
        return {
            'items': [],
            'ranking_pipeline': None,
            'score_kind': None,
            'degraded': False,
            'degradation_reason': None,
            'dropped': [],
            'filtered_total': 0,
            'filtered_reasons': {},
            'attempted': False,
        }
    if memory_hits is MEMORY_STORE_UNAVAILABLE:
        return {
            'items': [],
            'ranking_pipeline': None,
            'score_kind': None,
            'degraded': True,
            'degradation_reason': 'memory_store_unavailable',
            'dropped': [],
            'filtered_total': 1,
            'filtered_reasons': {
                'memory_store_unavailable': (
                    'the store could not be opened to hydrate ranked memory rows'
                ),
            },
            'attempted': True,
        }
    try:
        store = get_context().memory_store()
    except Exception as exc:  # noqa: BLE001 - corpus can still answer
        context = _memory_unavailable(
            'memory_store_unavailable',
            'the store could not be opened; see the daemon log',
            exc,
        )
        context['attempted'] = True
        return context
    try:
        if memory_hits is None and not store.backend.has_records():
            return {
                'items': [], 'pending': [], 'attempted': False,
                'ranking_pipeline': None, 'score_kind': None,
                'degraded': False, 'degradation_reason': None,
                'dropped': [], 'filtered_total': 0, 'filtered_reasons': {},
            }
        def pending_admits(record) -> bool:
            # A just-saved memory answers only the kinds asked for and a period that includes it, by the
            # same selection the indexed search applies; one without a time sorts before every date.
            at, _basis = recorded_time(record.origin, record.created_at, record.metadata)
            position = sortable_time(at) or ''
            return record.id.startswith(request.memory_prefixes) and (dates is None or dates.contains(position))

        context = prepare_memory_context(
            hits=None if index_degradation else memory_hits,
            now=operation_now,
            pending_hit=pending_context_hit(store, request.query or '', limit=PENDING_SCAN,
                                            admits=pending_admits, seen={hit.record.id for hit in memory_hits or ()},
                                            open_names=optional_name_support),
        )
        for item in context.get('items') or []:
            metadata = memory_rank_metadata.get(item.get('memory_id'), {})
            item.update(metadata)
            if 'score_kind' in metadata:
                item.setdefault('evidence', {})['score_kind'] = metadata['score_kind']
    except Exception as exc:  # noqa: BLE001 - corpus can still answer
        context = _memory_unavailable(
            'memory_context_unavailable',
            'memory retrieval raised; see the daemon log',
            exc,
        )
    context['attempted'] = True
    if index_degradation:
        context['degraded'] = True
        context['degradation_reason'] = index_degradation
    if query_embedding is None and not context.get('degraded'):
        context['degraded'] = True
        context['degradation_reason'] = _MEMORY_EMBEDDER_DEGRADATION
    return context


def _selected_labels(items) -> dict:
    """Stored classifier labels for the selected items under the current contract.

    Labels describe evidence already chosen; an unavailable label store leaves
    every item's labels unknown rather than failing or changing the recall.
    """
    digests = [item['classifier_input_digest'] for item in items if item.get('classifier_input_digest')]
    if not digests:
        return {}
    from daecore.inference.roles.classifier import current_contract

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
            'lifecycle': atom.get('lifecycle'),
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
            'original_length': atom['original_length'],
            'truncated': not atom['excerpt_exact'],
            'created_at': atom.get('created_at'),
            'recorded_at': atom.get('recorded_at'),
            'time_basis': atom.get('time_basis'),
            'origin_workspace_ids': atom.get('origin_workspace_ids'),
        })
    return output


def _ranking_identity(
    config,
    *,
    items: list[dict[str, Any]],
    query_embedding,
    rerank_served: bool,
    rerank_degradation,
    memory_context: dict[str, Any],
    served_generation: int | None,
    served_index_signature: str | None,
) -> dict[str, Any]:
    """Describe the ranking that actually served, then bind it by digest."""
    if rerank_degradation is not None:
        reranker_state = 'degraded'
    elif rerank_served:
        reranker_state = 'served'
    elif not items:
        reranker_state = 'not_run_no_candidates'
    elif not rerank_requested():
        reranker_state = 'operator_off'
    elif not rerank_configured():
        reranker_state = 'not_configured'
    else:
        reranker_state = 'unavailable'
    pipeline = (
        'lexical_fallback'
        if query_embedding is None
        else 'hybrid_rerank'
        if rerank_served
        else 'hybrid_fusion'
    )
    identity = {
        'pipeline': pipeline,
        'fusion': 'rrf',
        'embedder': getattr(config, 'embedder_model', None),
        'reranker': getattr(config, 'reranker_model', None),
        'reranker_state': reranker_state,
        'generation': served_generation,
        'index_signature': served_index_signature,
        'memory_pipeline': memory_context.get('ranking_pipeline'),
    }
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    identity['identity'] = hashlib.sha256(encoded).hexdigest()
    return identity


def _degradation_notices(
    *,
    embedder_degradation: str | None,
    corpus_index_degradation: str | None,
    rerank_degradation,
    memory_context: dict[str, Any],
) -> list[dict[str, Any]]:
    from daecore.server.notices import tool_notice

    notices: list[dict[str, Any]] = []
    if embedder_degradation:
        notices.append(tool_notice(embedder_degradation))
    if corpus_index_degradation:
        notices.append(tool_notice(corpus_index_degradation))
    if rerank_degradation is not None:
        notices.append({
            'code': str(getattr(rerank_degradation, 'code', _RERANK_DEGRADED)),
            'message': str(getattr(rerank_degradation, 'message', _RERANK_DEGRADED)),
        })
    if memory_context.get('degraded'):
        notices.append(tool_notice('memory_channel_degraded', reason=memory_context.get('degradation_reason')))
    return notices


def _query_too_long(request: RetrievalRequest, query: str, exc: QueryWindowExceeded, *,
                    operation_now, started: float) -> RetrievalExecution:
    """Refuse a question a ranking model would read only in part, saying how far to shorten it."""
    words = len(query.split())
    # Writing without spaces between words (Chinese, Japanese, Thai) is measured in characters.
    unit, size = ('words', words) if words > 1 and len(query) <= 20 * words else ('characters', len(query))
    readable = max(1, size * exc.limit // exc.tokens)
    return RetrievalExecution(
        request=request, query=query, operation_now=operation_now,
        response=RetrievalResponse.failure(
            request, mode='search', code='query_too_long',
            error=(f'Recall reads about {readable} {unit} of one question; this one has about {size} '
                   f'({exc.tokens} {exc.model} tokens, limit {exc.limit}). Ask one shorter question that keeps '
                   'the names, dates and conditions that matter, or split it into separate recalls.'),
        ), elapsed_ms=(time.perf_counter() - started) * 1000,
    )


def execute_search(
    request: RetrievalRequest, *, focus: str | None = None, bounded: bool = True,
    result_limit: int = MAX_SELECTED, selection_calendar: Calendar | None = None,
    display_calendar: Calendar | None = None,
) -> RetrievalExecution:
    from daecore.inference.execution import inference_request
    # MCP and HTTP supply their execution deadlines. Direct internal callers
    # receive the availability allowance without a transport timeout policy.
    with inference_request(deadline=None):
        return _execute_search(request, focus=focus, bounded=bounded, result_limit=result_limit,
                               selection_calendar=selection_calendar, display_calendar=display_calendar)


def _execute_search(
    request: RetrievalRequest,
    *,
    focus: str | None = None,
    bounded: bool = True,
    result_limit: int = MAX_SELECTED,
    selection_calendar: Calendar | None = None,
    display_calendar: Calendar | None = None,
) -> RetrievalExecution:
    """Run one current-state relevance request through the fused authority.

    ``selection_calendar`` resolves the request's dates and ``display_calendar``
    shows the reply's times; each is UTC unless the caller passes one.
    """
    if request.mode != 'search':
        raise ValueError('execute_search requires search mode')

    from daecore.retrieval.context_composer import (
        compose_context_bundle,
    )
    from daecore.time_utils import UTC_CALENDAR, civil_date, utc_now

    selection_calendar = selection_calendar or UTC_CALENDAR
    display_calendar = display_calendar or UTC_CALENDAR
    started = time.perf_counter()
    query = validate_query(request.query or '')
    operation_now = read_posture.content_time(utc_now)
    config = get_context().config()
    resolved_scoping = None
    # Workspaces choose whose documents count. A name is checked on every search, since one that
    # matches no workspace is a mistake either way; `current` and `all` need the registry only when
    # documents are searched, so an unreadable registry never stops a memory search.
    if request.searches_corpus or isinstance(request.workspaces, tuple):
        try:
            selection = resolve_workspace_selection(request.workspaces, cwd=request.cwd)
        except ValueError as exc:
            # An unreadable registry carries its own code and is Daecore's failure.
            return RetrievalExecution(
                request=request,
                response=RetrievalResponse.failure(request, mode='search', error=str(exc),
                                                   code=getattr(exc, 'code', 'invalid_request')),
            )
        if request.searches_corpus:
            resolved_scoping = selection
    corpus_selection = resolved_scoping
    # A selection with no workspace searches no corpus: a memory-only setup, or none enabled under `all`.
    corpus_attempted = corpus_selection is not None and bool(corpus_selection.workspace_ids)
    memory_only = bool(request.memory_prefixes) and not corpus_attempted
    try:
        query_pairs, embedder_degradation = _embed_query_or_degrade(
            query,
            degradation_code=(
                _MEMORY_EMBEDDER_DEGRADATION
                if memory_only else _CORPUS_EMBEDDER_DEGRADATION
            ),
            staging_as_degradation=memory_only,
        )
    except QueryWindowExceeded as exc:
        return _query_too_long(request, query, exc, operation_now=operation_now, started=started)
    query_embedding = query_pairs[0][1]
    corpus_index_degradation = None
    memory_index_degradation = None
    from daecore.inference.execution import AcceleratorError
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolRetired
    from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

    period = None
    first, last = civil_date(request.recorded_from), civil_date(request.recorded_to)
    # One selection serves the indexed search and the just-saved check alike.
    dates = None if first is None and last is None else selection_calendar.select(first, last)
    if dates is not None:
        from daecore.retrieval.selection import ChunkSelection

        period = ChunkSelection.recorded_between(dates)
    try:
        corpus_results, memory_hits, memory_rank_metadata = (
            search_channels(
                query,
                query_pairs,
                cwd=request.cwd,
                workspace_selector=request.workspaces,
                resolved_scoping=resolved_scoping,
                corpus=request.searches_corpus,
                memory_prefixes=request.memory_prefixes,
                period=period,
            )
        )
    except ServingWarming:
        # The request adapter publishes the same retryable refusal as startup
        # admission. Cold resources do not mean a search found no evidence.
        raise
    except QueryWindowExceeded as exc:
        # The reranker's window can end before the embedder's, as code and
        # paths spend more of its tokens.
        return _query_too_long(request, query, exc, operation_now=operation_now, started=started)
    except AcceleratorError as exc:
        return RetrievalExecution(
            request=request, query=query, operation_now=operation_now,
            response=RetrievalResponse.failure(request, mode='search', code=exc.code, error=str(exc),
                                               retryable=exc.fault_kind != 'non_retryable'),
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
    except (MemoryQueryChanged, RetrievalStateChanged, ReadPoolRetired):
        return RetrievalExecution(
            request=request, query=query, operation_now=operation_now,
            response=RetrievalResponse.failure(
                request, mode='search',
                code='retrieval_changed', retryable=True,
                error='Evidence changed during this request; retry the search.',
            ), elapsed_ms=(time.perf_counter() - started) * 1000,
        )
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
        corpus_results = []
        memory_hits = None
        memory_rank_metadata = {}
        if request.memory_prefixes:
            memory_index_degradation = _MEMORY_INDEX_DEGRADATION
        if corpus_attempted:
            corpus_index_degradation = _CORPUS_INDEX_DEGRADATION
    rerank_served = any(
        row.get('fused_rank') is not None for row in corpus_results
    ) or any(
        metadata.get('fused_rank') is not None
        for metadata in memory_rank_metadata.values()
    )
    rerank_degradation = getattr(corpus_results, 'rerank_degradation', None)
    served_generation = getattr(corpus_results, 'served_generation', None)
    served_index_signature = getattr(
        corpus_results,
        'served_index_signature',
        None,
    )
    # A successful rerank is the strongest evidence about this request. A
    # sticky breaker record from an earlier request must not overwrite it,
    # and an explicit operator-off posture is not a model degradation.
    if rerank_served or not rerank_requested():
        rerank_degradation = None
    memory_context = _memory_context(
        request,
        memory_hits=memory_hits,
        memory_rank_metadata=memory_rank_metadata,
        operation_now=operation_now,
        query_embedding=query_embedding,
        index_degradation=memory_index_degradation,
        dates=dates,
    )
    memory_fault = getattr(corpus_results, 'memory_degradation', None)
    if memory_fault:
        memory_context['degraded'] = True
        memory_context['degradation_reason'] = memory_fault

    from daecore.retrieval.context_composer import context_items
    from daecore.retrieval.prefix_selection import (
        CalibrationRejectedError,
        registered_calibration,
        select_prefix,
    )

    calibration_binding = getattr(corpus_results, 'calibration_binding', None)
    calibration_error = None
    try:
        calibration = registered_calibration(calibration_binding)
    except CalibrationRejectedError as exc:
        calibration, calibration_error = None, str(exc)
    candidates = context_items(corpus_results, memory_context)
    prefix = select_prefix(
        candidates,
        calibration=calibration, calibration_error=calibration_error,
        binding=calibration_binding,
        limit=result_limit,
        healthy=bool(rerank_served and rerank_degradation is None
                     and embedder_degradation is None
                     and corpus_index_degradation is None and memory_index_degradation is None),
        reranker_configured=rerank_served or rerank_configured(),
        # Without the query embedder no channel ran dense search, so keyword
        # matching alone found the candidates.
        lexical_only=embedder_degradation is not None,
    )
    from daecore.retrieval.context_composer import CompositionBudgetExceeded

    try:
        bundle = compose_context_bundle(
            query, prefix.items, selection=prefix.metadata(), memory_context=memory_context,
            focus=focus or request.focus, bounded=bounded, calendar=display_calendar,
            labels=_selected_labels(prefix.items),
        )
    except CompositionBudgetExceeded:
        return RetrievalExecution(
            request=request, query=query, operation_now=operation_now,
            response=RetrievalResponse.failure(
                request, mode='search', code='composition_failed',
                error='The selected evidence exceeds the response budget; use a more specific query.',
            ), elapsed_ms=(time.perf_counter() - started) * 1000,
        )
    items = _public_items(bundle)
    notices = _degradation_notices(
        embedder_degradation=embedder_degradation,
        corpus_index_degradation=corpus_index_degradation,
        rerank_degradation=rerank_degradation,
        memory_context=memory_context,
    )
    from daecore.server.notices import tool_notice

    if prefix.omitted_qualifying is not None:
        notices.append(tool_notice('recall_limit_reached', count=prefix.omitted_qualifying, limit=result_limit))
    from daecore.inference.execution import request_budget

    budget = request_budget()
    if budget is not None:
        for failure in budget.failures:
            notice = tool_notice(failure.code,
                                 reason='Available evidence is returned with reduced retrieval quality.')
            if notice not in notices:
                notices.append(notice)
    if calibration_error:
        notices.append(tool_notice('calibration_rejected', reason=calibration_error))
    if corpus_selection is not None and corpus_selection.state == 'unresolved':
        from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE

        notices.append(tool_notice(CORPUS_UNRESOLVED_CODE, reason=corpus_selection.reason,
                                   display_name=corpus_selection.display_name))
    memory_attempted = bool(memory_context.get('attempted'))
    shared_degradations = [
        code
        for code, active in (
            (
                str(getattr(rerank_degradation, 'code', _RERANK_DEGRADED)),
                rerank_degradation is not None,
            ),
        )
        if active
    ]
    corpus_degradations = [
        str(notice['code'])
        for notice in notices
        if notice['code'] in {
            _CORPUS_EMBEDDER_DEGRADATION,
            _CORPUS_INDEX_DEGRADATION,
        }
    ] + shared_degradations
    memory_degradations = [
        str(memory_context.get('degradation_reason'))
        if memory_context.get('degraded')
        else None,
        *shared_degradations,
    ]
    memory_degradations = [value for value in memory_degradations if value]
    channels = {
        'corpus': {
            'attempted': corpus_attempted,
            'delivered': sum(item['channel'] == 'corpus' for item in items),
            'degraded': bool(corpus_degradations) if corpus_attempted else False,
            'reason': (
                corpus_degradations[0]
                if corpus_attempted and corpus_degradations else None
            ),
        },
        'memory': {
            'attempted': memory_attempted,
            'delivered': sum(item['channel'] == 'memory' for item in items),
            'degraded': bool(memory_degradations) if memory_attempted else False,
            'reason': (
                memory_degradations[0]
                if memory_attempted and memory_degradations else None
            ),
        },
    }
    ranking = _ranking_identity(
        config,
        items=items,
        query_embedding=query_embedding,
        rerank_served=rerank_served,
        rerank_degradation=rerank_degradation,
        memory_context=memory_context,
        served_generation=served_generation,
        served_index_signature=served_index_signature,
    )
    response = RetrievalResponse.success_search(
        request,
        items=items,
        ranking=ranking,
        channels=channels,
        selection=prefix.metadata(),
        pending=[{'reference': item['memory_id'], 'excerpt': item['excerpt'], 'memory_revision': item['memory_revision'],
                  'recorded_at': item['recorded_at'], 'time_basis': item['time_basis']}
                 for item in bundle['pending']],
        notices=notices,
    )
    return RetrievalExecution(
        request=request,
        response=response,
        query=query,
        operation_now=operation_now,
        bundle=bundle,
        corpus_results=corpus_results,
        memory_context=memory_context,
        corpus_selection=corpus_selection,
        embedder_degradation=embedder_degradation,
        rerank_degradation=rerank_degradation,
        elapsed_ms=(time.perf_counter() - started) * 1000,
        stages=dict(getattr(corpus_results, 'stages', None) or {}),
    )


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
    registry = load_registry_or_none()
    if registry is None:
        raise InspectionUnavailable('workspace access could not be read; retry shortly')
    enabled = sorted(entry.workspace_id for entry in registry.workspaces if not entry.disabled)
    if not enabled:
        return current + ' AND 0', ()
    return current + f" AND workspace_id IN ({','.join('?' * len(enabled))})", tuple(enabled)


def _inspection_document_scope(conn, config):
    """Exact-handle reads share one admitted document population."""
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import consented_source_ids

    roots = {}
    if getattr(config, 'is_global', False):
        registry = load_registry_or_none()
        if registry is None:
            raise InspectionUnavailable('workspace access could not be read; retry shortly')
        enabled = [entry.workspace_id for entry in registry.workspaces if not entry.disabled]
        roots = {entry.workspace_id: entry.root_path for entry in registry.workspaces if entry.root_path}
    else:
        enabled = [str(row[0]) for row in conn.execute("SELECT DISTINCT workspace_id FROM documents WHERE origin='corpus'")]
    return enabled, roots, tuple(consented_source_ids(consent_state()))


def _visible_documents(conn, config) -> tuple[str, tuple]:
    """Exact document handles follow passage access and imported-source consent."""
    from daecore.storage.index.document_state import IndexLinkView

    enabled, roots, imports = _inspection_document_scope(conn, config)
    return IndexLinkView(conn, enabled, roots=roots, imports=imports).document_selection()


def execute_inspection(request: RetrievalRequest, *, show=None, lineage_after: int | None = None) -> RetrievalExecution:
    """Resolve one exact typed reference without models, logs, or mutation.

    ``show`` renders the times the inspection's sentences name; an MCP reply
    passes its calendar's, and the HTTP protocol keeps stored text.
    """
    if request.mode != 'inspect':
        raise ValueError('execute_inspection requires inspect mode')

    from daecore.evidence_identity import EvidenceKind, require_kind
    from daecore.memory.evidence_inspection import inspect_evidence

    started = time.perf_counter()
    reference = request.reference or ''
    parsed = require_kind(
        reference,
        {EvidenceKind.MEMORY, EvidenceKind.IMPORTED, EvidenceKind.CORPUS, EvidenceKind.DOCUMENT},
        operation='evidence inspection',
    )

    store = None
    from contextlib import ExitStack

    index_connection = None
    names_index = None
    citations = None
    with ExitStack() as readers:
        if parsed.kind in {EvidenceKind.MEMORY, EvidenceKind.IMPORTED}:
            store = readers.enter_context(get_context().inspection_store())
            # Source support is optional to the exact canonical read. A
            # missing index is disclosed by the shared support projection.
            try:
                from daecore.server.reads.links import optional_support_index
                from daecore.storage.index.citation_reading import IndexCitationView

                support_connection = readers.enter_context(optional_support_index())
                names_index = support_connection
                if support_connection is not None:
                    enabled, roots, imports = _inspection_document_scope(support_connection, get_context().config())
                    citations = IndexCitationView(support_connection, (*enabled, *imports), roots=roots)
            except Exception:  # noqa: BLE001 -- exact memory remains readable without source judgments
                citations = None
        else:
            # Never construct a searcher here. Its first-access path may
            # start a rebuild. Inspection opens only
            # the already-published generation through the read-only boundary.
            config = get_context().config()
            index_connection = readers.enter_context(get_context().inspection_index())
            if index_connection is None and parsed.kind is EvidenceKind.DOCUMENT:
                raise InspectionUnavailable('no serving document index is available; retry when indexing is ready')
            if parsed.kind is EvidenceKind.CORPUS:
                # Corpus labels share the canonical store. An unavailable label
                # store leaves these display fields unknown; the passage still reads.
                from daecore.inference.roles.classifier import current_contract

                if current_contract() is not None:
                    try:
                        store = readers.enter_context(get_context().inspection_store())
                    except Exception:  # noqa: BLE001 -- optional display enrichment
                        store = None
        from daecore.agent_use.features import current_features

        features = current_features()
        from daecore.memory.canonical.errors import MemoryQueryChanged
        from daecore.storage.database import ReadPoolRetired

        try:
            from daecore.retrieval.name_history import current_name_support

            payload = inspect_evidence(
                reference,
                store=store,
                index_conn=index_connection,
                include_bodies=request.include_bodies,
                cursor=request.cursor,
                now=read_posture.content_time(utc_now),
                show=show,
                classifier_installed=features.classifier_installed if features is not None else None,
                lineage_after=lineage_after,
                citations=citations,
                names_factory=lambda reader: current_name_support(reader, names_index),
                selections=(
                    {EvidenceKind.CORPUS: _visible_passages(config)}
                    if parsed.kind is EvidenceKind.CORPUS else
                    {EvidenceKind.DOCUMENT: _visible_documents(index_connection, config)}
                    if parsed.kind is EvidenceKind.DOCUMENT and index_connection is not None else None
                ),
            )
        except (MemoryQueryChanged, ReadPoolRetired) as exc:
            raise InspectionUnavailable('Memory or its reader generation changed; retry the inspection.') from exc
        if parsed.kind is EvidenceKind.CORPUS:
            occurrence = payload['occurrence']
            occurrence['workspace_root'] = _inspection_workspace_root(
                config, occurrence.get('workspace_id'),
            )
    response = RetrievalResponse.success_inspection(request, payload)
    return RetrievalExecution(
        request=request,
        response=response,
        elapsed_ms=(time.perf_counter() - started) * 1000,
    )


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
