"""One daemon-owned execution boundary for relevance search and inspection."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from typing import Any

from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse
from daecore.server.search.degradation import (
    CORPUS_EMBEDDER_UNAVAILABLE as _CORPUS_EMBEDDER_DEGRADATION,
)
from daecore.server.search.degradation import (
    CORPUS_INDEX_UNAVAILABLE as _CORPUS_INDEX_DEGRADATION,
)
from daecore.server.search.degradation import (
    MEMORY_EMBEDDER_UNAVAILABLE as _MEMORY_EMBEDDER_DEGRADATION,
)
from daecore.server.search.degradation import (
    MEMORY_INDEX_UNAVAILABLE as _MEMORY_INDEX_DEGRADATION,
)
from daecore.server.search.degradation import (
    RERANK_DEGRADED as _RERANK_DEGRADED,
)
from daecore.server.search.degradation import (
    embed_query_or_degrade as _embed_query_or_degrade,
)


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
    selected_items: tuple[dict, ...] = ()
    corpus_results: list[dict[str, Any]] | None = None
    memory_context: dict[str, Any] | None = None
    corpus_selection: object | None = None
    embedder_degradation: str | None = None
    rerank_degradation: object | None = None
    sealed_excluded_count: int = 0
    elapsed_ms: float = 0.0
    stages: dict[str, Any] | None = None


def _rerank_requested() -> bool:
    from daecore.retrieval.searcher import resolve_rerank_mode

    return resolve_rerank_mode() == 'replace'


def _memory_unavailable(reason: str, detail: str, exc: Exception) -> dict[str, Any]:
    print(
        f'daecore: retrieval memory channel {reason} '
        f'({exc.__class__.__name__}: {exc}); corpus served when available',
        file=sys.stderr,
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
) -> dict[str, Any]:
    """Hydrate the fused memory rows and run live store-side eligibility."""
    import daecore.server as server
    from daecore.retrieval.context_composer import prepare_memory_context
    from daecore.server.search import MEMORY_STORE_UNAVAILABLE

    if request.result_type == 'corpus':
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
        store = server._get_memory_store()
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
        context = prepare_memory_context(
            store,
            request.query or '',
            hits=None if index_degradation else memory_hits,
            now=operation_now,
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


def _result_kind(reference: str, fallback: object) -> str:
    if reference.startswith('mem_'):
        return 'owned_memory'
    if reference.startswith('imp_'):
        return 'imported_memory'
    if reference.startswith('corp_'):
        return 'corpus'
    return str(fallback or 'unknown')


def _public_items(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Project bounded Composer atoms into the stable CLI result shape."""
    output: list[dict[str, Any]] = []
    for rank, atom in enumerate(bundle.get('items') or (), start=1):
        reference = str(atom.get('memory_id') or atom.get('chunk_id') or '')
        output.append({
            'reference': reference,
            'kind': _result_kind(reference, atom.get('kind')),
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
            'continuity_cue': atom.get('continuity_cue'),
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
            'revised_at': atom.get('revised_at'),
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
    elif not _rerank_requested():
        reranker_state = 'operator_off'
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
    sealed_excluded_count: int,
    embedder_degradation: str | None,
    corpus_index_degradation: str | None,
    rerank_degradation,
    memory_context: dict[str, Any],
) -> list[dict[str, Any]]:
    notices: list[dict[str, Any]] = []
    if sealed_excluded_count:
        notices.append({
            'code': 'sealed_corpus_excluded',
            'count': sealed_excluded_count,
            'message': (
                f'{sealed_excluded_count} sealed source chunk(s) were excluded '
                'from current-state retrieval.'
            ),
        })
    if embedder_degradation:
        notices.append({
            'code': embedder_degradation,
            'message': (
                'The query embedder was unavailable, so eligible channels used '
                'lexical relevance only.'
            ),
        })
    if corpus_index_degradation:
        notices.append({
            'code': corpus_index_degradation,
            'message': (
                'No verified retrieval index could be read; ranked results '
                'from the affected channels are unavailable.'
            ),
        })
    if rerank_degradation is not None:
        notices.append({
            'code': str(getattr(rerank_degradation, 'code', _RERANK_DEGRADED)),
            'message': str(getattr(rerank_degradation, 'message', _RERANK_DEGRADED)),
        })
    if memory_context.get('degraded'):
        notices.append({
            'code': 'memory_channel_degraded',
            'reason': memory_context.get('degradation_reason'),
            'message': 'The memory channel served with reduced coverage.',
        })
    return notices


def execute_search(
    request: RetrievalRequest,
    *,
    focus: str | None = None,
) -> RetrievalExecution:
    """Run one current-state relevance request through the fused authority."""
    if request.mode != 'search':
        raise ValueError('execute_search requires search mode')
    import daecore.server as server
    from daecore.retrieval.context_composer import (
        compose_context_bundle,
    )
    from daecore.time_utils import utc_now

    started = time.perf_counter()
    query = server._clamp_query(request.query or '')
    operation_now = utc_now()
    config = server._get_config()
    if request.result_type == 'memory':
        corpus_selection = None
        resolved_scoping = None
    else:
        try:
            resolved_scoping = server._resolve_workspace_ids(
                config, request.workspaces, cwd=request.cwd,
            )
        except ValueError as exc:
            return RetrievalExecution(
                request=request,
                response=RetrievalResponse.failure(request, mode='search', error=str(exc), code='invalid_request'),
            )
        corpus_selection = resolved_scoping
    corpus_attempted = corpus_selection is not None and corpus_selection.state == 'pinned'
    memory_only = request.result_type != 'corpus' and not corpus_attempted
    query_pairs, embedder_degradation = _embed_query_or_degrade(
        query,
        degradation_code=(
            _MEMORY_EMBEDDER_DEGRADATION
            if memory_only else _CORPUS_EMBEDDER_DEGRADATION
        ),
        staging_as_degradation=memory_only,
    )
    query_embedding = query_pairs[0][1]
    corpus_index_degradation = None
    memory_index_degradation = None
    from daecore.memory.backend_errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.read_pool import ReadPoolUnavailable

    try:
        corpus_results, memory_hits, memory_rank_metadata = (
            server._search_recall_channels(
                query,
                query_pairs,
                cwd=request.cwd,
                workspace_selector=request.workspaces,
                resolved_scoping=resolved_scoping,
                result_type=request.result_type,
            )
        )
    except (MemoryQueryChanged, RetrievalStateChanged, ReadPoolUnavailable) as exc:
        return RetrievalExecution(
            request=request, query=query, operation_now=operation_now,
            response=RetrievalResponse.failure(
                request, mode='search',
                code='retrieval_busy' if isinstance(exc, ReadPoolUnavailable) else 'retrieval_changed',
                retryable=True, error=(
                    'Retrieval restarted or is busy; retry the search.' if isinstance(exc, ReadPoolUnavailable)
                    else 'Evidence changed repeatedly during this request; retry the search.'
                ),
            ), elapsed_ms=(time.perf_counter() - started) * 1000,
        )
    except Exception as exc:  # noqa: BLE001 - derived state can degrade independently
        # Ranked corpus and memory share the derived index. Its failure cannot
        # introduce unscored canonical records; only the pending-write sidecar
        # remains available from the store.
        print(
            'daecore: derived retrieval index unavailable; '
            f'serving available channels ({exc.__class__.__name__}: {exc})',
            file=sys.stderr,
        )
        corpus_results = []
        memory_hits = None
        memory_rank_metadata = {}
        if request.result_type != 'corpus':
            memory_index_degradation = _MEMORY_INDEX_DEGRADATION
        if corpus_attempted:
            corpus_index_degradation = _CORPUS_INDEX_DEGRADATION
    rerank_served = any(
        row.get('fused_rank') is not None for row in corpus_results
    ) or any(
        metadata.get('fused_rank') is not None
        for metadata in memory_rank_metadata.values()
    )
    sealed_excluded_count = int(
        getattr(corpus_results, 'sealed_excluded_count', 0),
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
    if rerank_served or not _rerank_requested():
        rerank_degradation = None
    memory_context = _memory_context(
        request,
        memory_hits=memory_hits,
        memory_rank_metadata=memory_rank_metadata,
        operation_now=operation_now,
        query_embedding=query_embedding,
        index_degradation=memory_index_degradation,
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
    prefix = select_prefix(
        context_items(corpus_results, memory_context),
        calibration=calibration, calibration_error=calibration_error,
        binding=calibration_binding,
        healthy=bool(rerank_served and rerank_degradation is None
                     and embedder_degradation is None
                     and corpus_index_degradation is None and memory_index_degradation is None),
    )
    from daecore.retrieval.context_composer import CompositionBudgetExceeded

    try:
        bundle = compose_context_bundle(
            query, prefix.items, selection=prefix.metadata(), memory_context=memory_context,
            focus=focus or request.focus, now=operation_now,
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
        sealed_excluded_count=sealed_excluded_count,
        embedder_degradation=embedder_degradation,
        corpus_index_degradation=corpus_index_degradation,
        rerank_degradation=rerank_degradation,
        memory_context=memory_context,
    )
    if calibration_error:
        notices.append({'code': 'calibration_rejected', 'reason': calibration_error,
                        'message': 'Relevance calibration was rejected; returning best-available evidence.'})
    if corpus_selection is not None and corpus_selection.state == 'unresolved':
        from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE, unresolved_notice

        notices.append({
            'code': CORPUS_UNRESOLVED_CODE,
            'reason': corpus_selection.reason,
            'message': unresolved_notice(corpus_selection.reason, corpus_selection.display_name),
        })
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
        pending=[{'reference': item['memory_id'], 'excerpt': item['excerpt']}
                 for item in bundle['pending']],
        notices=notices,
    )
    return RetrievalExecution(
        request=request,
        response=response,
        query=query,
        operation_now=operation_now,
        bundle=bundle,
        selected_items=prefix.items,
        corpus_results=corpus_results,
        memory_context=memory_context,
        corpus_selection=corpus_selection,
        embedder_degradation=embedder_degradation,
        rerank_degradation=rerank_degradation,
        sealed_excluded_count=sealed_excluded_count,
        elapsed_ms=(time.perf_counter() - started) * 1000,
        stages=dict(getattr(corpus_results, 'stages', None) or {}),
    )


def execute_inspection(request: RetrievalRequest) -> RetrievalExecution:
    """Resolve one exact typed reference without models, logs, or mutation."""
    if request.mode != 'inspect':
        raise ValueError('execute_inspection requires inspect mode')
    import daecore.server as server
    from daecore import storage
    from daecore.evidence_identity import EvidenceKind, require_kind
    from daecore.memory.evidence_inspection import inspect_memory
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.storage.index_generations import index_exists

    started = time.perf_counter()
    reference = request.reference or ''
    parsed = require_kind(
        reference,
        {EvidenceKind.MEMORY, EvidenceKind.IMPORTED, EvidenceKind.CORPUS},
        operation='evidence inspection',
    )

    store = None
    owned_store = None
    index_connection = None
    try:
        if parsed.kind in {EvidenceKind.MEMORY, EvidenceKind.IMPORTED}:
            # Reuse an already-open daemon store without constructing anything.
            # If it has not been opened, use the store's explicit recovery-ro
            # mode: no key minting, schema writes, due-work sweep, or hold write.
            from daecore.server import _state

            store = _state._memory_store
            if store is None:
                try:
                    owned_store = MemoryStore(
                        server._get_config(),
                        create=False,
                        recovery_ro=True,
                    )
                except StoreNotProvisionedError:
                    owned_store = None
                store = owned_store
        else:
            # Never call `_get_searcher()` here. Its first-access path may
            # publish a placeholder and start a rebuild. Inspection opens only
            # the already-published generation through the read-only boundary.
            config = server._get_config()
            if index_exists(config.index_path):
                index_connection = storage.open_db_readonly(
                    config.index_path,
                    allow_wal=True,
                )
        payload = inspect_memory(
            reference,
            store=store,
            index_conn=index_connection,
            include_bodies=request.include_bodies,
            cursor=request.cursor,
        )
    finally:
        if index_connection is not None:
            index_connection.close()
        if owned_store is not None:
            owned_store.close()
    response = RetrievalResponse.success_inspection(request, payload)
    return RetrievalExecution(
        request=request,
        response=response,
        elapsed_ms=(time.perf_counter() - started) * 1000,
    )


def execute_retrieval(request: RetrievalRequest) -> RetrievalExecution:
    if request.mode == 'search':
        return execute_search(request)
    return execute_inspection(request)


__all__ = [
    'RetrievalExecution',
    'execute_inspection',
    'execute_retrieval',
    'execute_search',
]
