"""Recall retrieval: one fused corpus+memory pass over everything.

Collaborators that tests patch through the ``daecore.server.search`` namespace
(``attach_evidence``, ``_resolve_workspace_ids``, ``_workspace_selection_for``)
are resolved through the package at call time so
those patches keep intercepting.
"""
from __future__ import annotations

from daecore.server.search.corpus import _memory_hits_from_rows
from daecore.server.search.degradation import optional_observation

_RECALL_CORPUS_PIPELINE = 'hybrid_rerank'


class RecallCorpusResults(list):
    """Corpus evidence with the served generation and ranking health."""

    def __init__(
        self,
        rows=(),
        *,
        sealed_excluded_count: int = 0,
        rerank_degradation=None,
        served_generation: int | None = None,
        served_index_signature: str | None = None,
        calibration_binding=None,
        memory_degradation=None,
        stages=None,
    ) -> None:
        super().__init__(rows)
        self.sealed_excluded_count = max(0, int(sealed_excluded_count))
        self.rerank_degradation = rerank_degradation
        self.served_generation = served_generation
        self.served_index_signature = served_index_signature
        self.calibration_binding = calibration_binding
        self.memory_degradation = memory_degradation
        self.stages = dict(stages or {})


def _search_recall_channels(
    query_text: str,
    query_pairs,
    *,
    cwd=None,
    workspace_selector='current',
    resolved_scoping=None,
    result_type: str | None = None,
):
    """Rank both channels and read their coverage within one index snapshot.

    Canonical memory remains global. Unprojected memory is reported as absent,
    and cannot enter the ranked prefix through a second retrieval.
    """
    import daecore.server as _s
    import daecore.server.search as _pkg
    from daecore.memory.backend_errors import MemoryQueryChanged, MemoryStoreReadError
    from daecore.retrieval.channel_fusion import RerankChannel
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.retrieval.selection import ChunkSelection

    config = _s._get_config()
    searcher = _s._get_searcher()
    if result_type not in {None, 'memory', 'corpus'}:
        raise ValueError("result_type must be 'memory', 'corpus', or None")
    if result_type == 'memory':
        workspace_scope = ChunkSelection.none()
    else:
        if resolved_scoping is None:
            resolved_scoping = _pkg._resolve_workspace_ids(config, workspace_selector, cwd=cwd)
        workspace_scope = _pkg._workspace_selection_for(resolved_scoping, config)
    query_embedding = query_pairs[0][1]
    memory_unavailable = False
    for attempt in range(2):
        try:
            with searcher.read_snapshot(
                workspace_ids=resolved_scoping.workspace_ids if result_type != 'memory' else (),
                include_memory=result_type != 'corpus',
            ):
                sealed_excluded_count = (
                    ChunkSelection.corpus(state='sealed') & workspace_scope
                ).count(searcher.conn)
                channels = []
                if result_type != 'memory':
                    channels.append(RerankChannel(
                        name='corpus', selection=ChunkSelection.corpus() & workspace_scope,
                    ))
                memory_scope = ChunkSelection.memory()
                memory_backend = None
                has_memory = result_type != 'corpus' and memory_scope.exists(searcher.conn)
                if memory_unavailable:
                    memory_scope = ChunkSelection.none()
                elif has_memory:
                    try:
                        memory_backend = _s._get_memory_store().backend
                        memory_backend.has_records()
                    except Exception:
                        # Canonical-store failure removes memory eligibility before rank.
                        # The downstream channel reader reports the unavailable store.
                        memory_scope = ChunkSelection.none()
                        memory_backend = None
                        memory_unavailable = True
                if result_type != 'corpus':
                    channels.append(RerankChannel(name='memory', selection=memory_scope))
                ranked = searcher.fused_channel_search(
                    query_text, query_embedding, channels=channels,
                    query_variants=query_pairs,
                    memory_backend=memory_backend,
                )

                corpus_results = list(ranked.get('corpus', []))
                # The full channel headroom is handed to the Composer; the single shared
                # budget cut happens there, on the combined relevance order.
                corpus_results = RecallCorpusResults(
                    _pkg.attach_evidence(
                        corpus_results,
                        config,
                        pipeline=_RECALL_CORPUS_PIPELINE,
                    ),
                    sealed_excluded_count=sealed_excluded_count,
                    calibration_binding=getattr(ranked, 'calibration_binding', None),
                    memory_degradation=getattr(ranked, 'memory_degradation', None),
                    stages=getattr(ranked, 'stages', None),
                    rerank_degradation=ranked.rerank_degradation,
                    served_generation=optional_observation(searcher, 'generation'),
                    served_index_signature=optional_observation(
                        searcher,
                        'index_config_hash',
                    ),
                )

                if memory_unavailable:
                    from daecore.server.search.corpus import MEMORY_STORE_UNAVAILABLE

                    return corpus_results, MEMORY_STORE_UNAVAILABLE, {}
                if not has_memory:
                    # Nothing was projected for the memory channel to rank, so the fused
                    # pass says nothing about it. Reporting `[]` here would claim the
                    # channel ran and found nothing relevant, which is what made a fresh
                    # or isolated store look healthy while its records stayed invisible.
                    return corpus_results, None, {}
                memory_hits, memory_rank_metadata = _memory_hits_from_rows(
                    ranked.get('memory', []),
                    records=ranked.memory_records,
                )
                return corpus_results, memory_hits, memory_rank_metadata
        except (RetrievalStateChanged, MemoryQueryChanged):
            if attempt:
                raise
        except MemoryStoreReadError:
            # A canonical reader can fail after the initial store probe.
            # Retry the corpus against a fresh index snapshot with memory
            # excluded before either lane fills its candidate window.
            if attempt:
                raise
            memory_unavailable = True
