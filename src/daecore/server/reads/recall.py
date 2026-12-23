"""Rank corpus and memory in one snapshot and retain its canonical records."""
from __future__ import annotations

from daecore.retrieval.evidence import attach_evidence, served_pipeline
from daecore.server import search_upkeep
from daecore.server.lifecycle import get_context
from daecore.server.reads.degradation import optional_observation
from daecore.server.scoping import resolve_workspace_selection


class RecallCorpusResults(list):
    """Corpus evidence with the served generation and ranking health."""

    def __init__(
        self,
        rows=(),
        *,
        rerank_degradation=None,
        ranking_read=None,
        served_generation: int | None = None,
        served_index_signature: str | None = None,
        calibration_binding=None,
        memory_degradation=None,
        index_building=False,
        stages=None,
    ) -> None:
        super().__init__(rows)
        self.rerank_degradation = rerank_degradation
        self.ranking_read = ranking_read
        self.served_generation = served_generation
        self.served_index_signature = served_index_signature
        self.calibration_binding = calibration_binding
        self.memory_degradation = memory_degradation
        self.index_building = index_building
        self.stages = dict(stages or {})


def search_channels(
    query_text: str,
    query_pairs,
    *,
    cwd=None,
    workspace_selector='current',
    resolved_scoping=None,
    corpus: bool = True,
    memory_prefixes: tuple[str, ...] = ('mem_', 'imp_'),
    period=None,
):
    """Rank both channels and read their coverage within one index snapshot.

    Canonical memory remains global. Unprojected memory is reported as absent,
    and cannot enter the ranked prefix through a second retrieval. A ``period``
    selection keeps both channels to evidence dated inside it, after coverage
    is read, so an empty period is an empty ranking, never absent memory.
    """


    import time

    from daecore.memory.canonical.errors import MemoryQueryChanged, MemoryStoreReadError
    from daecore.request_deadline import current_deadline
    from daecore.retrieval.channel_fusion import RerankChannel
    from daecore.retrieval.searcher import RetrievalDataChanged, RetrievalStateChanged
    from daecore.retrieval.selection import ChunkSelection
    from daecore.storage.index import file_ledger

    config = get_context().config()
    if not corpus:
        workspace_scope = ChunkSelection.none()
    else:
        if resolved_scoping is None:
            resolved_scoping = resolve_workspace_selection(workspace_selector, cwd=cwd)
        workspace_scope = resolved_scoping.predicate()
    query_embedding = query_pairs[0][1]
    memory_unavailable = False
    request = current_deadline()
    state_retried = False
    while True:
        try:
            searcher = get_context().query_searcher()
            if searcher is None:
                raise FileNotFoundError('the search index has not been built')
            # Recall reads the whole question or refuses it before any search work.
            searcher.reranker.check_query(query_text)
            with searcher.read_snapshot(
                workspace_ids=resolved_scoping.workspace_ids if corpus else (),
                include_memory=bool(memory_prefixes),
            ):
                def dated(selection):
                    return selection if period is None else selection & period

                channels = []
                if corpus:
                    channels.append(RerankChannel(
                        name='corpus', selection=dated(ChunkSelection.corpus() & workspace_scope),
                    ))
                memory_database = None
                # Whether any memory is projected at all; a kind with no records
                # is an empty channel, not unprojected memory.
                has_memory = bool(memory_prefixes) and ChunkSelection.memory().exists(searcher.conn)
                if has_memory and not memory_unavailable:
                    try:
                        memory_database = get_context().memory_store().database
                        memory_database.has_records()
                    except Exception:  # noqa: BLE001 - the channel reader reports the unavailable store
                        # Canonical-store failure removes memory eligibility before rank.
                        # The downstream channel reader reports the unavailable store.
                        memory_database = None
                        memory_unavailable = True
                if memory_prefixes:
                    # The requested kinds, unless the canonical store cannot be read.
                    kinds = ChunkSelection.none() if memory_unavailable else ChunkSelection.memory(memory_prefixes)
                    channels.append(RerankChannel(name='memory', selection=dated(kinds)))
                if period is None:
                    search_upkeep.searched(get_context(), channels, with_memory=memory_database is not None)
                ranked = searcher.fused_channel_search(
                    query_text, query_embedding, channels=channels,
                    query_variants=query_pairs,
                    memory_database=memory_database,
                )

                corpus_results = list(ranked.get('corpus', []))
                # Each passage names the pipeline the reply's ranking names: reranked when any row was.
                reranked = any(row.get('fused_rank') is not None
                               for row in (*corpus_results, *ranked.get('memory', [])))
                # The full channel headroom is handed to the Composer; the single shared
                # budget cut happens there, on the combined relevance order.
                corpus_results = RecallCorpusResults(
                    attach_evidence(
                        corpus_results,
                        config,
                        pipeline=served_pipeline(embedded=query_embedding is not None, reranked=reranked),
                    ),
                    calibration_binding=getattr(ranked, 'calibration_binding', None),
                    memory_degradation=getattr(ranked, 'memory_degradation', None),
                    index_building=corpus and file_ledger.initial_indexing(searcher.conn, resolved_scoping.workspace_ids),
                    stages=getattr(ranked, 'stages', None),
                    rerank_degradation=ranked.rerank_degradation,
                    ranking_read=getattr(ranked, 'ranking_read', None),
                    served_generation=optional_observation(searcher, 'generation'),
                    served_index_signature=optional_observation(
                        searcher,
                        'index_config_hash',
                    ),
                )

                if memory_unavailable:
                    return corpus_results, MEMORY_STORE_UNAVAILABLE, {}
                if not has_memory:
                    # Nothing was projected for the memory channel to rank, so the fused
                    # pass says nothing about it. Reporting `[]` here would claim the
                    # channel ran and found nothing relevant, which is what made a fresh
                    # or isolated store look healthy while its records stayed invisible.
                    return corpus_results, None, {}
                memory_hits, memory_rank_metadata = _memory_hits_from_rows(
                    ranked.get('memory', []),
                    records=ranked.memory_observations,
                )
                return corpus_results, memory_hits, memory_rank_metadata
        except (RetrievalStateChanged, MemoryQueryChanged) as exc:
            # Saved memory or withdrawn evidence changing under the snapshot is
            # read again within the caller's original deadline, as exact reads
            # are; any other state change, such as a reloading reader, once.
            if request is not None and isinstance(exc, (MemoryQueryChanged, RetrievalDataChanged)):
                request.check()
                time.sleep(request.wait_seconds(0.01))
                request.check()
            elif state_retried:
                raise
            else:
                state_retried = True
        except MemoryStoreReadError:
            # A canonical reader can fail after the initial store probe.
            # Retry the corpus against a fresh index snapshot with memory
            # excluded before either lane fills its candidate window.
            if memory_unavailable:
                raise
            memory_unavailable = True


class _MemoryStoreUnavailable:
    """Sentinel: memory rows were RANKED but the store could not be opened.

    Distinct from ``None`` (nothing projected for the memory channel to rank)
    on purpose: the two used to share ``None``, so a transient store fault was
    reported to the caller as ``no_memory_index_rows`` with a false instruction
    to refresh the index.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover — debugging aid only
        return '<MEMORY_STORE_UNAVAILABLE>'


MEMORY_STORE_UNAVAILABLE = _MemoryStoreUnavailable()


def _memory_hits_from_rows(rows: list[dict], *, records: dict):
    """Present ranked records retained by the canonical query snapshot.

    Hydration cannot discover new identities, change text, or query live state
    after ranking. A missing record is an internal invariant failure.
    """
    from daecore.memory.search import MemorySearchHit

    hits = []
    rank_metadata = {}
    for row in rows:
        memory_id = row['memory_id']
        observation = records[memory_id]
        score = float(row['score'])
        rank_metadata[memory_id] = {
            key: row[key] for key in (
                'fused_rank', 'hybrid_rank', 'rerank_score', 'search_text_id',
                'provenance', 'provenance_count', 'also_in', 'score_kind',
            ) if key in row
        }
        hits.append(MemorySearchHit(record=observation.record, memory_revision=observation.memory_revision,
                                    score=score, reasons=[f'hybrid={score:.4f}'], read_facts=row.get('memory_facts')))
    return hits, rank_metadata
