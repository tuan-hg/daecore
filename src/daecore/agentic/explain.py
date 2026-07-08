"""Agent-facing retrieval explanation reports."""
from __future__ import annotations

from typing import Any

from daecore.agentic.evidence import EVIDENCE_SCHEMA_VERSION, attach_evidence
from daecore.retrieval import query_variant_pairs


def explain_query(
    config,
    query: str,
    *,
    source: str | None = None,
    top_k: int = 5,
    threshold: float = 0.30,
    pipeline: str = 'hybrid',
) -> dict[str, Any]:
    """Run a retrieval query and return structured provenance."""
    from daecore import storage
    from daecore.retrieval.indexer import _index_is_stale, make_embedder, query_path_providers
    from daecore.retrieval.searcher import SemanticSearcher
    from daecore.storage.index_generations import index_exists

    query = ' '.join((query or '').split())
    if not query:
        raise ValueError('query must be non-empty')
    if pipeline not in ('dense', 'hybrid'):
        raise ValueError("pipeline must be 'dense' or 'hybrid'")

    report: dict[str, Any] = {
        # Shares the evidence schema version deliberately: the report's per-result
        # provenance is emitted at this version, so a bump here signals the
        # result payload shape changed even when the envelope keys did not.
        'schema_version': EVIDENCE_SCHEMA_VERSION,
        'query': query,
        'source': source,
        'pipeline': pipeline,
        'top_k': top_k,
        'threshold': threshold,
        'index_path': str(config.index_path),
        'index_exists': index_exists(config.index_path),
        'index_stale': False,
        'index_signature': config.index_signature(),
        'results': [],
    }
    if not report['index_exists']:
        report['error'] = 'index_missing'
        return report

    report['index_stale'] = _index_is_stale(config)
    try:
        searcher = SemanticSearcher(
            str(config.index_path),
            embedder_model=config.embedder_model,
            reranker_model=config.reranker_model,
        )
    except (storage.SchemaMismatchError, storage.EmbedderMismatchError) as e:
        report['error'] = 'index_schema_mismatch'
        report['detail'] = str(e)
        return report
    try:
        model = make_embedder(
            providers=query_path_providers(),
            model_id=config.embedder_model,
        )
        q_emb = list(model.embed([storage.EMBED_QUERY_PREFIX + query]))[0]
        if pipeline == 'dense':
            results = searcher.search(
                q_emb,
                source_filter=source,
                threshold=threshold,
                max_results=top_k,
            )
            evidence_pipeline = 'dense'
        else:
            results = searcher.hybrid_search(
                query,
                q_emb,
                source_filter=source,
                top_k=top_k,
                top_n=max(top_k * 4, 20),
                dense_threshold=threshold,
                fusion=config.fusion.mode,
                alpha=config.fusion.alpha,
                query_variants=query_variant_pairs(model, query, q_emb),
            )
            evidence_pipeline = 'hybrid_rerank'
        report['results'] = attach_evidence(
            results,
            config,
            pipeline=evidence_pipeline,
        )
        return report
    finally:
        searcher.close()
