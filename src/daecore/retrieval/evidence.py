"""Evidence contracts and compact rendering for retrieved result rows."""
from __future__ import annotations

import hashlib
from typing import Any


def content_hash(text: str | None) -> str:
    """Return the full SHA-256 digest for retrieved content."""
    return hashlib.sha256((text or '').encode('utf-8')).hexdigest()


def _coordinate_vector(result: dict[str, Any]) -> dict[str, Any]:
    """Build the visible evidence coordinates without inventing absent axes."""
    vector: dict[str, Any] = {}
    for name in (
        'origin',
        'origin_subtype',
        'governance',
        'corpus_state',
    ):
        value = result.get(name)
        if value is not None:
            vector[name] = value
    return vector


def served_pipeline(*, embedded: bool, reranked: bool) -> str:
    """The pipeline that ranked a reply: words alone without a query embedding, otherwise words and meaning,
    reranked when the reranker scored any of it."""
    return 'lexical_fallback' if not embedded else 'hybrid_rerank' if reranked else 'hybrid_fusion'


def evidence_for_result(
    result: dict[str, Any],
    *,
    index_signature: str | None,
    pipeline: str,
    rank: int | None = None,
) -> dict[str, Any]:
    """Build the evidence contract for one retrieval result."""
    score = result.get('score')
    evidence = {
        'chunk_id': result.get('chunk_id'),
        'source': result.get('source'),
        'source_path': result.get('source_path'),
        'section_path': result.get('section_path'),
        'content_hash': content_hash(result.get('text') or result.get('content')),
        'index_signature': index_signature,
        'retrieval_pipeline': pipeline,
        'rank': rank,
        'scores': {},
        'coordinates': _coordinate_vector(result),
    }
    if isinstance(score, int | float):
        evidence['scores']['similarity'] = round(float(score), 6)
    return evidence


def attach_evidence(
    results: list[dict[str, Any]],
    config,
    *,
    pipeline: str,
) -> list[dict[str, Any]]:
    """Return result copies carrying their evidence object."""
    output: list[dict[str, Any]] = []
    if not results:
        return output
    signature_fn = getattr(config, 'index_signature', None)
    index_signature = signature_fn() if callable(signature_fn) else None
    for index, result in enumerate(results, start=1):
        enriched = dict(result)
        enriched['evidence'] = evidence_for_result(
            enriched,
            index_signature=index_signature,
            pipeline=pipeline,
            rank=index,
        )
        output.append(enriched)
    return output


__all__ = [
    'attach_evidence',
    'content_hash',
    'evidence_for_result',
    'served_pipeline',
]
