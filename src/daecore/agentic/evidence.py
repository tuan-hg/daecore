"""Evidence contract helpers for retrieved Daecore chunks."""
from __future__ import annotations

import hashlib
from typing import Any

EVIDENCE_SCHEMA_VERSION = 1


def content_hash(text: str | None) -> str:
    """Full SHA256 for retrieved chunk content."""
    return hashlib.sha256((text or '').encode('utf-8')).hexdigest()


def evidence_for_result(
    result: dict[str, Any],
    config,
    *,
    pipeline: str,
    rank: int | None = None,
) -> dict[str, Any]:
    """Build the evidence contract for one retrieval result."""
    score = result.get('score')
    signature_fn = getattr(config, 'index_signature', None)
    index_signature = signature_fn() if callable(signature_fn) else None
    evidence = {
        'schema_version': EVIDENCE_SCHEMA_VERSION,
        'chunk_id': result.get('chunk_id'),
        'source': result.get('source'),
        'source_path': result.get('source_path') or result.get('file'),
        'section_path': result.get('section_path'),
        'content_hash': content_hash(result.get('text') or result.get('content')),
        'index_signature': index_signature,
        'retrieval_pipeline': pipeline,
        'rank': rank,
        'scores': {},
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
    """Return copies of results with an ``evidence`` object attached."""
    out: list[dict[str, Any]] = []
    for idx, result in enumerate(results, start=1):
        enriched = dict(result)
        enriched['evidence'] = evidence_for_result(
            enriched,
            config,
            pipeline=pipeline,
            rank=idx,
        )
        out.append(enriched)
    return out


def format_evidence_line(result: dict[str, Any]) -> str:
    """Compact evidence line suitable for MCP markdown responses."""
    evidence = result.get('evidence') or {}
    if not evidence:
        return ''
    score = evidence.get('scores', {}).get('similarity')
    score_part = f" score={score}" if score is not None else ''
    chunk = evidence.get('chunk_id') or '?'
    src = evidence.get('source_path') or '?'
    digest = (evidence.get('content_hash') or '')[:12] or '?'
    pipeline = evidence.get('retrieval_pipeline') or '?'
    return (
        f"evidence: chunk_id={chunk} source_path={src} "
        f"hash={digest} pipeline={pipeline}{score_part}"
    )
