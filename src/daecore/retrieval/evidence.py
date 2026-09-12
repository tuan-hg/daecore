"""Evidence contracts and compact rendering for retrieved result rows."""
from __future__ import annotations

import hashlib
import math
from typing import Any

EVIDENCE_SCHEMA_VERSION = 3


def content_hash(text: str | None) -> str:
    """Return the full SHA-256 digest for retrieved content."""
    return hashlib.sha256((text or '').encode('utf-8')).hexdigest()


def _top_posteriors(posteriors: Any, limit: int = 3) -> dict[str, float] | None:
    """Return the strongest finite facet posteriors for compact evidence."""
    if not isinstance(posteriors, dict) or not posteriors:
        return None
    ranked = sorted(
        (
            (key, value)
            for key, value in posteriors.items()
            if isinstance(value, int | float) and math.isfinite(value)
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    top = {key: round(float(value), 4) for key, value in ranked[:limit]}
    return top or None


def _coordinate_vector(result: dict[str, Any]) -> dict[str, Any]:
    """Build the visible evidence coordinates without inventing absent axes."""
    vector: dict[str, Any] = {}
    content_types = result.get('content_types')
    if content_types:
        vector['content_types'] = list(content_types)
    posteriors = _top_posteriors(result.get('facet_posteriors'))
    if posteriors:
        vector['facet_posteriors'] = posteriors
    for name in (
        'origin',
        'origin_subtype',
        'governance',
        'corpus_state',
        'attention',
    ):
        value = result.get(name)
        if value is not None:
            vector[name] = value
    zone = result.get('zone')
    if zone:
        vector['zone'] = zone
    valid_at = result.get('valid_at')
    invalid_at = result.get('invalid_at')
    if valid_at or invalid_at:
        vector['valid_interval'] = {
            'valid_at': valid_at,
            'invalid_at': invalid_at,
        }
    return vector


def evidence_for_result(
    result: dict[str, Any],
    *,
    index_signature: str | None,
    pipeline: str,
    rank: int | None = None,
) -> dict[str, Any]:
    """Build the versioned evidence contract for one retrieval result."""
    score = result.get('score')
    evidence = {
        'schema_version': EVIDENCE_SCHEMA_VERSION,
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
    """Return result copies carrying their versioned evidence object."""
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


def _format_coordinates(coordinates: dict[str, Any]) -> str:
    if not coordinates:
        return ''
    parts: list[str] = []
    content_types = coordinates.get('content_types')
    if content_types:
        parts.append(
            f"content_types={','.join(str(value) for value in content_types)}"
        )
    posteriors = coordinates.get('facet_posteriors')
    if posteriors:
        parts.append(
            f"facet={','.join(f'{key}:{value}' for key, value in posteriors.items())}"
        )
    origin = coordinates.get('origin')
    if origin:
        subtype = coordinates.get('origin_subtype')
        parts.append(f"origin={origin}{'.' + str(subtype) if subtype else ''}")
    for name in ('attention', 'corpus_state', 'zone'):
        value = coordinates.get(name)
        if value:
            parts.append(f'{name}={value}')
    interval = coordinates.get('valid_interval') or {}
    if interval.get('valid_at') or interval.get('invalid_at'):
        parts.append(
            f"valid=[{interval.get('valid_at') or ''}.."
            f"{interval.get('invalid_at') or ''}]"
        )
    return (' ' + ' '.join(parts)) if parts else ''


def format_evidence_line(result: dict[str, Any]) -> str:
    """Render one compact evidence line for an MCP response."""
    evidence = result.get('evidence') or {}
    if not evidence:
        return ''
    score = evidence.get('scores', {}).get('similarity')
    score_part = f' score={score}' if score is not None else ''
    chunk = evidence.get('chunk_id') or '?'
    source = evidence.get('source_path') or '?'
    digest = (evidence.get('content_hash') or '')[:12] or '?'
    pipeline = evidence.get('retrieval_pipeline') or '?'
    coordinates = _format_coordinates(evidence.get('coordinates') or {})
    return (
        f'evidence: chunk_id={chunk} source_path={source} '
        f'hash={digest} pipeline={pipeline}{score_part}{coordinates}'
    )


__all__ = [
    'EVIDENCE_SCHEMA_VERSION',
    'attach_evidence',
    'content_hash',
    'evidence_for_result',
    'format_evidence_line',
]
