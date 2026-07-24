"""Evidence contract helpers for retrieved Daecore chunks."""
from __future__ import annotations

import hashlib
import math
from typing import Any

EVIDENCE_SCHEMA_VERSION = 3


def content_hash(text: str | None) -> str:
    """Full SHA256 for retrieved chunk content."""
    return hashlib.sha256((text or '').encode('utf-8')).hexdigest()


def _top_posteriors(posteriors: Any, limit: int = 3) -> dict[str, float] | None:
    """The strongest few facet posteriors, rounded — a compact epistemic
    summary for the agent to weigh, not the full distribution."""
    if not isinstance(posteriors, dict) or not posteriors:
        return None
    ranked = sorted(
        # decode_posteriors goes through json.loads, which accepts Infinity/NaN;
        # a corrupt stored posterior must not sort to the top and render as
        # `facet=x:inf` (non-strict JSON). Mirror the ranker's finite guard.
        ((k, v) for k, v in posteriors.items()
         if isinstance(v, int | float) and math.isfinite(v)),
        key=lambda kv: kv[1],
        reverse=True,
    )
    top = {k: round(float(v), 4) for k, v in ranked[:limit]}
    return top or None


def _coordinate_vector(result: dict[str, Any]) -> dict[str, Any]:
    """The visible ontological coordinates for one result — the evidence an
    agent weighs: content types, top facet posteriors, origin attribution,
    working-set state, zone, and validity interval. Null-safe: an absent axis is
    omitted, never fabricated."""
    vec: dict[str, Any] = {}
    content_types = result.get('content_types')
    if content_types:
        vec['content_types'] = list(content_types)
    posteriors = _top_posteriors(result.get('facet_posteriors'))
    if posteriors:
        vec['facet_posteriors'] = posteriors
    for name in (
        'origin', 'origin_subtype', 'standing', 'governance',
        'corpus_state', 'attention',
    ):
        value = result.get(name)
        if value is not None:
            vec[name] = value
    zone = result.get('zone')
    if zone:
        vec['zone'] = zone
    valid_at = result.get('valid_at')
    invalid_at = result.get('invalid_at')
    if valid_at or invalid_at:
        vec['valid_interval'] = {'valid_at': valid_at, 'invalid_at': invalid_at}
    return vec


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


def _format_coordinates(coords: dict[str, Any]) -> str:
    """Compact one-line rendering of the coordinate vector — the axes an agent
    reads to weigh a result. Only present axes render; empty -> ''."""
    if not coords:
        return ''
    parts: list[str] = []
    content_types = coords.get('content_types')
    if content_types:
        parts.append(
            f"content_types={','.join(str(value) for value in content_types)}"
        )
    posteriors = coords.get('facet_posteriors')
    if posteriors:
        parts.append(f"facet={','.join(f'{k}:{v}' for k, v in posteriors.items())}")
    origin = coords.get('origin')
    if origin:
        subtype = coords.get('origin_subtype')
        parts.append(f"origin={origin}{'.' + str(subtype) if subtype else ''}")
    standing = coords.get('standing')
    if standing:
        parts.append(f"standing={standing}")
    attention = coords.get('attention')
    if attention:
        parts.append(f"attention={attention}")
    corpus_state = coords.get('corpus_state')
    if corpus_state:
        parts.append(f"corpus_state={corpus_state}")
    zone = coords.get('zone')
    if zone:
        parts.append(f"zone={zone}")
    interval = coords.get('valid_interval') or {}
    if interval.get('valid_at') or interval.get('invalid_at'):
        parts.append(
            f"valid=[{interval.get('valid_at') or ''}..{interval.get('invalid_at') or ''}]"
        )
    return (' ' + ' '.join(parts)) if parts else ''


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
    coord_part = _format_coordinates(evidence.get('coordinates') or {})
    return (
        f"evidence: chunk_id={chunk} source_path={src} "
        f"hash={digest} pipeline={pipeline}{score_part}{coord_part}"
    )
