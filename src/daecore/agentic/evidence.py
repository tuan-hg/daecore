"""Evidence contract helpers for retrieved Daecore chunks."""
from __future__ import annotations

import hashlib
import math
from typing import Any

EVIDENCE_SCHEMA_VERSION = 2


def content_hash(text: str | None) -> str:
    """Full SHA256 for retrieved chunk content."""
    return hashlib.sha256((text or '').encode('utf-8')).hexdigest()


def _epistemic_class(result: dict[str, Any]) -> str | None:
    """The provenance epistemic class for a result. `_to_result` resolves it
    onto the row — memory-class rows carry the fine-grained stored class, corpus
    rows the authority-bridge value — so prefer that. Fall back to the authority
    bridge for synthetic rows that did not pass through `_to_result`: an
    unstamped CORPUS row is canonical (None -> canonical), unstamped memory
    stays null. Emitting the bridged value for a corpus row is bridge output,
    not fabrication — the same class the ranker scored the row under."""
    resolved = result.get('epistemic_class')
    if resolved:
        return resolved
    from daecore.memory.coordinates import epistemic_class_for_authority
    authority = result.get('authority')
    if authority:
        return epistemic_class_for_authority(authority)
    memory_class = result.get('memory_class') or 'corpus'
    if memory_class == 'corpus':
        return epistemic_class_for_authority(None)
    return None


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
    agent weighs: content types, top facet posteriors, provenance
    (epistemic_class + authority), lifecycle, zone, validity interval.
    Null-safe: an absent axis is omitted, never fabricated. `superseded_by` is
    intentionally absent in V1 — the supersession edge is not projected onto
    retrieval rows; a `superseded` lifecycle is the available terminal signal,
    and the predecessor chain surfaces via `include_superseded`/`as_of`."""
    vec: dict[str, Any] = {}
    content_types = result.get('content_types')
    if content_types:
        vec['content_types'] = list(content_types)
    posteriors = _top_posteriors(result.get('facet_posteriors'))
    if posteriors:
        vec['facet_posteriors'] = posteriors
    epistemic = _epistemic_class(result)
    if epistemic:
        vec['epistemic_class'] = epistemic
    authority = result.get('authority')
    if authority:
        vec['authority'] = authority
    lifecycle = result.get('lifecycle_state')
    if lifecycle:
        vec['lifecycle'] = lifecycle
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
    types = coords.get('content_types')
    if types:
        parts.append(f"types={','.join(str(t) for t in types)}")
    posteriors = coords.get('facet_posteriors')
    if posteriors:
        parts.append(f"facet={','.join(f'{k}:{v}' for k, v in posteriors.items())}")
    epistemic = coords.get('epistemic_class')
    if epistemic:
        parts.append(f"epistemic={epistemic}")
    lifecycle = coords.get('lifecycle')
    if lifecycle:
        parts.append(f"lifecycle={lifecycle}")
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
