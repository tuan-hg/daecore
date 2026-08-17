"""Weak-recall eval-candidate mining from query-log telemetry.

Reads each freshly-written ``queries.jsonl`` entry, inspects retrieval
quality signals (zero results, low top score, underfilled K, ambiguous
top scores), and appends a candidate row to ``eval_candidates.jsonl``
when at least one signal fires.

Candidates are lower-trust signals — useful for self-regulation, NOT
ground truth for golden-set evaluation. Promotion to a trusted golden
set requires human review.

Path defaults to ``~/.daecore/eval_candidates.jsonl`` (override:
``DAECORE_EVAL_CANDIDATES_PATH``). Disable the entire mining path with
``DAECORE_EVAL_CANDIDATES=0``.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from daecore import envconf
from daecore.observability.rotate import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_ROLLS,
    _append_with_rotation_locked,
    read_rotated_lines,
    rotated_log_paths,
    serialized_path,
)
from daecore.observability.telemetry_seal import (
    is_sealed_line,
    open_line,
    seal_line,
    telemetry_key,
)

DEFAULT_EVAL_CANDIDATE_FILENAME: str = 'eval_candidates.jsonl'
EVAL_CANDIDATE_SCHEMA_VERSION: int = 1


def eval_candidate_path() -> Path:
    """Resolve the auto-mined weak-recall candidate JSONL path."""
    override = envconf.get('DAECORE_EVAL_CANDIDATES_PATH')
    if override:
        return Path(override).expanduser()
    from daecore.paths import home
    return home() / DEFAULT_EVAL_CANDIDATE_FILENAME


def eval_candidates_enabled() -> bool:
    """``DAECORE_EVAL_CANDIDATES=0`` disables weak-recall candidate mining."""
    return bool(envconf.get('DAECORE_EVAL_CANDIDATES'))


def maybe_append_eval_candidate(entry: dict[str, Any]) -> None:
    """Best-effort weak-recall mining.

    Writes to a candidate store, not ``golden_set.jsonl``. The signals
    are useful for self-regulation, but they do not prove which chunk
    *should* have been returned.
    """
    if not eval_candidates_enabled():
        return
    try:
        candidate = _build_eval_candidate(entry)
        if candidate is None:
            return
        key = telemetry_key()
        if key is None:
            print(
                'daecore eval candidates: dropped candidate (telemetry key '
                'unavailable; raw query text is never written in plaintext)',
                file=sys.stderr,
            )
            return
        path = eval_candidate_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with serialized_path(path):
            if _update_existing_eval_candidate(path, candidate, key):
                return
            plaintext = json.dumps(candidate, ensure_ascii=False, separators=(',', ':'))
            _append_with_rotation_locked(
                path,
                seal_line(plaintext, key) + '\n',
                max_bytes=DEFAULT_MAX_BYTES,
                max_rolls=DEFAULT_MAX_ROLLS,
            )
    except Exception as e:  # noqa: BLE001 - mining must never break recall
        print(
            f'daecore eval candidates: append failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )


def read_eval_candidates(
    *,
    state: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Read weak-recall eval candidates, newest first.

    Returns ``(entries, total_matching)``. Malformed JSONL lines are
    skipped: candidate mining must remain best-effort and never block
    recall.
    """
    path = eval_candidate_path()
    if not rotated_log_paths(path):
        return [], 0

    matched: list[dict[str, Any]] = []
    total = 0
    key = telemetry_key()
    try:
        rows = read_rotated_lines(path)
    except OSError:
        return [], 0
    for _segment, _line_number, raw in rows:
        plaintext = open_line(raw.strip(), key) if raw.strip() else None
        if plaintext is None:
            continue
        try:
            entry = json.loads(plaintext)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue
        if state is not None and entry.get('state') != state:
            continue
        total += 1
        matched.append(entry)

    matched.sort(
        key=lambda entry: str(entry.get('last_seen') or entry.get('ts') or ''),
        reverse=True,
    )
    end = offset + limit if limit is not None else len(matched)
    return matched[offset:end], total


def _build_eval_candidate(entry: dict[str, Any]) -> dict[str, Any] | None:
    query = str(entry.get('query') or '').strip()
    if len(query) < 3:
        return None
    all_chunks = entry.get('chunks') or []
    if not isinstance(all_chunks, list):
        return None
    # Candidate quality is about what the caller received. Computed-only rows
    # remain in the query log for forensic drop accounting, but they cannot
    # fill K, raise the top score, or appear as returned evidence.
    chunks = [
        chunk
        for chunk in all_chunks
        if isinstance(chunk, dict) and chunk.get('shown') != 'computed_only'
    ]

    signals = _weak_recall_signals(entry, chunks)
    if not signals:
        return None

    reasons = [signal['reason'] for signal in signals]
    normalized_query = ' '.join(query.lower().split())
    fingerprint = _candidate_fingerprint(
        tool=str(entry.get('tool') or ''),
        normalized_query=normalized_query,
        reasons=reasons,
    )
    candidate_id = f"ec-{entry.get('id', 'unknown')}-{fingerprint[:8]}"
    return {
        'schema_version': EVAL_CANDIDATE_SCHEMA_VERSION,
        'id': candidate_id,
        'state': 'candidate',
        'source': 'auto_weak_recall_signal',
        'ts': entry.get('ts'),
        'first_seen': entry.get('ts'),
        'last_seen': entry.get('ts'),
        'occurrence_count': 1,
        'query_log_id': entry.get('id'),
        'last_query_log_id': entry.get('id'),
        'query': query,
        'normalized_query': normalized_query,
        'query_hash': hashlib.sha256(normalized_query.encode('utf-8')).hexdigest()[:16],
        'tool': entry.get('tool'),
        'agent_runtime': entry.get('agent_runtime'),
        'agent_session': entry.get('agent_session'),
        'chunk_count': len(chunks),
        'max_results': entry.get('max_results'),
        'duration_ms': entry.get('duration_ms'),
        'cache_hit': bool(entry.get('cache_hit')),
        'signals': signals,
        'confidence': _candidate_confidence(reasons),
        'fingerprint': fingerprint,
        'returned_chunks': chunks[:10],
        'promotion': {
            'eligible': False,
            'reason': (
                'Auto-mined weak-recall signal. Review or corroborate before '
                'promoting into a trusted golden set.'
            ),
        },
    }


def _weak_recall_signals(entry: dict[str, Any], chunks: list[Any]) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    max_results = _safe_int(entry.get('max_results'))
    scores = [
        score for score in (_safe_float(c.get('score')) for c in chunks if isinstance(c, dict))
        if score is not None
    ]
    if not chunks:
        signals.append({'reason': 'zero_results', 'value': 0})
        return signals

    top_score = scores[0] if scores else None
    low_score_threshold = _env_float('DAECORE_EVAL_CANDIDATE_LOW_SCORE', 0.35)
    if top_score is not None and top_score < low_score_threshold:
        signals.append({
            'reason': 'low_top_score',
            'value': round(top_score, 4),
            'threshold': low_score_threshold,
        })

    underfilled_floor = _env_int('DAECORE_EVAL_CANDIDATE_UNDERFILLED_FLOOR', 3)
    if max_results is not None and max_results > 1:
        expected_floor = min(max_results, underfilled_floor)
        if len(chunks) < expected_floor:
            signals.append({
                'reason': 'underfilled_results',
                'value': len(chunks),
                'threshold': expected_floor,
                'max_results': max_results,
            })

    ambiguity_delta = _env_float('DAECORE_EVAL_CANDIDATE_AMBIGUITY_DELTA', 0.03)
    ambiguity_ceiling = _env_float('DAECORE_EVAL_CANDIDATE_AMBIGUITY_CEILING', 0.65)
    if len(scores) >= 2 and top_score is not None:
        second = scores[1]
        spread = abs(top_score - second)
        if spread <= ambiguity_delta and top_score <= ambiguity_ceiling:
            signals.append({
                'reason': 'ambiguous_top_scores',
                'value': round(spread, 4),
                'threshold': ambiguity_delta,
                'top_score': round(top_score, 4),
                'second_score': round(second, 4),
            })
    return signals


def _candidate_confidence(reasons: list[str]) -> float:
    weights = {
        'zero_results': 0.75,
        'low_top_score': 0.65,
        'underfilled_results': 0.50,
        'ambiguous_top_scores': 0.35,
    }
    return max((weights.get(reason, 0.25) for reason in reasons), default=0.25)


def _candidate_fingerprint(*, tool: str, normalized_query: str, reasons: list[str]) -> str:
    payload = json.dumps(
        {'tool': tool, 'query': normalized_query, 'reasons': sorted(set(reasons))},
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _update_existing_eval_candidate(
    path: Path,
    candidate: dict[str, Any],
    key: bytes,
) -> bool:
    """Update one matching generation while the caller holds the path lock."""
    segments = rotated_log_paths(path, newest_first=True)
    if not segments:
        return False
    for segment in segments:
        changed = False
        lines: list[str] = []
        try:
            with segment.open(encoding='utf-8') as handle:
                for raw in handle:
                    stripped = raw.rstrip('\r\n')
                    plaintext = (
                        open_line(stripped, key)
                        if is_sealed_line(stripped)
                        else None
                    )
                    if plaintext is None:
                        lines.append(stripped)
                        continue
                    try:
                        obj = json.loads(plaintext)
                    except json.JSONDecodeError:
                        lines.append(stripped)
                        continue
                    if not isinstance(obj, dict):
                        lines.append(stripped)
                        continue
                    if obj.get('fingerprint') == candidate['fingerprint']:
                        obj['occurrence_count'] = _safe_int(obj.get('occurrence_count')) or 1
                        obj['occurrence_count'] += 1
                        obj.setdefault('first_seen', obj.get('ts'))
                        obj['last_seen'] = candidate.get('ts')
                        obj['last_query_log_id'] = candidate.get('query_log_id')
                        obj['latest_returned_chunks'] = candidate.get('returned_chunks', [])[:10]
                        obj['confidence'] = max(
                            _safe_float(obj.get('confidence')) or 0.0,
                            _safe_float(candidate.get('confidence')) or 0.0,
                        )
                        existing_reasons = {
                            signal.get('reason')
                            for signal in obj.get('signals', [])
                            if isinstance(signal, dict)
                        }
                        for signal in candidate.get('signals', []):
                            if (
                                isinstance(signal, dict)
                                and signal.get('reason') not in existing_reasons
                            ):
                                obj.setdefault('signals', []).append(signal)
                        changed = True
                    lines.append(
                        seal_line(
                            json.dumps(obj, ensure_ascii=False, separators=(',', ':')),
                            key,
                        )
                    )
        except OSError:
            continue
        if not changed:
            continue
        fd, tmp_name = tempfile.mkstemp(
            prefix=f'.{segment.name}-',
            suffix='.tmp',
            dir=str(segment.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open('w', encoding='utf-8') as handle:
                for line in lines:
                    handle.write(line)
                    handle.write('\n')
            os.replace(tmp_path, segment)
        finally:
            tmp_path.unlink(missing_ok=True)
        return True
    return False


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


__all__ = [
    'DEFAULT_EVAL_CANDIDATE_FILENAME',
    'EVAL_CANDIDATE_SCHEMA_VERSION',
    'eval_candidate_path',
    'eval_candidates_enabled',
    'maybe_append_eval_candidate',
    'read_eval_candidates',
]
