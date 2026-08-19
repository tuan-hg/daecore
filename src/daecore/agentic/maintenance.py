"""Agent-facing Daecore maintenance reports and safe generated artifacts."""
from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from daecore.observability.rotate import append_with_rotation as _rotate_append
from daecore.retrieval import matches_substring_for

MAINTENANCE_SCHEMA_VERSION = 1


def _read_index_summary(config) -> dict[str, Any]:
    from daecore import storage
    from daecore.storage.index_generations import index_exists

    summary: dict[str, Any] = {
        'exists': index_exists(config.index_path),
        'chunk_count': 0,
        'indexed_at': None,
        'embedder_model': None,
        'schema_version': None,
        'source_counts': {},
    }
    if not summary['exists']:
        return summary
    from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
    from daecore.storage.index_key import IndexKeyUnavailable
    try:
        conn = storage.open_db(str(config.index_path))
    except (IndexKeyUnavailable, KeystoreUnavailableError) as exc:
        # Environmental key failure, not index state: report a degraded
        # summary instead of failing the whole maintenance/report command.
        summary['unavailable'] = f'{type(exc).__name__}: {exc}'
        return summary
    try:
        summary['chunk_count'] = storage.get_chunk_count(conn)
        summary['indexed_at'] = storage.get_meta(conn, 'indexed_at')
        summary['embedder_model'] = storage.get_meta(conn, 'embedder_model')
        summary['schema_version'] = storage.get_meta(conn, 'schema_version')
        rows = conn.execute(
            "SELECT source, COUNT(*) AS n FROM chunks GROUP BY source ORDER BY source"
        ).fetchall()
        summary['source_counts'] = {r['source']: int(r['n']) for r in rows}
    finally:
        conn.close()
    return summary


def _query_log_summary(limit: int = 500) -> dict[str, Any]:
    from daecore.observability import query_log

    entries, total = query_log.read_entries(limit=limit, offset=0)
    tools = Counter(e.get('tool') or '?' for e in entries)
    recalled_sources: Counter[str] = Counter()
    candidate_entries: list[dict[str, Any]] = []
    for entry in entries:
        raw_chunks = entry.get('chunks')
        chunks = [
            chunk
            for chunk in (raw_chunks if isinstance(raw_chunks, list) else [])
            if isinstance(chunk, dict)
            and chunk.get('shown') != 'computed_only'
        ]
        for chunk in chunks:
            source = chunk.get('source')
            if source:
                recalled_sources[source] += 1
        if entry.get('query') and chunks:
            first = chunks[0]
            candidate_entries.append({
                'question': entry.get('query'),
                'source_file': first.get('source_path'),
                'heading_path': first.get('section_path'),
                'matches_substring': matches_substring_for(first.get('text')),
                'source': first.get('source'),
            })
    return {
        'path': str(query_log.log_path()),
        'total_entries': total,
        'sampled_entries': len(entries),
        'tools': dict(tools),
        'recalled_sources': dict(recalled_sources),
        'candidate_entries': candidate_entries[:50],
    }


def _memory_summary(config) -> dict[str, Any]:
    """Derived tier/attention composition of the store.

    Both axes are computed from each record's materialized lifecycle
    deadlines at the current clock. There is no decay preview: attention is
    derived, so nothing sweeps it and nothing is pending.
    """
    from daecore.memory import Attention
    from daecore.memory.store import MemoryStore

    store = MemoryStore(config)
    records = store.list_records(include_inactive=True)
    now = datetime.now(UTC)
    by_tier: Counter[str] = Counter(
        tier.value
        for record in records
        if (tier := record.effective_tier(now)) is not None
    )
    by_attention: Counter[str] = Counter(
        attention.value
        for record in records
        if (attention := record.attention_state(now)) is not None
    )
    return {
        'path': str(store.memory_dir),
        'record_count': len(records),
        'by_tier': dict(by_tier),
        'by_attention': dict(by_attention),
        'current_record_count': sum(record.is_current for record in records),
        'active_record_count': sum(
            record.is_current
            and record.attention_state(now) is Attention.ACTIVE
            for record in records
        ),
    }


def _parse_iso_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None


def _candidate_reasons(candidate: dict[str, Any]) -> set[str]:
    reasons: set[str] = set()
    for signal in candidate.get('signals') or []:
        if isinstance(signal, dict) and signal.get('reason'):
            reasons.add(str(signal['reason']))
    return reasons


def _candidate_confidence(candidate: dict[str, Any]) -> float:
    try:
        return float(candidate.get('confidence') or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _candidate_hygiene_summary(
    *,
    stale_days: int = 30,
    min_keep_confidence: float = 0.5,
    limit: int = 5000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from daecore.observability import query_log

    candidates, total = query_log.read_eval_candidates(limit=limit)
    by_state: Counter[str] = Counter()
    by_reason: Counter[str] = Counter()
    by_tool: Counter[str] = Counter()
    by_fingerprint: dict[str, list[dict[str, Any]]] = {}
    now = datetime.now(UTC)
    stale_cutoff = now - timedelta(days=stale_days)

    duplicate_ids: list[str] = []
    expire_ids: list[str] = []
    keep_repeated_ids: list[str] = []
    noisy_low_signal_ids: list[str] = []

    for candidate in candidates:
        state = str(candidate.get('state') or 'unknown')
        by_state[state] += 1
        by_tool[str(candidate.get('tool') or 'unknown')] += 1
        for reason in _candidate_reasons(candidate):
            by_reason[reason] += 1
        fingerprint = str(candidate.get('fingerprint') or candidate.get('id') or '')
        if fingerprint:
            by_fingerprint.setdefault(fingerprint, []).append(candidate)

    for group in by_fingerprint.values():
        if len(group) <= 1:
            continue
        ranked = sorted(group, key=lambda c: str(c.get('last_seen') or c.get('ts') or ''), reverse=True)
        duplicate_ids.extend(str(c.get('id')) for c in ranked[1:] if c.get('id'))

    for candidate in candidates:
        if candidate.get('state') != 'candidate':
            continue
        candidate_id = str(candidate.get('id') or '')
        if not candidate_id or candidate_id in duplicate_ids:
            continue
        reasons = _candidate_reasons(candidate)
        confidence = _candidate_confidence(candidate)
        occurrence_count = int(candidate.get('occurrence_count') or 1)
        last_seen = _parse_iso_ts(candidate.get('last_seen') or candidate.get('ts'))

        if reasons == {'ambiguous_top_scores'} and confidence <= 0.35:
            noisy_low_signal_ids.append(candidate_id)
        if occurrence_count >= 2 and confidence >= min_keep_confidence:
            keep_repeated_ids.append(candidate_id)
            continue
        if last_seen is not None and last_seen < stale_cutoff and confidence < min_keep_confidence:
            expire_ids.append(candidate_id)

    summary = {
        'path': str(query_log.eval_candidate_path()),
        'total_entries': total,
        'sampled_entries': len(candidates),
        'by_state': dict(by_state),
        'by_reason': dict(by_reason),
        'by_tool': dict(by_tool),
        'duplicate_count': len(duplicate_ids),
        'stale_low_confidence_count': len(expire_ids),
        'noisy_low_signal_count': len(noisy_low_signal_ids),
        'high_confidence_repeated_count': len(keep_repeated_ids),
        'policy': {
            'stale_days': stale_days,
            'min_keep_confidence': min_keep_confidence,
            'limit': limit,
            'promotion': 'manual_or_future_thresholded_only',
        },
        'planned_actions': {
            'mark_duplicate_count': len(duplicate_ids),
            'expire_count': len(expire_ids),
            'keep_repeated_count': len(keep_repeated_ids),
        },
        'sample_planned_ids': {
            'mark_duplicate': duplicate_ids[:20],
            'expire': expire_ids[:20],
            'keep_repeated': keep_repeated_ids[:20],
        },
    }
    plan = {
        'path': str(query_log.eval_candidate_path()),
        'mark_duplicate': duplicate_ids,
        'expire': expire_ids,
        'keep_repeated': keep_repeated_ids,
    }
    return summary, plan


def maintenance_report(
    config,
    *,
    query_limit: int = 500,
    candidate_stale_days: int = 30,
    candidate_min_keep_confidence: float = 0.5,
    candidate_hygiene_limit: int = 5000,
) -> dict[str, Any]:
    """Build the report-only agentic maintenance snapshot."""
    from daecore.retrieval.indexer import _index_is_stale
    from daecore.retrieval.workspace_resolution import configured_source_entries

    index = _read_index_summary(config)
    queries = _query_log_summary(limit=query_limit)
    memory = _memory_summary(config)
    eval_candidates, eval_candidate_plan = _candidate_hygiene_summary(
        stale_days=candidate_stale_days,
        min_keep_confidence=candidate_min_keep_confidence,
        limit=candidate_hygiene_limit,
    )
    golden_path = config.repo_root / 'eval' / 'golden_set.jsonl'
    candidate_path = config.repo_root / 'eval' / 'golden_set.candidates.jsonl'
    source_entries = configured_source_entries(config)
    source_names = [entry.source.name for entry in source_entries]
    indexed_sources = set(index['source_counts'])

    issues: list[dict[str, str]] = []
    if not index['exists']:
        issues.append({
            'severity': 'error',
            'code': 'index_missing',
            'message': f'No index exists at {config.index_path}.',
            'action': 'Run daecore refresh before relying on recall.',
        })
    elif _index_is_stale(config):
        issues.append({
            'severity': 'warning',
            'code': 'index_stale',
            'message': 'Sources or config changed after the last index build.',
            'action': 'Run daecore refresh, then rerun daecore memory maintain.',
        })
    if index['exists'] and index['chunk_count'] == 0:
        issues.append({
            'severity': 'error',
            'code': 'zero_chunks',
            'message': 'The index exists but contains zero chunks.',
            'action': 'Inspect the workspace stanza source paths and globs in '
                      '~/.daecore/daecore.toml.',
        })
    for entry in source_entries:
        source = entry.source.name
        if index['exists'] and source not in indexed_sources:
            issues.append({
                'severity': 'warning',
                'code': 'source_not_indexed',
                'message': (
                    f'Source {source!r} in workspace '
                    f'{entry.workspace_name!r} has no indexed chunks.'
                ),
                'action': 'Check source path, parser, glob, and exclude_globs.',
            })
    if not golden_path.exists():
        issues.append({
            'severity': 'warning',
            'code': 'golden_set_missing',
            'message': f'No golden set found at {golden_path}.',
            'action': 'Use daecore memory maintain --apply-safe to create candidates.',
        })
    if queries['total_entries'] == 0:
        issues.append({
            'severity': 'info',
            'code': 'no_query_log',
            'message': 'No local query log entries are available for usage-driven maintenance.',
            'action': 'Use Daecore normally, or keep DAECORE_QUERY_LOG enabled for Console/maintenance signals.',
        })

    recommendations = [
        'Default to report-only maintenance in agents; inspect proposed artifacts before adopting them.',
        'Promote high-signal query/result pairs into the golden set before tuning retrieval knobs.',
        'Treat stale-index and zero-chunk findings as blockers for benchmark or launch claims.',
    ]
    return {
        'schema_version': MAINTENANCE_SCHEMA_VERSION,
        'generated_at': datetime.now(UTC).isoformat().replace('+00:00', 'Z'),
        'repo_root': str(config.repo_root),
        'config_path': str(config.config_path) if config.config_path else None,
        'index': index,
        'configured_sources': source_names,
        'query_log': {
            k: v for k, v in queries.items()
            if k != 'candidate_entries'
        },
        'generated_memory': memory,
        'eval_candidates': eval_candidates,
        'golden_set': {
            'path': str(golden_path),
            'exists': golden_path.exists(),
            'candidate_path': str(candidate_path),
            'candidate_count_available': len(queries['candidate_entries']),
        },
        'issues': issues,
        'recommendations': recommendations,
        '_candidate_entries': queries['candidate_entries'],
        '_eval_candidate_hygiene_plan': eval_candidate_plan,
    }


def _apply_eval_candidate_hygiene(plan: dict[str, Any]) -> dict[str, Any]:
    from daecore.observability.rotate import serialized_path
    from daecore.observability.telemetry_seal import (
        is_sealed_line,
        open_line,
        seal_line,
        telemetry_key,
    )

    path = Path(plan.get('path') or '')
    if not path.exists():
        return {'path': str(path), 'updated': 0, 'marked_duplicate': 0, 'expired': 0}

    duplicate_ids = set(plan.get('mark_duplicate') or [])
    expire_ids = set(plan.get('expire') or [])
    if not duplicate_ids and not expire_ids:
        return {'path': str(path), 'updated': 0, 'marked_duplicate': 0, 'expired': 0}
    key = telemetry_key()
    if key is None:
        return {
            'path': str(path),
            'updated': 0,
            'marked_duplicate': 0,
            'expired': 0,
            'error': 'telemetry key unavailable',
        }

    marked_duplicate = 0
    expired = 0
    updated = 0
    now = datetime.now(UTC).isoformat().replace('+00:00', 'Z')
    lines: list[str] = []
    try:
        with serialized_path(path):
            with path.open(encoding='utf-8') as f:
                for raw in f:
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
                        row = json.loads(plaintext)
                    except json.JSONDecodeError:
                        lines.append(stripped)
                        continue
                    row_id = row.get('id')
                    if row_id in duplicate_ids and row.get('state') == 'candidate':
                        row['state'] = 'duplicate'
                        row['hygiene'] = {
                            'marked_at': now,
                            'reason': 'duplicate_fingerprint',
                        }
                        marked_duplicate += 1
                        updated += 1
                    elif row_id in expire_ids and row.get('state') == 'candidate':
                        row['state'] = 'expired'
                        row['hygiene'] = {
                            'marked_at': now,
                            'reason': 'stale_low_confidence',
                        }
                        expired += 1
                        updated += 1
                    lines.append(
                        seal_line(
                            json.dumps(row, ensure_ascii=False, separators=(',', ':')),
                            key,
                        )
                    )
            tmp_path = path.with_name(f'.{path.name}.tmp')
            with tmp_path.open('w', encoding='utf-8') as f:
                for line in lines:
                    f.write(line)
                    f.write('\n')
            tmp_path.replace(path)
    except OSError as exc:
        return {
            'path': str(path),
            'updated': 0,
            'marked_duplicate': 0,
            'expired': 0,
            'error': f'{type(exc).__name__}: {exc}',
        }
    return {
        'path': str(path),
        'updated': updated,
        'marked_duplicate': marked_duplicate,
        'expired': expired,
    }


def write_safe_artifacts(
    config,
    report: dict[str, Any],
    *,
    candidate_limit: int = 20,
) -> dict[str, Any]:
    """Write generated maintenance artifacts only.

    This never edits source docs. It writes:
      - ``.daecore/maintenance/<timestamp>.json``
      - optional ``eval/golden_set.candidates.jsonl`` entries from query log
    """
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    written: list[str] = []
    report_dir = config.repo_root / '.daecore' / 'maintenance'
    report_dir.mkdir(parents=True, exist_ok=True)
    clean_report = {k: v for k, v in report.items() if not k.startswith('_')}
    report_path = report_dir / f'maintain-{stamp}.json'
    report_path.write_text(
        json.dumps(clean_report, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    written.append(str(report_path))

    candidates = [
        c for c in report.get('_candidate_entries', [])
        if c.get('question') and c.get('source_file') and c.get('matches_substring')
    ][:candidate_limit]
    if candidates:
        eval_dir = config.repo_root / 'eval'
        eval_dir.mkdir(parents=True, exist_ok=True)
        candidate_path = eval_dir / 'golden_set.candidates.jsonl'
        existing = candidate_path.read_text(encoding='utf-8').splitlines() if candidate_path.exists() else []
        start = len(existing) + 1
        for idx, candidate in enumerate(candidates, start=start):
            entry = {
                'id': f'cand-{stamp}-{idx:03d}',
                'question': candidate['question'],
                'expected': [{
                    'source_file': candidate['source_file'],
                    'heading_path': candidate.get('heading_path'),
                    'matches_substring': candidate['matches_substring'],
                }],
                'type': 'usage_candidate',
                'notes': 'Generated by daecore memory maintain --apply-safe; review before promoting.',
            }
            _rotate_append(candidate_path, json.dumps(entry, ensure_ascii=False) + '\n')
        written.append(str(candidate_path))
    hygiene_result = _apply_eval_candidate_hygiene(
        report.get('_eval_candidate_hygiene_plan') or {}
    )
    if hygiene_result.get('updated'):
        written.append(hygiene_result['path'])
    return {
        'written': written,
        'candidate_count': len(candidates),
        'eval_candidate_hygiene': hygiene_result,
    }
