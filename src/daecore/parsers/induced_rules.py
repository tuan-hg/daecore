"""Pattern-rule sidecar — manual rule loading + application.

Scope:
    - Sidecar JSON loader (`.daecore/induced-rules.json`)
    - Application pipeline: post-process chunks emitted by `parse_auto`,
      run each rule against chunk content, write extracted value to the
      named field, append the rule to `parser_trace.rules_applied`
    - Per-chunk provenance via `parser_trace` (guardrail #4 of 5)
    - Defensive validation: malformed sidecar → no rules loaded, indexing
      continues with shape-only parsing (never crashes the index pass)

This module accepts manual rules and rules emitted by the auto-induction
pass. The loader + apply pipeline also let a developer hand-author rules.

Sidecar schema (JSON):

    {
      "version": 1,
      "induced_at": "<ISO timestamp>",
      "corpus_signature": "sha256:<hash>",
      "rules": [
        {
          "name": "adr_status_field",
          "applies_to_shape": "titled_sections",
          "applies_to_source": null,           # null = any source
          "pattern_type": "regex",             # regex only
          "pattern": "^Status:\\s*(Active|Superseded|Draft)\\b",
          "field": "status",
          "extract": "$1",                     # $0 = full match, $1.. = group N
          "confidence": 0.80
        }
      ],
      "rejected_candidates": [...]             # informational, ignored at apply
    }

Failure modes (all non-fatal — indexing continues):
    - Sidecar missing                 → no rules; apply is a passthrough
    - Sidecar malformed JSON          → no rules; log a warning
    - Rule fails schema validation    → that rule skipped; siblings still apply
    - Regex compile error             → rule skipped at load time
    - Pattern matches but extract     → field not written; parser_trace records
      template references a missing    `rule.skipped="extract_index_error"` so
      group                            the failure is grep-able

Worse-side parity bound: when the sidecar is missing the loader returns an
empty `LoadedRules` object whose `apply` is the identity transform plus
`parser_trace` addition. The parity gate covers the no-sidecar case directly.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore.parsers import ChunkDict

if TYPE_CHECKING:
    # Type-only import: `auto` imports this module at runtime, so a runtime
    # import here would be a cycle. `apply` reads the verdict by attribute.
    from daecore.parsers.auto import ShapeVerdict

# parser_trace keys that carry the shape-detection verdict. Listed once so the
# re-apply carry-forward path and the write path stay in sync.
_VERDICT_TRACE_KEYS = ('band', 'score', 'margin', 'runner_up', 'evidence')

logger = logging.getLogger(__name__)

SIDECAR_PATH = '.daecore/induced-rules.json'
SUPPORTED_SCHEMA_VERSION = 1
SUPPORTED_PATTERN_TYPES = ('regex',)

# Per-(repo_root, sidecar-mtime) memo: indexing passes call load_sidecar once
# per file via parse_auto, but the sidecar changes on the order of weeks (or
# never. Re-reading + JSON-parsing it per file is wasted I/O —
# OneDrive's cldflt.sys filter driver compounds the cost. Cache keys on
# (repo_root, mtime_ns) so an external edit to the sidecar invalidates
# automatically; absent-sidecar entries cache by mtime=None so subsequent
# index calls don't keep stat-ing a missing file.
_LOADED_CACHE: dict[tuple[str, int | None], LoadedRules] = {}

# Fields that storage persists as first-class columns (see storage.insert_chunk).
# Induced rules targeting these go to the top-level chunk dict so existing
# queries (`WHERE type = ?`, `WHERE date BETWEEN ?`) see them. Anything else
# rides inside `metadata` so it persists as JSON and stays grep-able via JSON1.
_TOP_LEVEL_PERSISTED_FIELDS = frozenset(
    ('date', 'type', 'title', 'section_path')
)
# `_GROUP_REF` matches `$0`..`$9` in the `extract` template. Multi-digit
# indices ($10+) are not supported — no realistic regex emits 10 capture
# groups and the extra parsing is not worth the surface area.
_GROUP_REF = re.compile(r'\$(\d)')


@dataclass(frozen=True)
class Rule:
    """One induced or hand-authored pattern rule.

    `compiled` is the pre-compiled `re.Pattern` (raises at load time if
    the source pattern is malformed, so apply-time is never the right place
    to discover regex problems).
    """

    name: str
    applies_to_shape: str
    pattern: str
    field: str
    extract: str
    confidence: float
    applies_to_source: str | None = None
    compiled: re.Pattern[str] | None = None


@dataclass
class LoadedRules:
    """Parsed sidecar with rules indexed by shape for O(1) dispatch."""

    rules_by_shape: dict[str, list[Rule]] = field(default_factory=dict)
    version: int = SUPPORTED_SCHEMA_VERSION
    sidecar_path: Path | None = None

    @property
    def is_empty(self) -> bool:
        return not any(self.rules_by_shape.values())


def _validate_rule(raw: Any, index: int) -> Rule | None:
    """Validate one rule entry; return Rule or None (skipped + logged)."""
    if not isinstance(raw, dict):
        logger.warning('induced-rules: entry %d not a dict, skipped', index)
        return None
    required = ('name', 'applies_to_shape', 'pattern', 'field', 'extract', 'confidence')
    missing = [k for k in required if k not in raw]
    if missing:
        logger.warning(
            'induced-rules: entry %d missing keys %s, skipped',
            index, missing,
        )
        return None
    pattern_type = raw.get('pattern_type', 'regex')
    if pattern_type not in SUPPORTED_PATTERN_TYPES:
        logger.warning(
            'induced-rules: entry %d pattern_type=%r unsupported (accepted: %s), skipped',
            index, pattern_type, SUPPORTED_PATTERN_TYPES,
        )
        return None
    try:
        confidence = float(raw['confidence'])
    except (TypeError, ValueError):
        logger.warning(
            'induced-rules: entry %d confidence not numeric, skipped',
            index,
        )
        return None
    if not (0.0 <= confidence <= 1.0):
        logger.warning(
            'induced-rules: entry %d confidence %r out of [0,1], skipped',
            index, confidence,
        )
        return None
    try:
        compiled = re.compile(raw['pattern'], re.M)
    except re.error as exc:
        logger.warning(
            'induced-rules: entry %d regex compile failed (%s), skipped',
            index, exc,
        )
        return None
    return Rule(
        name=str(raw['name']),
        applies_to_shape=str(raw['applies_to_shape']),
        applies_to_source=(
            str(raw['applies_to_source'])
            if raw.get('applies_to_source') is not None
            else None
        ),
        pattern=str(raw['pattern']),
        field=str(raw['field']),
        extract=str(raw['extract']),
        confidence=confidence,
        compiled=compiled,
    )


def _sidecar_mtime_ns(path: Path) -> int | None:
    """Stat-once helper. None when sidecar absent."""
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def load_sidecar(repo_root: Path, *, use_cache: bool = True) -> LoadedRules:
    """Read `.daecore/induced-rules.json` from `repo_root`, return parsed rules.

    Always returns a LoadedRules — never raises. Caller treats an empty
    `rules_by_shape` as "no rules to apply" (the parity-preserving path).

    Memoizes by (repo_root, sidecar mtime_ns) so a single index pass that
    calls `load_sidecar` per file pays one disk-read + JSON parse, not N.
    Set `use_cache=False` for tests that need to observe re-parse behavior.
    """
    path = repo_root / SIDECAR_PATH
    mtime = _sidecar_mtime_ns(path)
    cache_key = (str(repo_root.resolve()), mtime)
    if use_cache:
        cached = _LOADED_CACHE.get(cache_key)
        if cached is not None:
            return cached
    if mtime is None:
        result = LoadedRules(sidecar_path=path)
        if use_cache:
            _LOADED_CACHE[cache_key] = result
        return result
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            'induced-rules: failed to read %s (%s); proceeding with no rules',
            path, exc,
        )
        result = LoadedRules(sidecar_path=path)
        if use_cache:
            _LOADED_CACHE[cache_key] = result
        return result
    if not isinstance(data, dict):
        logger.warning('induced-rules: %s top level is not an object', path)
        result = LoadedRules(sidecar_path=path)
    else:
        version = data.get('version', SUPPORTED_SCHEMA_VERSION)
        if version != SUPPORTED_SCHEMA_VERSION:
            logger.warning(
                'induced-rules: %s schema version %r != %d; skipping',
                path, version, SUPPORTED_SCHEMA_VERSION,
            )
            result = LoadedRules(version=version, sidecar_path=path)
        else:
            raw_rules = data.get('rules', [])
            if not isinstance(raw_rules, list):
                logger.warning('induced-rules: %s rules is not a list', path)
                result = LoadedRules(version=version, sidecar_path=path)
            else:
                by_shape: dict[str, list[Rule]] = {}
                for i, raw in enumerate(raw_rules):
                    rule = _validate_rule(raw, i)
                    if rule is None:
                        continue
                    by_shape.setdefault(rule.applies_to_shape, []).append(rule)
                result = LoadedRules(
                    rules_by_shape=by_shape,
                    version=version,
                    sidecar_path=path,
                )
    if use_cache:
        _LOADED_CACHE[cache_key] = result
    return result


def _clear_cache() -> None:
    """Test-only: drop the memoized sidecar map."""
    _LOADED_CACHE.clear()


def _render_extract(template: str, match: re.Match[str]) -> str | None:
    """Resolve `$0..$9` group refs against `match`.

    Returns None if the template references a group index that doesn't
    exist in the match (caller records a trace breadcrumb but keeps going).
    """
    try:
        return _GROUP_REF.sub(lambda m: match.group(int(m.group(1))), template)
    except (IndexError, re.error):
        return None


def apply(
    chunks: list[ChunkDict],
    loaded: LoadedRules,
    *,
    base_shape: str,
    source_name: str,
    parser_name: str = 'auto',
    verdict: ShapeVerdict | None = None,
) -> list[ChunkDict]:
    """Enrich chunks with rule-extracted fields and `parser_trace` provenance.

    Every chunk gets a `parser_trace`. Rules that fire write their named
    `field` (only if the chunk doesn't already have that field — base parser
    values win) and append `{name, confidence}` to `parser_trace.rules_applied`.

    Mutation is in-place AND the same list is returned; callers can use
    either form. In-place avoids a second allocation in the hot indexing
    path.

    `base_shape` is the shape `detect_shape` returned (carried through so
    parser_trace is grep-able). `source_name` lets per-source rules opt in
    only to their own source.

    `verdict` (when provided by `parse_auto`) records the shape-detection
    band/margin/evidence into `parser_trace`. These keys are parity-safe —
    `parser_trace` is never embedded / FTS-indexed / BM25-scored. When
    `verdict` is None (the reindex induction re-apply path, which re-stamps
    without re-detecting) the existing verdict keys are carried forward so the
    band survives reindex rather than being wiped.
    """
    candidate_rules = loaded.rules_by_shape.get(base_shape, [])
    # Filter per-source rules once (not per chunk).
    applicable = [
        r for r in candidate_rules
        if r.applies_to_source is None or r.applies_to_source == source_name
    ]

    for chunk in chunks:
        content = chunk.get('content', '') or ''
        # Ensure metadata is a dict that can be written without disturbing any
        # existing keys the base parser populated.
        meta = chunk.get('metadata')
        if not isinstance(meta, dict):
            meta = {}
        rules_applied: list[dict[str, Any]] = []
        for rule in applicable:
            assert rule.compiled is not None  # guaranteed by _validate_rule
            m = rule.compiled.search(content)
            if not m:
                continue
            value = _render_extract(rule.extract, m)
            entry: dict[str, Any] = {
                'name': rule.name,
                'confidence': rule.confidence,
            }
            if value is None:
                entry['skipped'] = 'extract_index_error'
            else:
                target_field = rule.field
                if target_field in _TOP_LEVEL_PERSISTED_FIELDS:
                    if target_field in chunk and chunk[target_field] is not None:
                        # Base parser already populated this column; do not
                        # overwrite. parser_trace records the rule fired so
                        # retrieval-side debugging can see the conflict.
                        entry['skipped'] = 'field_already_set'
                    else:
                        chunk[target_field] = value
                else:
                    if target_field in meta:
                        entry['skipped'] = 'field_already_set'
                    else:
                        meta[target_field] = value
            rules_applied.append(entry)
        trace: dict[str, Any] = {
            'parser': parser_name,
            'base_shape': base_shape,
            'rules_applied': rules_applied,
        }
        if verdict is not None:
            trace['band'] = verdict.band
            trace['score'] = verdict.score
            trace['margin'] = verdict.margin
            trace['runner_up'] = verdict.runner_up
            trace['evidence'] = list(verdict.evidence)
        else:
            # Carry-forward: preserve any verdict stamped at parse time so the
            # induction re-apply pass (which passes no verdict) doesn't wipe it.
            prev = meta.get('parser_trace')
            if isinstance(prev, dict):
                for k in _VERDICT_TRACE_KEYS:
                    if k in prev:
                        trace[k] = prev[k]
        meta['parser_trace'] = trace
        chunk['metadata'] = meta
    return chunks
