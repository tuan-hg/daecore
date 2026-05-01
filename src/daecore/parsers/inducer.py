"""Frequency-based auto-induction of structural patterns (P4b).

See: tools/daecore/docs/plans/universal-parser-v1.md (P4 § Pattern inducer).

Scans a corpus of chunks (already produced by the structural parsers in
`auto.py`) and emits `.daecore/induced-rules.json` containing high-frequency
line-prefix patterns that the static parsers don't already extract.

Five guardrails (the plan's requirements):

    1. Confidence threshold per rule — `confidence_threshold` (default 0.70).
       A candidate fires for `evidence_count` chunks out of `evidence_total`
       chunks of the same shape; promotion requires the ratio to clear the
       threshold.
    2. Min corpus size — `min_corpus_size` (default 10 chunks per shape).
       Below the floor the per-shape induction is skipped. Small corpora
       produce noisy rules.
    3. Human-readable sidecar — `.daecore/induced-rules.json` is JSON,
       carries `examples` for every emitted rule, and stores
       `rejected_candidates` so a developer can see WHY a near-miss didn't
       promote.
    4. Per-chunk provenance — already provided by `induced_rules.apply`'s
       `parser_trace`. Inducer here is the producer; the application layer
       at index time is the consumer.
    5. Drift detection — `corpus_signature` records sha256 of
       (file_path, mtime_ns) tuples. `should_reinduce()` returns True when
       the signature on disk differs from the current one, or when the
       sidecar is missing entirely.

This module produces the sidecar; it does NOT trigger reindexing or change
the indexing pipeline by itself. CLI/host integration is P4c's job; the
inducer's contract is pure: chunks in → sidecar out.

P4d (LLM-driven discovery) stays out of scope. Frequency-based induction is
deterministic, auditable, and cheap. LLM discovery is the right tool for
"rare but valuable" patterns — gated by user opt-in per the plan.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daecore.parsers import ChunkDict

logger = logging.getLogger(__name__)

SIDECAR_PATH = '.daecore/induced-rules.json'
SCHEMA_VERSION = 1
# 0.20 (lowered from 0.70 on 2026-05-13) — see InduceConfig docstring in
# daecore/config.py for the dirty-corpus measurement that prompted the change.
DEFAULT_CONFIDENCE_THRESHOLD = 0.20
DEFAULT_MIN_CORPUS_SIZE = 10
# Drift threshold: if more than DRIFT_RATIO of (path, mtime_ns) entries change,
# reinduce. Stored alongside corpus_signature so the host can decide.
DEFAULT_DRIFT_RATIO = 0.20

# Line-prefix candidate: `^FieldName: value` OR `^field_name: value`.
# Either capitalisation works — `Status:` is the markdown ADR convention,
# `severity:` / `cause:` is the JSONL/YAML key convention. Length 3-30
# chars. Excludes URL-like / sentence-like noise via the post-parse filter
# `_is_sentence_shaped` which rejects candidates >3 words (real field
# names are 1-3 words; sentences are longer).
_LINE_PREFIX = re.compile(
    r'^(?P<field>[A-Za-z][A-Za-z][A-Za-z_\s-]{0,28}[A-Za-z]):\s+(?P<value>\S.*?)$',
    re.M,
)

# Bullet-label candidate: `- Label: body` or `- **Label:** body`. The
# bold-wrap convention in `dated_incidents` is `**LABEL:**` — the colon
# lives INSIDE the bold, so the closing `**` is optional and trails the
# colon. Same 3-char floor + lowercase-or-uppercase first char.
_BULLET_LABEL = re.compile(
    r'^- (?:\*\*)?(?P<field>[A-Za-z][A-Za-z][A-Za-z_\s-]{0,28}[A-Za-z]):(?:\*\*)?\s+(?P<value>\S.*?)$',
    re.M,
)


def _is_sentence_shaped(field_raw: str) -> bool:
    """Heuristic: True when the raw field text is more like a sentence
    fragment ("The runner is fail-closed") than a structural field
    ("Root Cause", "severity").

    Two signals:
      - More than 3 whitespace-separated tokens → almost certainly prose.
      - Contains lowercase function words ("is", "are", "the", "of", "to",
        "for", "with", "on", "in", "by") with surrounding capitalization
        suggesting Title Case Sentence + colon.

    Real struct field names are 1-3 tokens, written either ALL Title Case
    or all lowercase / snake_case, no function words.
    """
    parts = field_raw.split()
    if len(parts) > 3:
        return True
    function_words = frozenset((
        'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'the', 'a', 'an', 'of', 'to', 'for', 'with', 'on', 'in',
        'by', 'at', 'from', 'and', 'or', 'but', 'if', 'as',
    ))
    return any(p.lower() in function_words for p in parts)

# Fields that the base parsers already populate as top-level columns. If a
# candidate's field name normalizes to one of these AND the base parser
# already sets it for every chunk, skip — the induced rule is redundant
# (would always `skipped=field_already_set` at apply time).
_BASE_PARSER_FIELDS = frozenset(('date', 'type', 'title', 'section_path'))

# Stopword-like field-name normalizations that almost always indicate
# false-positive matches (sentence-leading capitalization rather than
# structured fields).
_NOISE_FIELDS = frozenset((
    'note', 'see', 'tldr', 'tl-dr', 'eg', 'ie', 'cf', 'nb',
    'todo', 'fixme', 'http', 'https',
))


@dataclass(frozen=True)
class CandidateRule:
    """Pre-promotion rule, with evidence counts attached.

    A `CandidateRule` becomes a `Rule` (in the sidecar) iff confidence
    clears `confidence_threshold` AND the field isn't already covered by
    the base parser AND the field name passes noise filters.
    """

    name: str
    applies_to_shape: str
    pattern: str
    field: str
    extract: str
    evidence_count: int
    evidence_total: int
    examples: tuple[str, ...] = field(default_factory=tuple)

    @property
    def confidence(self) -> float:
        if self.evidence_total == 0:
            return 0.0
        return self.evidence_count / self.evidence_total


def _normalize_field_name(raw: str) -> str:
    """Canonical lower_snake_case field name.

    'Status'         → 'status'
    'Root Cause'     → 'root_cause'
    'Reviewed By'    → 'reviewed_by'
    'Status-Code'    → 'status_code'
    """
    s = raw.strip().lower()
    s = re.sub(r'[\s-]+', '_', s)
    s = re.sub(r'[^a-z0-9_]', '', s)
    return s


def _build_candidate_pattern(field_raw: str, regex_class: str) -> str:
    """Build a tight regex anchored at line start for the matched field.

    regex_class:
      'prefix'  → `^FieldName:\\s+(.+)$`         (line-start, full-line)
      'bullet'  → `^- (?:\\*\\*)?FieldName:(?:\\*\\*)?\\s+(.+)$`

    The bold-bullet shape `- **Field:** body` puts the colon INSIDE the
    bold marker — same form the miner's `_BULLET_LABEL` regex accepts.
    The emitted pattern mirrors that: optional opener before the field,
    a mandatory colon, optional closer after the colon, then whitespace
    and the value. Placing the closer before the colon would emit a
    pattern that cannot match the canonical incident-bullet format
    (`- **Issue:** ...`) — induce-mine-emit-apply round-trip relies on
    closer-after-colon symmetry.
    """
    escaped = re.escape(field_raw)
    if regex_class == 'bullet':
        return rf'^- (?:\*\*)?{escaped}:(?:\*\*)?\s+(.+)$'
    return rf'^{escaped}:\s+(.+)$'


@dataclass
class InductionConfig:
    """Tunable knobs for an induction pass. Defaults come from the plan.

    Exposed via `daecore.toml` `[induce]` in P4c.
    """

    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    min_corpus_size: int = DEFAULT_MIN_CORPUS_SIZE
    max_examples_per_rule: int = 3


def _mine_chunk(
    chunk: ChunkDict,
) -> list[tuple[str, str, str, str]]:
    """Yield `(regex_class, field_raw, field_norm, value)` tuples from a chunk.

    Both line-prefix and bullet-label families are mined. Returning the
    raw field text preserves the user's casing for the eventual regex
    (case-sensitive match) while the normalized name is used to aggregate
    across capitalisation variants in production corpora.
    """
    content = chunk.get('content', '') or ''
    out: list[tuple[str, str, str, str]] = []
    seen_field_classes: set[tuple[str, str]] = set()
    # Bullets first — they're stricter; a line matching both should belong
    # to the bullet class.
    for m in _BULLET_LABEL.finditer(content):
        raw = m.group('field')
        if _is_sentence_shaped(raw):
            continue
        norm = _normalize_field_name(raw)
        if not norm or norm in _NOISE_FIELDS:
            continue
        key = ('bullet', norm)
        if key in seen_field_classes:
            continue
        seen_field_classes.add(key)
        out.append(('bullet', raw, norm, m.group('value').strip()))
    for m in _LINE_PREFIX.finditer(content):
        # If the same line was already counted as a bullet (the prefix
        # regex would re-match the bullet line minus its `- ` prefix),
        # skip — bullet class wins.
        line_start = content.rfind('\n', 0, m.start()) + 1
        line = content[line_start:m.end()]
        if line.lstrip().startswith('- '):
            continue
        raw = m.group('field')
        if _is_sentence_shaped(raw):
            continue
        norm = _normalize_field_name(raw)
        if not norm or norm in _NOISE_FIELDS:
            continue
        key = ('prefix', norm)
        if key in seen_field_classes:
            continue
        seen_field_classes.add(key)
        out.append(('prefix', raw, norm, m.group('value').strip()))
    return out


def induce(
    chunks_by_shape: dict[str, list[ChunkDict]],
    *,
    config: InductionConfig | None = None,
) -> tuple[list[CandidateRule], list[dict[str, Any]]]:
    """Mine high-frequency line-prefix patterns from chunks, grouped by shape.

    Returns `(promoted_rules, rejected_candidates)`. Each list is sorted
    deterministically so repeated runs over the same corpus produce
    byte-identical sidecars (important for git-tracked sidecars in
    pre-commit hooks).

    The grouping is by shape so the regex `applies_to_shape` is precise:
    a `Status: Open` pattern that's universal in `titled_sections` ADRs
    shouldn't fire on `dated_entries` lessons that happen to mention
    "Status:" once in passing.
    """
    cfg = config or InductionConfig()
    promoted: list[CandidateRule] = []
    rejected: list[dict[str, Any]] = []

    for shape, chunks in sorted(chunks_by_shape.items()):
        total = len(chunks)
        if total < cfg.min_corpus_size:
            # Recorded so the developer can see WHY this shape produced no
            # rules — guardrail #2 made visible.
            rejected.append({
                'shape': shape,
                'reason': 'below_min_corpus_size',
                'evidence_total': total,
                'min_required': cfg.min_corpus_size,
            })
            continue

        # Aggregate: (regex_class, field_norm) → (count, distinct examples, field_raw_seen)
        # `examples` is bounded to `max_examples_per_rule` DISTINCT values so
        # a corpus where everyone wrote `Status: Active` doesn't emit a
        # sidecar with three identical example strings.
        evidence: dict[
            tuple[str, str],
            tuple[int, list[str], Counter[str]],
        ] = {}
        for chunk in chunks:
            for regex_class, raw, norm, value in _mine_chunk(chunk):
                key = (regex_class, norm)
                if key not in evidence:
                    evidence[key] = (0, [], Counter())
                count, examples, raw_counter = evidence[key]
                count += 1
                if (
                    value not in examples
                    and len(examples) < cfg.max_examples_per_rule
                ):
                    examples.append(value)
                raw_counter[raw] += 1
                evidence[key] = (count, examples, raw_counter)

        # Promote / reject.
        for (regex_class, norm), (count, examples, raw_counter) in sorted(
            evidence.items()
        ):
            conf = count / total
            most_common_raw, _ = raw_counter.most_common(1)[0]
            pattern = _build_candidate_pattern(most_common_raw, regex_class)
            if norm in _BASE_PARSER_FIELDS:
                rejected.append({
                    'shape': shape, 'field': norm,
                    'regex_class': regex_class, 'pattern': pattern,
                    'evidence_count': count, 'evidence_total': total,
                    'reason': 'shadowed_by_base_parser',
                })
                continue
            if conf < cfg.confidence_threshold:
                rejected.append({
                    'shape': shape, 'field': norm,
                    'regex_class': regex_class, 'pattern': pattern,
                    'evidence_count': count, 'evidence_total': total,
                    'confidence': round(conf, 4),
                    'reason': 'below_confidence_threshold',
                    'threshold': cfg.confidence_threshold,
                })
                continue
            cand = CandidateRule(
                name=f'{shape}__{regex_class}__{norm}',
                applies_to_shape=shape,
                pattern=pattern,
                field=norm,
                extract='$1',
                evidence_count=count,
                evidence_total=total,
                examples=tuple(examples),
            )
            promoted.append(cand)

    promoted.sort(key=lambda r: (r.applies_to_shape, r.field, r.name))
    return promoted, rejected


def compute_corpus_signature(file_paths: list[Path]) -> str:
    """sha256 of sorted `(repo_relative_posix, mtime_ns)` tuples.

    Stable across runs as long as files and their mtimes don't change.
    Mtime granularity is OS-dependent; on Windows that's 100ns ticks,
    plenty fine for "did the corpus change?" detection.
    """
    h = hashlib.sha256()
    for p in sorted(set(file_paths)):
        try:
            mtime = p.stat().st_mtime_ns
        except (OSError, FileNotFoundError):
            mtime = 0
        h.update(str(p).encode('utf-8'))
        h.update(b'\0')
        h.update(str(mtime).encode('ascii'))
        h.update(b'\n')
    return 'sha256:' + h.hexdigest()


def emit_sidecar(
    repo_root: Path,
    *,
    promoted: list[CandidateRule],
    rejected: list[dict[str, Any]],
    corpus_signature: str,
    induced_at: str,
    config: InductionConfig | None = None,
) -> Path:
    """Write `.daecore/induced-rules.json` atomically.

    Atomic write via temp file + os.replace — partial-write recovery is
    important here because indexing may run alongside the inducer in a
    long-running daemon.
    """
    import os
    import tempfile

    cfg = config or InductionConfig()
    path = repo_root / SIDECAR_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        'version': SCHEMA_VERSION,
        'induced_at': induced_at,
        'corpus_signature': corpus_signature,
        'config': {
            'confidence_threshold': cfg.confidence_threshold,
            'min_corpus_size': cfg.min_corpus_size,
        },
        'rules': [
            {
                'name': r.name,
                'applies_to_shape': r.applies_to_shape,
                'applies_to_source': None,
                'pattern_type': 'regex',
                'pattern': r.pattern,
                'field': r.field,
                'extract': r.extract,
                'confidence': round(r.confidence, 4),
                'evidence_count': r.evidence_count,
                'evidence_total': r.evidence_total,
                'examples': list(r.examples),
            }
            for r in promoted
        ],
        'rejected_candidates': rejected,
    }

    fd, tmp_path = tempfile.mkstemp(
        prefix='.induced-rules-', suffix='.tmp', dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write('\n')
        os.replace(tmp_path, path)
    except Exception:
        # Best-effort cleanup of the temp file if rename failed.
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise
    return path


def should_reinduce(
    repo_root: Path,
    *,
    current_signature: str,
) -> tuple[bool, str]:
    """Return `(reinduce_needed, reason)`.

    reason values:
      'no_sidecar'         — `.daecore/induced-rules.json` doesn't exist
      'unreadable_sidecar' — exists but malformed; treat as needing redo
      'signature_changed'  — stored signature differs from current corpus
      'unchanged'          — false return, no action
    """
    path = repo_root / SIDECAR_PATH
    if not path.is_file():
        return True, 'no_sidecar'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return True, 'unreadable_sidecar'
    if not isinstance(data, dict):
        return True, 'unreadable_sidecar'
    stored = data.get('corpus_signature')
    if stored != current_signature:
        return True, 'signature_changed'
    return False, 'unchanged'


def run_induction_pass(
    repo_root: Path,
    *,
    chunks_by_shape: dict[str, list[ChunkDict]],
    file_paths: list[Path],
    config: InductionConfig | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """High-level orchestration: drift-check, induce, emit, return summary.

    The CLI / host integration calls this once per index pass when
    `[induce] enabled = true` in daecore.toml. Returns a JSON-serializable
    summary the CLI can log.
    """
    from datetime import datetime, timezone

    signature = compute_corpus_signature(file_paths)
    if not force:
        needed, reason = should_reinduce(repo_root, current_signature=signature)
        if not needed:
            return {
                'status': 'skipped',
                'reason': reason,
                'corpus_signature': signature,
            }

    promoted, rejected = induce(chunks_by_shape, config=config)
    induced_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    path = emit_sidecar(
        repo_root,
        promoted=promoted,
        rejected=rejected,
        corpus_signature=signature,
        induced_at=induced_at,
        config=config,
    )
    return {
        'status': 'emitted',
        'sidecar_path': str(path),
        'promoted_count': len(promoted),
        'rejected_count': len(rejected),
        'corpus_signature': signature,
        'induced_at': induced_at,
    }
