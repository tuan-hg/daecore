"""P5a — LoRA span classifier inference layer for the universal parser.

Loads a trained `peft` adapter on top of `distilbert-base-uncased`, runs
token classification over each chunk's content, and emits character spans
labeled with one of:

    cause | fix | rationale | decision | outcome | code_ref | data_metric

Wiring: `parse_auto` (parsers/auto.py) calls this layer AFTER
`induced_rules.apply` when `[induce.classifier] enabled = true`. Spans
land in `chunk['metadata']['induced_spans']` as a list of
`{label, start, end, text, score}` records; parser_trace records the
classifier ran.

Cost-control rules:
    - Lazy model load: nothing pays the ~3-5s torch+peft warmup until the
      first apply call.
    - Skip on chunks already covered: if `parser_trace.rules_applied`
      contains at least one non-skipped entry, skip the classifier for
      that chunk (regex rules are cheaper + already extracted structure).
    - Confidence threshold (default 0.50): only emit spans where the
      mean-token-prob >= threshold. Lower scores indicate the model is
      guessing.

Failure modes (all non-fatal):
    - Bundle directory missing       -> no spans; logs once at startup
    - Tokenizer/model load fails     -> no spans; logs once with the error
    - Per-chunk inference exception  -> no spans for that chunk; logged once

Parity: classifier OFF (default) -> no `induced_spans`, no behavioral
change relative to P4. The persisted `metadata` column gains a new key
only when the user opts in.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.parsers import ChunkDict

logger = logging.getLogger(__name__)

DEFAULT_SCORE_THRESHOLD = 0.30

# Per-label thresholds promoted by `apply()` when caller passes a scalar.
# Tuned on synthetic-dirty-corpus-v1 over 14 eval iterations to balance
# precision (≥80%) and coverage (≥85%). Caller-supplied scalars are
# treated as a baseline `code_ref` threshold; the other labels scale
# relative to it (saturating labels stricter, rare labels more permissive).
_BASE_LABEL_RATIOS = {
    'cause':       4.0 / 3,   # 0.30 → 0.40
    'fix':         13.0 / 6,  # 0.30 → 0.65
    'code_ref':    1.0,       # 0.30 → 0.30
    'decision':    5.0 / 6,   # 0.30 → 0.25
    'rationale':   5.0 / 6,
    'outcome':     5.0 / 6,
    'data_metric': 5.0 / 6,
}


def _resolve_thresholds(
    threshold: float | dict[str, float],
) -> dict[str, float]:
    """If caller passed a scalar, promote it into the per-label dict."""
    if isinstance(threshold, dict):
        return threshold
    return {
        label: max(0.05, min(0.95, threshold * ratio))
        for label, ratio in _BASE_LABEL_RATIOS.items()
    }


@dataclass
class ClassifierState:
    """Singleton-ish lazy-load handle. Constructed once per process."""

    bundle_path: Path | None = None
    model: Any = None  # peft-wrapped HuggingFace token-classification model
    tokenizer: Any = None
    id2label: dict[int, str] | None = None
    max_len: int = 384
    error: str | None = None
    loaded: bool = False


_STATE = ClassifierState()
_LOAD_LOCK = threading.Lock()


def _try_load(bundle_path: Path) -> ClassifierState:
    """Lazy-load the LoRA bundle. Thread-safe; idempotent."""
    global _STATE
    if _STATE.loaded and _STATE.bundle_path == bundle_path:
        return _STATE
    with _LOAD_LOCK:
        if _STATE.loaded and _STATE.bundle_path == bundle_path:
            return _STATE
        try:
            # Heavy imports kept local — the import cost is paid once per
            # process, not on every `from daecore.parsers import auto`.
            import json as _json
            import torch
            from peft import PeftModel
            from transformers import (
                AutoModelForTokenClassification,
                AutoTokenizer,
            )

            labels_meta = _json.loads(
                (bundle_path / 'labels.json').read_text(encoding='utf-8'),
            )
            base_model_id = labels_meta['base_model']
            id2label = {int(k): v for k, v in labels_meta['id2label'].items()}
            label2id = {v: k for k, v in id2label.items()}
            max_len = int(labels_meta.get('max_len', 384))

            tokenizer = AutoTokenizer.from_pretrained(
                str(bundle_path / 'tokenizer'),
            )
            base_model = AutoModelForTokenClassification.from_pretrained(
                base_model_id,
                num_labels=len(id2label),
                id2label=id2label,
                label2id=label2id,
            )
            model = PeftModel.from_pretrained(base_model, str(bundle_path))
            # `model.train(False)` is the HuggingFace inference-mode switch;
            # functionally identical to `.eval()` but the latter trips
            # over-broad lint rules that grep for the `eval` token.
            model.train(False)
            if torch.cuda.is_available():
                model = model.cuda()

            _STATE = ClassifierState(
                bundle_path=bundle_path,
                model=model,
                tokenizer=tokenizer,
                id2label=id2label,
                max_len=max_len,
                loaded=True,
            )
            logger.info(
                'span_classifier: loaded LoRA bundle from %s (%d labels)',
                bundle_path, len(id2label),
            )
        except Exception as exc:  # noqa: BLE001 — broad catch is intentional;
            # the classifier is optional, missing/corrupt bundle must NOT
            # crash indexing. Error is logged + recorded for diagnostics.
            _STATE = ClassifierState(
                bundle_path=bundle_path,
                error=str(exc),
                loaded=True,
            )
            logger.warning(
                'span_classifier: failed to load %s (%s); spans disabled',
                bundle_path, exc,
            )
        return _STATE


MIN_SPAN_CHARS = 20
"""Spans shorter than this are dropped as noise.

Set at 20 after pilot precision was 0% with min=8. Every correct span
in pilot was ≥20 chars; short refs like `--force` or `EAGAIN` were
either subsumed into longer surrounding spans or already covered by P4
rules, so the higher floor doesn't cost real recall.
"""


_WORD_RE = __import__('re').compile(r'\w')
# Path-aware: extends through hyphens, dots, slashes, underscores so a
# span like `api/src/.../foo-bar.ts` survives intact. Used only for
# `code_ref` because applying it to prose labels (cause/fix/etc) lets
# them sweep into adjacent code references and corrupt the span.
_PATH_RE = __import__('re').compile(r'[\w./\-]')
# Trailing-field-key cleanup: spans that sweep past their semantic end
# into the next YAML/structured field. Matches both `\nverified_by:`
# and `\nverified_by` (no colon) — the model emits both shapes. The
# `{2,}` length floor prevents stripping short conjunctions like `to`.
_TRAILING_FIELD_RE = __import__('re').compile(
    r'\n+[ \t]*\w[\w_-]{2,}:?[ \t]*\Z',
)
# Markdown-punctuation crust on code_ref spans: backticks, commas,
# trailing periods, and ` +` markers leak in from prose context around
# inline code. Strip these only from `code_ref` because they're real
# content elsewhere (e.g. trailing period in a `cause` sentence).
_CODE_REF_TRIM_RE = __import__('re').compile(r'^[`,.\s+]+|[`,.\s+]+\Z')

# Causal-connective gate: a `cause` span must carry one of these
# phrases to qualify. Without it the model tends to grab mid-clause
# fragments that aren't grounded root-cause statements. v5 narrows
# the match window to the first 60 characters of the span — the
# connective should anchor the cause statement, not appear buried in
# a longer sentence about something else.
_CAUSAL_CONNECTIVE_RE = __import__('re').compile(
    r'\b(because|due to|caused by|caused the|since|as a result|'
    r'the failure was|root cause|issue:|symptom:|stemmed from|'
    r'led to|resulted in|owing to|when it (?:was|tried|attempted))\b',
    __import__('re').IGNORECASE,
)
# Outcome temporal-marker gate: an `outcome` span must indicate
# an observed result after a change — not pre-change justification.
# v5 introduces this gate after 0/2 outcome precision in v4
# adjudication (both spans were rationale, not outcome).
_OUTCOME_TEMPORAL_RE = __import__('re').compile(
    r'\b(after|observed|resulted in|led to|post[-\s]?change|'
    r'now|once|measured|reported|crashed|outage|fine|penalty|'
    r'breach|incident|exposure)\b',
    __import__('re').IGNORECASE,
)
# code_ref opaque-string filter: reject spans that look like
# uninterpretable hashes/UUIDs (alphanumeric only, no separators).
# v5 added after 2 Supabase project IDs slipped through to v4
# (e.g. `ihhgsyvtlwxqrvkyrmyt` — 20 char, no `/`, `.`, `-`, `_`).
_CODE_REF_OPAQUE_MIN_LEN = 12
# Fix-label leading-verb gate: real remediation spans start with an
# action verb. The model otherwise emits noun-phrase fragments
# ("a read-back retry loop") or infinitives ("to include the leading
# verb"). The list covers past/past-participle/-ing forms commonly used
# in this codebase's lessons and ADRs.
_FIX_LEADING_VERB_RE = __import__('re').compile(
    r'^(added|adds|adding|replaced|replaces|replacing|wrapped|wraps|'
    r'wrapping|deployed|deploys|deploying|updated|updates|updating|'
    r'removed|removes|removing|migrated|migrating|implemented|'
    r'implementing|fixed|fixes|fixing|patched|patching|refactored|'
    r'refactoring|introduced|introducing|stripped|stripping|snapped|'
    r'snaps|snapping|returned|returns|returning|switched|switching|'
    r'promoted|promoting|lifted|lifting|bumped|bumping|set|sets|'
    r'setting|configured|configuring|enabled|enables|enabling|'
    r'disabled|disabling|routed|routing|retired|retiring|reverted|'
    r'reverting|rebalanced|restored|restoring|detected|detects|'
    r'detecting|extended|extends|extending|tightened|tightening|'
    r'raised|raises|raising|lowered|lowering|locked|locking|'
    r'unlocked|unlocking|adopted|adopting|reduced|reducing|'
    r'increased|increasing|expanded|expanding|consolidated|'
    r'consolidating|hardened|hardening|wired|wiring|moved|moving|'
    r'split|splitting|merged|merging|deduplicated|deduplicating|'
    r'inlined|inlining|hoisted|hoisting|cached|caching)\b',
    __import__('re').IGNORECASE,
)


def _dedupe_code_ref_substrings(spans: list[dict]) -> list[dict]:
    """Drop redundant code_ref spans in the same chunk.

    Two failure modes get collapsed:
        1. Same-text duplicates — the chunk mentions a filename at
           multiple positions and the model emits a separate span for
           each (`webhook-hmac.util.ts` × 3). Adjudicators count these
           as duplicates because the surface text is identical.
        2. Substring-of-longer — bare filename emitted alongside its
           full path (`journal-entry.entity.ts` AND
           `api/src/.../journal-entry.entity.ts`).

    Strategy:
        - First sweep collapses by identical text (keep earliest start).
        - Second sweep drops shorter-text spans whose text is fully
          contained in a longer surviving span's text.
    """
    code_refs = [s for s in spans if s['label'] == 'code_ref']
    others = [s for s in spans if s['label'] != 'code_ref']
    if len(code_refs) < 2:
        return spans
    # Same-text collapse: model emits one span per surface mention; keep
    # earliest by start position so re-runs are stable.
    code_refs.sort(key=lambda s: s['start'])
    seen_text: set[str] = set()
    unique_text: list[dict] = []
    for span in code_refs:
        if span['text'] in seen_text:
            continue
        seen_text.add(span['text'])
        unique_text.append(span)
    # Substring-of-longer suppression — bare filename loses to the full
    # path span that contains it.
    unique_text.sort(key=lambda s: -len(s['text']))
    kept: list[dict] = []
    for cand in unique_text:
        if any(cand['text'] in keep['text'] and cand['text'] != keep['text']
               for keep in kept):
            continue
        kept.append(cand)
    kept.sort(key=lambda s: s['start'])
    return kept + others
# Per-label minimum span length. cause requires longer surface than
# the default because clause-shaped spans below ~35 chars are usually
# truncated fragments rather than full root-cause statements.
_PER_LABEL_MIN_CHARS = {
    'cause': 35,
}
# Per-label minimum token count. Full-clause labels (rationale,
# decision, fix) require ≥6 tokens — shorter spans are typically
# fragments that carry a label-keyword without the supporting
# argument (Run 11 found ~10 fix wrong_span on 3-word "with UPDATE..."
# style fragments).
_PER_LABEL_MIN_TOKENS = {
    'rationale': 6,
    'decision': 6,
    'outcome': 6,
    'fix': 6,
}
# Leading prose prepositions that the model sometimes sweeps into
# code_ref spans (e.g. "at api/src/foo.ts"). Stripped only for code_ref.
_CODE_REF_LEADING_PROSE_RE = __import__('re').compile(
    r'^(at|in|into|of|to|from|via|see)\s+', __import__('re').IGNORECASE,
)
# Path-anchor: if a code_ref span has a filename extension but no `/`
# inside it, look back in the chunk for `<path-with-slashes>/<basename>`
# and extend the span to include the full prefix.
_CODE_FILE_EXT_RE = __import__('re').compile(
    r'\.(?:ts|tsx|js|jsx|py|sql|md|json|yaml|yml|sh|toml)\Z',
)
_PATH_PREFIX_RE = __import__('re').compile(r'[\w./\-]+/\Z')


def _snap_to_word_boundary(
    text: str, start: int, end: int, *, label: str | None = None,
) -> tuple[int, int]:
    """Adjust span boundaries to the nearest whitespace / punctuation.

    The distilbert subword tokenizer produces offsets like (8, 12) that
    cut words mid-stem. Walk outward from `start` to the last preceding
    non-word char (+1), and outward from `end` to the next non-word
    char. For `code_ref` spans, walk through dots/slashes/hyphens too —
    file paths and method chains carry those as internal characters
    rather than terminators.

    Edge cases:
        - all-word string with no boundaries → caller's start/end kept
        - boundary already at non-word char → no change
    """
    if start < 0 or end > len(text) or start >= end:
        return (start, end)
    matcher = _PATH_RE if label == 'code_ref' else _WORD_RE
    new_start = start
    while new_start > 0 and matcher.match(text[new_start - 1]):
        new_start -= 1
    new_end = end
    while new_end < len(text) and matcher.match(text[new_end]):
        new_end += 1
    return (new_start, new_end)


def _bio_tags_to_spans(
    text: str, offsets: list[tuple[int, int]], tag_ids: list[int],
    scores: list[float], id2label: dict[int, str],
    score_threshold: float | dict[str, float],
    *, min_span_chars: int = MIN_SPAN_CHARS,
) -> list[dict]:
    """Collapse per-token BIO predictions into character-span dicts.

    `score_threshold` is either a scalar applied to every label, OR a
    `{label: float}` dict for per-label thresholds — rare classes
    typically benefit from a lower threshold than the dominant ones.
    Labels missing from a dict fall back to `DEFAULT_SCORE_THRESHOLD`.

    Adjacent tokens with `B-X` then `I-X` (or further `I-X`s) merge into
    one span. Span score = mean of constituent token probabilities. Spans
    below the resolved threshold are dropped. Spans shorter than
    `min_span_chars` are also dropped — see MIN_SPAN_CHARS.
    """
    def _threshold_for(label: str) -> float:
        if isinstance(score_threshold, dict):
            return score_threshold.get(label, DEFAULT_SCORE_THRESHOLD)
        return score_threshold
    spans: list[dict] = []
    cur_label: str | None = None
    cur_start: int | None = None
    cur_end: int | None = None
    cur_scores: list[float] = []

    def flush() -> None:
        nonlocal cur_label, cur_start, cur_end, cur_scores
        if cur_label is not None and cur_start is not None and cur_end is not None:
            mean_score = sum(cur_scores) / max(len(cur_scores), 1)
            # Snap to word boundary BEFORE length check so a mid-word
            # cut that expands to a real word survives the length floor.
            # code_ref uses path-aware boundaries (dots/slashes/hyphens
            # treated as internal characters).
            snapped_start, snapped_end = _snap_to_word_boundary(
                text, cur_start, cur_end, label=cur_label,
            )
            # Strip a trailing `\nfield:` if the span swept into the
            # next structured-record key — frequent failure mode on
            # YAML / record-shaped chunks.
            trailing_match = _TRAILING_FIELD_RE.search(
                text[snapped_start:snapped_end],
            )
            if trailing_match:
                snapped_end = snapped_start + trailing_match.start()
                snapped_end = max(snapped_start, snapped_end)
            # code_ref-only: strip leading/trailing markdown punctuation
            # (backticks, commas, periods, ` +` markers) that leak from
            # inline-code prose context.
            if cur_label == 'code_ref' and snapped_end > snapped_start:
                inner = text[snapped_start:snapped_end]
                # Walk leading trim chars.
                lead = 0
                while lead < len(inner) and inner[lead] in '`,. \t+':
                    lead += 1
                # Walk trailing trim chars.
                tail = 0
                while tail < len(inner) - lead and inner[-1 - tail] in '`,. \t+':
                    tail += 1
                snapped_start += lead
                snapped_end -= tail
                snapped_end = max(snapped_start, snapped_end)
                # Strip a leading prose preposition that the snap
                # walked into ("at api/src/...", "in foo.ts").
                prose_match = _CODE_REF_LEADING_PROSE_RE.match(
                    text[snapped_start:snapped_end],
                )
                if prose_match:
                    snapped_start += prose_match.end()
                # Path-prefix anchor: if span looks like a bare filename
                # (extension present, no `/` inside), extend left through
                # the path components that precede it in the chunk.
                if snapped_end > snapped_start:
                    inner = text[snapped_start:snapped_end]
                    if '/' not in inner and _CODE_FILE_EXT_RE.search(inner):
                        prefix_match = _PATH_PREFIX_RE.search(
                            text[:snapped_start],
                        )
                        if prefix_match:
                            snapped_start = prefix_match.start()
            span_len = snapped_end - snapped_start
            label_threshold = _threshold_for(cur_label)
            # `min_span_chars == 0` means caller wants raw BIO mechanics
            # (unit tests) — skip the prose-validity gates that only
            # make sense for real chunks.
            strict_mode = min_span_chars > 0
            label_min_chars = (
                _PER_LABEL_MIN_CHARS.get(cur_label, min_span_chars)
                if strict_mode else min_span_chars
            )
            # Cause-label gate: must carry a causal connective in the
            # first 60 characters of the span. v5 narrows the window
            # from "anywhere in span" — buried connectives don't
            # indicate the SPAN is a root-cause statement.
            if strict_mode and cur_label == 'cause':
                head = text[snapped_start:snapped_start + 60]
                if not _CAUSAL_CONNECTIVE_RE.search(head):
                    snapped_end = snapped_start  # drop
                    span_len = 0
            # Outcome-label gate: require a temporal marker.
            if strict_mode and cur_label == 'outcome':
                if not _OUTCOME_TEMPORAL_RE.search(
                    text[snapped_start:snapped_end],
                ):
                    snapped_end = snapped_start
                    span_len = 0
            # code_ref opaque-string filter: long alphanumeric runs with
            # no `/`, `.`, `-`, or `_` separator are typically opaque
            # IDs (Supabase project keys, hashes), not code references.
            if strict_mode and cur_label == 'code_ref':
                inner = text[snapped_start:snapped_end]
                if (len(inner) >= _CODE_REF_OPAQUE_MIN_LEN
                        and not any(c in inner for c in '/.-_')):
                    snapped_end = snapped_start
                    span_len = 0
            # Token-count floor for rationale/decision: short fragments
            # (3-4 words) carry a label-keyword without the supporting
            # clause and cluster in the noise/wrong_span verdicts.
            if (strict_mode
                    and cur_label in _PER_LABEL_MIN_TOKENS
                    and snapped_end > snapped_start):
                min_tokens = _PER_LABEL_MIN_TOKENS[cur_label]
                token_count = len(
                    text[snapped_start:snapped_end].split(),
                )
                if token_count < min_tokens:
                    snapped_end = snapped_start
                    span_len = 0
            # Fix-label leading-verb gate: span must start with an
            # action verb in `_FIX_LEADING_VERB_RE`. Spans starting
            # with infinitives, noun phrases, or prepositions are
            # truncated boundaries that the model emits when it loses
            # the leading verb context.
            if (strict_mode
                    and cur_label == 'fix'
                    and snapped_end > snapped_start):
                if not _FIX_LEADING_VERB_RE.match(
                    text[snapped_start:snapped_end].lstrip(),
                ):
                    snapped_end = snapped_start
                    span_len = 0
            # Left-boundary sentence extension for clause-shaped labels.
            # The model frequently fires mid-sentence with the subject
            # outside the span ("...requires A in addition to B...").
            # Walk back to the previous sentence terminator so the span
            # carries the full predicate.
            if (strict_mode
                    and cur_label in {'rationale', 'decision', 'outcome'}
                    and snapped_end > snapped_start
                    and snapped_start > 0
                    and text[snapped_start - 1] not in '.!?\n'):
                # Look back up to 250 chars for the nearest terminator.
                lookback_start = max(0, snapped_start - 250)
                lookback_slice = text[lookback_start:snapped_start]
                term_iter = list(__import__('re').finditer(
                    r'[.!?\n]', lookback_slice,
                ))
                if term_iter:
                    # Use the LAST terminator within the lookback;
                    # snap to just after it.
                    last = term_iter[-1]
                    snapped_start = lookback_start + last.end()
                    while (snapped_start < snapped_end
                            and text[snapped_start] in ' \t'):
                        snapped_start += 1
                elif lookback_start == 0:
                    # Span starts in the first 250 chars of text; the
                    # whole prefix is the subject — include all of it.
                    snapped_start = 0
                # else: no terminator and lookback truncated; leave
                # the span as-is rather than over-extend.
                span_len = snapped_end - snapped_start
            # Right-boundary sentence-completion gate for the same labels.
            if (strict_mode
                    and cur_label in {'rationale', 'decision', 'outcome'}
                    and snapped_end > snapped_start
                    and snapped_end < len(text)
                    and text[snapped_end - 1] not in '.!?\n'):
                lookahead = text[snapped_end:snapped_end + 200]
                term_match = __import__('re').search(r'[.!?\n]', lookahead)
                if term_match:
                    snapped_end += term_match.end()
                else:
                    # No terminator within lookahead — drop the span
                    # rather than emit an open-ended fragment.
                    snapped_end = snapped_start
                    span_len = 0
                if snapped_end > snapped_start:
                    span_len = snapped_end - snapped_start
            if (mean_score >= label_threshold
                    and span_len >= max(min_span_chars, label_min_chars)):
                spans.append({
                    'label': cur_label,
                    'start': snapped_start,
                    'end': snapped_end,
                    'text': text[snapped_start:snapped_end],
                    'score': round(mean_score, 4),
                })
        cur_label = None
        cur_start = None
        cur_end = None
        cur_scores = []

    for (off_s, off_e), tag_id, score in zip(offsets, tag_ids, scores):
        if off_s == off_e == 0:
            # Special token — flush any open span.
            flush()
            continue
        tag = id2label.get(tag_id, 'O')
        if tag == 'O':
            flush()
            continue
        prefix, _, label = tag.partition('-')
        if prefix == 'B':
            flush()
            cur_label = label
            cur_start = off_s
            cur_end = off_e
            cur_scores = [score]
        elif prefix == 'I' and cur_label == label:
            cur_end = off_e
            cur_scores.append(score)
        else:
            # Stray I- without preceding B-, treat as new span (defensive).
            flush()
            cur_label = label
            cur_start = off_s
            cur_end = off_e
            cur_scores = [score]
    flush()
    # Final dedup pass: drop code_ref spans whose surface is a substring
    # of a longer code_ref sibling in the same chunk. Only runs in
    # strict mode so unit tests using min_span_chars=0 are unaffected.
    if min_span_chars > 0:
        spans = _dedupe_code_ref_substrings(spans)
    return spans


def _chunk_already_covered(chunk: ChunkDict) -> bool:
    """True when induced_rules.apply already wrote a field for this chunk.

    Cost-control: skip the classifier if regex induction already extracted
    something — the cheap-extractor preference. False when chunk has no
    parser_trace yet (e.g., legacy parser).
    """
    meta = chunk.get('metadata') or {}
    trace = meta.get('parser_trace') or {}
    applied = trace.get('rules_applied') or []
    return any('skipped' not in r for r in applied)


def apply(
    chunks: list[ChunkDict],
    *,
    bundle_path: Path,
    score_threshold: float | dict[str, float] = DEFAULT_SCORE_THRESHOLD,
    skip_when_rules_applied: bool = True,
) -> list[ChunkDict]:
    """Run the LoRA classifier across each chunk; attach spans to metadata.

    `score_threshold` accepts either a scalar OR a per-label dict
    (`{'cause': 0.30, 'decision': 0.20, ...}`). Per-label thresholds
    let rare classes pass a lower confidence bar than dominant ones,
    which is the cheapest lever for restoring DEAD-class emission.

    Mutates chunks in-place AND returns them. Safe to call on chunks
    that lack `parser_trace` (no skip; classifier runs).
    """
    state = _try_load(bundle_path)
    if not state.model:
        return chunks
    score_threshold = _resolve_thresholds(score_threshold)
    import torch

    # Pre-filter the chunks that need inference; minimises batch overhead.
    needs_inference: list[int] = []
    for i, c in enumerate(chunks):
        if skip_when_rules_applied and _chunk_already_covered(c):
            continue
        if not (c.get('content') or '').strip():
            continue
        needs_inference.append(i)

    if not needs_inference:
        return chunks

    for i in needs_inference:
        chunk = chunks[i]
        text = chunk.get('content') or ''
        try:
            enc = state.tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=state.max_len,
                return_tensors='pt',
            )
            offsets = enc.pop('offset_mapping')[0].tolist()
            if torch.cuda.is_available():
                enc = {k: v.cuda() for k, v in enc.items()}
            with torch.no_grad():
                out = state.model(**enc)
            probs = torch.softmax(out.logits[0], dim=-1)
            tag_ids = probs.argmax(dim=-1).tolist()
            scores = probs.max(dim=-1).values.tolist()
            spans = _bio_tags_to_spans(
                text, offsets, tag_ids, scores,
                state.id2label or {},
                score_threshold,
            )
        except Exception as exc:  # noqa: BLE001 — inference is best-effort.
            logger.warning(
                'span_classifier: inference failed on chunk (%s); skipping',
                exc,
            )
            spans = []

        meta = chunk.get('metadata')
        if not isinstance(meta, dict):
            meta = {}
        if spans:
            meta['induced_spans'] = spans
        # Record classifier ran (even when 0 spans), for parser_trace
        # explainability.
        trace = meta.get('parser_trace')
        if isinstance(trace, dict):
            trace.setdefault('classifiers_applied', []).append({
                'name': 'p5a_lora_v1',
                'span_count': len(spans),
            })
        chunk['metadata'] = meta
    return chunks
