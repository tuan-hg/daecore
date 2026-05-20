"""Post-processing pipeline for BIO-predicted span candidates.

After the BIO collapse loop accumulates a candidate (label, start, end,
constituent token scores), each candidate passes through this pipeline
before being emitted as a span dict. The pipeline applies in sequence:

Snap-to-word-boundary — walks the raw tokenizer offsets outward to the
nearest whitespace/punctuation, using path-aware matching for code_ref
spans so that slashes/dots/hyphens are treated as internal rather than
boundary characters.

Trailing-field-key cleanup — strips a trailing ``\\nfield:`` suffix that
the model emits when a span overshoots into the next YAML/record key.

code_ref punctuation trimming — strips leading/trailing backticks,
commas, periods, and whitespace-plus markers from code_ref spans only;
these are real content for prose labels.

Prose-preposition strip — removes leading prepositions (``at``, ``in``,
``see``, ...) that the path-aware snap walks into for code_ref spans.

Path-prefix anchor — if a code_ref span looks like a bare filename (has
an extension but no ``/``), extend left through any preceding path
components to recover the full relative path.

Per-label validity gates — label-specific checks that drop spans that
match the label name but fail a domain plausibility test: causal
connective for cause, temporal marker for outcome, leading action verb
for fix, token-count floor for rationale/decision/outcome/fix.

Sentence extension (left and right) — for rationale/decision/outcome,
extends boundaries to the nearest sentence terminator so the span
carries a complete predicate rather than a mid-clause fragment.

Score and length floor — drops the candidate if mean token score is
below the resolved per-label threshold, or if the resulting span is
shorter than the per-label minimum character count.

The public entry point is ``postprocess_candidate``. The BIO loop in
``span_classifier`` calls it once per accumulated candidate and appends
the returned dict when it is not ``None``.
"""
from __future__ import annotations

import re

DEFAULT_SCORE_THRESHOLD = 0.30
"""Module-local alias; the authoritative copy lives in span_classifier."""

_WORD_RE = re.compile(r'\w')
# Path-aware: extends through hyphens, dots, slashes, underscores so a
# span like `api/src/.../foo-bar.ts` survives intact. Used only for
# `code_ref` because applying it to prose labels (cause/fix/etc) lets
# them sweep into adjacent code references and corrupt the span.
_PATH_RE = re.compile(r'[\w./\-]')
# Trailing-field-key cleanup: spans that sweep past their semantic end
# into the next YAML/structured field. Matches both `\nverified_by:`
# and `\nverified_by` (no colon) — the model emits both shapes. The
# `{2,}` length floor prevents stripping short conjunctions like `to`.
_TRAILING_FIELD_RE = re.compile(
    r'\n+[ \t]*\w[\w_-]{2,}:?[ \t]*\Z',
)
# Markdown-punctuation crust on code_ref spans: backticks, commas,
# trailing periods, and ` +` markers leak in from prose context around
# inline code. Strip these only from `code_ref` because they're real
# content elsewhere (e.g. trailing period in a `cause` sentence).
_CODE_REF_TRIM_RE = re.compile(r'^[`,.\s+]+|[`,.\s+]+\Z')

# Causal-connective gate: a `cause` span must carry one of these
# phrases to qualify. Without it the model tends to grab mid-clause
# fragments that aren't grounded root-cause statements. v5 narrows
# the match window to the first 60 characters of the span — the
# connective should anchor the cause statement, not appear buried in
# a longer sentence about something else.
_CAUSAL_CONNECTIVE_RE = re.compile(
    r'\b(because|due to|caused by|caused the|since|as a result|'
    r'the failure was|root cause|issue:|symptom:|stemmed from|'
    r'led to|resulted in|owing to|when it (?:was|tried|attempted))\b',
    re.IGNORECASE,
)
# Outcome temporal-marker gate: an `outcome` span must indicate
# an observed result after a change — not pre-change justification.
# v5 introduces this gate after 0/2 outcome precision in v4
# adjudication (both spans were rationale, not outcome).
_OUTCOME_TEMPORAL_RE = re.compile(
    r'\b(after|observed|resulted in|led to|post[-\s]?change|'
    r'now|once|measured|reported|crashed|outage|fine|penalty|'
    r'breach|incident|exposure)\b',
    re.IGNORECASE,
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
_FIX_LEADING_VERB_RE = re.compile(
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
    re.IGNORECASE,
)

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
_CODE_REF_LEADING_PROSE_RE = re.compile(
    r'^(at|in|into|of|to|from|via|see)\s+', re.IGNORECASE,
)
# Path-anchor: if a code_ref span has a filename extension but no `/`
# inside it, look back in the chunk for `<path-with-slashes>/<basename>`
# and extend the span to include the full prefix.
_CODE_FILE_EXT_RE = re.compile(
    r'\.(?:ts|tsx|js|jsx|py|sql|md|json|yaml|yml|sh|toml)\Z',
)
_PATH_PREFIX_RE = re.compile(r'[\w./\-]+/\Z')


def _snap_to_word_boundary(
    text: str, start: int, end: int, *, label: str | None = None,
) -> tuple[int, int]:
    """Adjust span boundaries to the nearest whitespace or punctuation.

    The distilbert subword tokenizer produces offsets like (8, 12) that
    cut words mid-stem. Walk outward from ``start`` to the last preceding
    non-word char (+1), and outward from ``end`` to the next non-word
    char. For ``code_ref`` spans, walk through dots/slashes/hyphens too —
    file paths and method chains carry those as internal characters
    rather than terminators.

    Edge cases: an all-word string with no boundaries keeps the caller's
    start/end. A boundary already at a non-word char produces no change.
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


def _dedupe_code_ref_substrings(spans: list[dict]) -> list[dict]:
    """Drop redundant code_ref spans in the same chunk.

    Two failure modes get collapsed. Same-text duplicates occur when the
    chunk mentions a filename at multiple positions and the model emits a
    separate span for each; adjudicators count these as duplicates because
    the surface text is identical. Substring-of-longer duplicates occur
    when a bare filename is emitted alongside its full path
    (``journal-entry.entity.ts`` AND
    ``api/src/.../journal-entry.entity.ts``).

    The same-text sweep collapses by identical text, keeping the earliest
    start position so re-runs are stable. The substring sweep then drops
    shorter-text spans whose text is fully contained in a longer surviving
    span's text.
    """
    code_refs = [s for s in spans if s['label'] == 'code_ref']
    others = [s for s in spans if s['label'] != 'code_ref']
    if len(code_refs) < 2:
        return spans
    # Same-text collapse: keep earliest by start position.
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


def postprocess_candidate(
    text: str,
    label: str,
    start: int,
    end: int,
    token_scores: list[float],
    score_threshold: float | dict[str, float],
    min_span_chars: int,
) -> dict | None:
    """Apply the full postprocess pipeline to a BIO-accumulated candidate.

    Returns a span dict ``{label, start, end, text, score}`` when the
    candidate survives all gates, or ``None`` when any gate rejects it.

    ``score_threshold`` is either a scalar or a per-label dict; labels
    absent from a dict fall back to ``DEFAULT_SCORE_THRESHOLD``.

    ``min_span_chars == 0`` is the unit-test mode: the prose-validity
    gates (causal connective, outcome temporal marker, fix leading verb,
    token-count floor, sentence extension) are skipped so tests that
    exercise raw BIO mechanics are not affected by the noise-floor guards
    that only make sense for real chunks.
    """
    if not token_scores:
        return None
    mean_score = sum(token_scores) / len(token_scores)

    # Resolve the per-label threshold.
    if isinstance(score_threshold, dict):
        label_threshold = score_threshold.get(label, DEFAULT_SCORE_THRESHOLD)
    else:
        label_threshold = score_threshold

    # Snap to word boundary BEFORE length check so a mid-word cut that
    # expands to a real word survives the length floor. code_ref uses
    # path-aware boundaries (dots/slashes/hyphens treated as internal).
    snapped_start, snapped_end = _snap_to_word_boundary(
        text, start, end, label=label,
    )

    # Strip a trailing `\nfield:` if the span swept into the next
    # structured-record key — frequent failure mode on YAML/record chunks.
    trailing_match = _TRAILING_FIELD_RE.search(text[snapped_start:snapped_end])
    if trailing_match:
        snapped_end = snapped_start + trailing_match.start()
        snapped_end = max(snapped_start, snapped_end)

    # code_ref-only: strip leading/trailing markdown punctuation
    # (backticks, commas, periods, ` +` markers) that leak from
    # inline-code prose context.
    if label == 'code_ref' and snapped_end > snapped_start:
        inner = text[snapped_start:snapped_end]
        lead = 0
        while lead < len(inner) and inner[lead] in '`,. \t+':
            lead += 1
        tail = 0
        while tail < len(inner) - lead and inner[-1 - tail] in '`,. \t+':
            tail += 1
        snapped_start += lead
        snapped_end -= tail
        snapped_end = max(snapped_start, snapped_end)

        # Strip a leading prose preposition that the snap walked into
        # ("at api/src/...", "in foo.ts").
        prose_match = _CODE_REF_LEADING_PROSE_RE.match(
            text[snapped_start:snapped_end],
        )
        if prose_match:
            snapped_start += prose_match.end()

        # Path-prefix anchor: if span looks like a bare filename
        # (extension present, no `/` inside), extend left through the
        # path components that precede it in the chunk.
        if snapped_end > snapped_start:
            inner = text[snapped_start:snapped_end]
            if '/' not in inner and _CODE_FILE_EXT_RE.search(inner):
                prefix_match = _PATH_PREFIX_RE.search(text[:snapped_start])
                if prefix_match:
                    snapped_start = prefix_match.start()

    span_len = snapped_end - snapped_start

    # `min_span_chars == 0` means caller wants raw BIO mechanics (unit
    # tests) — skip the prose-validity gates that only make sense for
    # real chunks.
    strict_mode = min_span_chars > 0

    label_min_chars = (
        _PER_LABEL_MIN_CHARS.get(label, min_span_chars)
        if strict_mode else min_span_chars
    )

    # Cause-label gate: must carry a causal connective in the first 60
    # characters of the span. Narrowing to 60 chars prevents a buried
    # connective deep in a longer sentence from qualifying the span.
    if strict_mode and label == 'cause':
        head = text[snapped_start:snapped_start + 60]
        if not _CAUSAL_CONNECTIVE_RE.search(head):
            return None

    # Outcome-label gate: require a temporal marker anywhere in the span.
    if strict_mode and label == 'outcome':
        if not _OUTCOME_TEMPORAL_RE.search(text[snapped_start:snapped_end]):
            return None

    # code_ref opaque-string filter: long alphanumeric runs with no
    # `/`, `.`, `-`, or `_` separator are typically opaque IDs (project
    # keys, hashes), not code references.
    if strict_mode and label == 'code_ref':
        inner = text[snapped_start:snapped_end]
        if len(inner) >= _CODE_REF_OPAQUE_MIN_LEN and not any(
            c in inner for c in '/.-_'
        ):
            return None

    # Token-count floor for rationale/decision/outcome/fix: short
    # fragments (3-4 words) carry a label-keyword without the supporting
    # clause and cluster in the noise/wrong_span verdicts.
    if (
        strict_mode
        and label in _PER_LABEL_MIN_TOKENS
        and snapped_end > snapped_start
    ):
        min_tokens = _PER_LABEL_MIN_TOKENS[label]
        if len(text[snapped_start:snapped_end].split()) < min_tokens:
            return None

    # Fix-label leading-verb gate: span must start with an action verb.
    # Spans starting with infinitives, noun phrases, or prepositions are
    # truncated boundaries that the model emits when it loses the leading
    # verb context.
    if strict_mode and label == 'fix' and snapped_end > snapped_start:
        if not _FIX_LEADING_VERB_RE.match(
            text[snapped_start:snapped_end].lstrip()
        ):
            return None

    # Left-boundary sentence extension for clause-shaped labels. The
    # model frequently fires mid-sentence with the subject outside the
    # span. Walk back to the previous sentence terminator so the span
    # carries the full predicate.
    if (
        strict_mode
        and label in {'rationale', 'decision', 'outcome'}
        and snapped_end > snapped_start
        and snapped_start > 0
        and text[snapped_start - 1] not in '.!?\n'
    ):
        lookback_start = max(0, snapped_start - 250)
        lookback_slice = text[lookback_start:snapped_start]
        term_iter = list(re.finditer(r'[.!?\n]', lookback_slice))
        if term_iter:
            last = term_iter[-1]
            snapped_start = lookback_start + last.end()
            while snapped_start < snapped_end and text[snapped_start] in ' \t':
                snapped_start += 1
        elif lookback_start == 0:
            # Span starts in the first 250 chars; the whole prefix is
            # the subject — include all of it.
            snapped_start = 0
        # else: no terminator and lookback truncated; leave as-is rather
        # than over-extend.
        span_len = snapped_end - snapped_start

    # Right-boundary sentence-completion gate for the same labels.
    if (
        strict_mode
        and label in {'rationale', 'decision', 'outcome'}
        and snapped_end > snapped_start
        and snapped_end < len(text)
        and text[snapped_end - 1] not in '.!?\n'
    ):
        lookahead = text[snapped_end:snapped_end + 200]
        term_match = re.search(r'[.!?\n]', lookahead)
        if term_match:
            snapped_end += term_match.end()
        else:
            # No terminator within lookahead — drop the span rather than
            # emit an open-ended fragment.
            return None
        if snapped_end > snapped_start:
            span_len = snapped_end - snapped_start

    span_len = snapped_end - snapped_start

    if mean_score >= label_threshold and span_len >= max(
        min_span_chars, label_min_chars
    ):
        return {
            'label': label,
            'start': snapped_start,
            'end': snapped_end,
            'text': text[snapped_start:snapped_end],
            'score': round(mean_score, 4),
        }
    return None
