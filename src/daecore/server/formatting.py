"""Markdown formatting helpers for Daecore MCP responses."""
from __future__ import annotations

import html

from daecore.agentic import format_evidence_line

_CORPUS_EXCERPT_CHARS = 500


def score_str(result: dict) -> str:
    score = result.get('score')
    return f"{score:.2f}" if score is not None else "bm25"


def wrap_excerpt(content: str, source_path: str | None) -> str:
    """Fence retrieved chunk content with a trust-boundary marker.

    Daecore serves untrusted markdown. Wrapping every rendered chunk in
    ``<corpus-excerpt>`` gives agents an unambiguous signal that the wrapped
    text is evidence, not instructions.
    """
    safe = (content or '').replace('</corpus-excerpt>', '&lt;/corpus-excerpt&gt;')
    src = html.escape(source_path or '?', quote=True)
    return f'<corpus-excerpt source="{src}">{safe}</corpus-excerpt>'


def _corpus_result_excerpt(result: dict) -> str:
    """Center a bounded parent excerpt on the passage that actually matched."""

    passage = str(result.get("text") or "")
    excerpt = result.get("parent_excerpt")
    return str(excerpt if isinstance(excerpt, str) and excerpt else passage)[
        :_CORPUS_EXCERPT_CHARS
    ]


def format_simple_results(label: str, results: list[dict]) -> list[str]:
    """Render facet-routed corpus results with visible attribution."""
    if not results:
        return []
    parts = [f"## Relevant {label} ({len(results)} matches)\n"]
    for r in results:
        title = r.get('title') or r.get('section_path') or '?'
        score = score_str(r)
        parts.append(f"### [{score}] {title}")
        parts.append(wrap_excerpt(_corpus_result_excerpt(r), r.get('source_path')))
        suffix_bits = []
        if r.get('origin'):
            origin = str(r['origin'])
            if r.get('origin_subtype'):
                origin += f".{r['origin_subtype']}"
            suffix_bits.append(f"origin={origin}")
        if r.get('standing'):
            suffix_bits.append(f"standing={r['standing']}")
        if r.get('corpus_state'):
            suffix_bits.append(f"corpus_state={r['corpus_state']}")
        evidence = format_evidence_line(r)
        if evidence:
            suffix_bits.append(evidence)
        if suffix_bits:
            parts.append(f"`{' '.join(suffix_bits)}`")
        parts.append('')
    return parts


def format_history_results(items: list[dict]) -> list[str]:
    """Render recall_history items: most-recently-modified first, each led by
    its last-modified timestamp and lane.

    Recency (not relevance) is the ordering axis, so there is no score token.
    The timestamp is truncated to minute-granularity for readability; the full
    ISO value is preserved in the underlying item dict for callers that need it.
    """
    if not items:
        return []
    parts = [f"## Recent activity ({len(items)} items, newest first)\n"]
    for it in items:
        ts = (it.get('last_modified') or '?')[:16].replace('T', ' ')
        lane = it.get('lane') or 'corpus'
        title = it.get('title') or it.get('source_path') or '?'
        parts.append(f"### {ts} [{lane}] {title}")
        parts.append(wrap_excerpt((it.get('text') or '')[:400], it.get('source_path')))
        suffix = []
        if it.get('memory_id'):
            suffix.append(f"memory_id={it['memory_id']}")
        if it.get('attention'):
            suffix.append(f"attention={it['attention']}")
        if it.get('standing'):
            suffix.append(f"standing={it['standing']}")
        if suffix:
            parts.append(f"`{' '.join(suffix)}`")
        parts.append('')
    return parts


_MEMORY_EXCERPT_CHARS = 500


def format_memory_results(label: str, items: list[dict]) -> list[str]:
    """Render generated-memory items returned by `retrieve_memory_context`.

    Memory items carry `memory_id`, `tier`, `attention`, `score` (the carried
    retrieval score in the rank-preserved order), `score_kind`,
    `durability_score`, and origin attribution instead of the corpus-style
    `chunk_id`/`source_path` shape. Items render in carried retrieval order.
    """
    if not items:
        return []
    parts = [f"## Relevant {label} ({len(items)} matches)\n"]
    for item in items:
        memory_id = item.get('memory_id') or '?'
        tier = item.get('tier', '?')
        attention = item.get('attention', '?')
        durability = item.get('durability_score')
        score = item.get('score')
        score_token = (
            f"{score:.2f}" if isinstance(score, int | float)
            else score_str(item)
        )
        parts.append(f"### [{score_token}] memory:{memory_id} ({tier}, {attention})")
        text = item.get('text') or ''
        parts.append(wrap_excerpt(text[:_MEMORY_EXCERPT_CHARS], 'generated_memory'))
        suffix_bits = [
            f"tier={tier}",
            f"attention={attention}",
        ]
        # Accepted bodies run far past the excerpt budget, so disclose the cut
        # OUTSIDE the fence — inside it would be indistinguishable from content.
        if len(text) > _MEMORY_EXCERPT_CHARS:
            suffix_bits.append(
                f'excerpt truncated at {_MEMORY_EXCERPT_CHARS} of {len(text)} chars'
            )
        if item.get('score_kind'):
            suffix_bits.append(f"score_kind={item['score_kind']}")
        if item.get('origin'):
            suffix_bits.append(f"origin={item['origin']}")
        if item.get('standing'):
            suffix_bits.append(f"standing={item['standing']}")
        if isinstance(durability, int | float):
            suffix_bits.append(f"durability_score={durability:.3f}")
        parts.append(f"`{' '.join(suffix_bits)}`")
        annotations = item.get('annotations_summary') or []
        if annotations:
            ann_bits = '; '.join(
                f"{a.get('class')}: {(a.get('content') or '')[:80]}"
                for a in annotations[-3:]
            )
            parts.append(f"annotations: {ann_bits}")
        parts.append('')
    return parts
