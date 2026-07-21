"""Markdown formatting helpers for Daecore MCP responses."""
from __future__ import annotations

import html

from daecore.agentic import format_evidence_line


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


def format_simple_results(label: str, results: list[dict]) -> list[str]:
    """Render facet-routed results. Every hit carries its memory class
    prominently — a written memory and a canonical doc answer the same
    query through one surface, and the reader must be able to weigh them
    by provenance at a glance. 'corpus' is the unmarked default; other
    classes are tagged in the heading and the suffix line."""
    if not results:
        return []
    parts = [f"## Relevant {label} ({len(results)} matches)\n"]
    for r in results:
        title = r.get('title') or r.get('section_path') or '?'
        score = score_str(r)
        memory_class = r.get('memory_class') or 'corpus'
        class_tag = f" [{memory_class}]" if memory_class != 'corpus' else ''
        parts.append(f"### [{score}]{class_tag} {title}")
        snippet = r.get('text') or ''
        parts.append(wrap_excerpt(snippet[:500], r.get('source_path')))
        suffix_bits = []
        if memory_class != 'corpus':
            suffix_bits.append(f"class={memory_class}")
            if r.get('memory_id'):
                suffix_bits.append(f"memory_id={r['memory_id']}")
        if r.get('lifecycle_state'):
            suffix_bits.append(f"lifecycle={r['lifecycle_state']}")
        evidence = format_evidence_line(r)
        if evidence:
            suffix_bits.append(evidence)
        if suffix_bits:
            parts.append(f"`{' '.join(suffix_bits)}`")
        parts.append('')
    return parts


def format_history_results(items: list[dict]) -> list[str]:
    """Render recall_history items: most-recently-modified first, each led by
    its last-modified timestamp and memory class.

    Recency (not relevance) is the ordering axis, so there is no score token.
    The timestamp is truncated to minute-granularity for readability; the full
    ISO value is preserved in the underlying item dict for callers that need it.
    """
    if not items:
        return []
    parts = [f"## Recent activity ({len(items)} items, newest first)\n"]
    for it in items:
        ts = (it.get('last_modified') or '?')[:16].replace('T', ' ')
        memory_class = it.get('memory_class') or 'corpus'
        title = it.get('title') or it.get('source_path') or '?'
        parts.append(f"### {ts} [{memory_class}] {title}")
        parts.append(wrap_excerpt((it.get('text') or '')[:400], it.get('source_path')))
        suffix = []
        if it.get('memory_id'):
            suffix.append(f"memory_id={it['memory_id']}")
        if it.get('lifecycle_state'):
            suffix.append(f"lifecycle={it['lifecycle_state']}")
        if suffix:
            parts.append(f"`{' '.join(suffix)}`")
        parts.append('')
    return parts


def format_memory_results(label: str, items: list[dict]) -> list[str]:
    """Render generated-memory items returned by `retrieve_memory_context`.

    Memory items carry `memory_id`, `tier`, `state`, `score` (the carried
    retrieval score in the rank-preserved order), `score_kind`,
    `lifecycle_score`, and `authority_score` instead of the corpus-style
    `chunk_id`/`source_path` shape. Items render in the carried retrieval
    order; authority and lifecycle are labels in the suffix line so agents
    can weigh memory against canonical evidence.
    """
    if not items:
        return []
    parts = [f"## Relevant {label} ({len(items)} matches)\n"]
    for item in items:
        memory_id = item.get('memory_id') or '?'
        tier = item.get('tier', '?')
        state = item.get('state', '?')
        lifecycle = item.get('lifecycle_score')
        authority = item.get('authority_score')
        score = item.get('score')
        score_token = (
            f"{score:.2f}" if isinstance(score, int | float)
            else score_str(item)
        )
        parts.append(f"### [{score_token}] memory:{memory_id} ({tier}, {state})")
        text = item.get('text') or ''
        parts.append(wrap_excerpt(text[:500], 'generated_memory'))
        suffix_bits = [
            f"tier={tier}",
            f"state={state}",
            "authority=generated_memory",
        ]
        if item.get('score_kind'):
            suffix_bits.append(f"score_kind={item['score_kind']}")
        if isinstance(lifecycle, int | float):
            suffix_bits.append(f"lifecycle_score={lifecycle:.3f}")
        if isinstance(authority, int | float):
            suffix_bits.append(f"authority_score={authority:.3f}")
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
