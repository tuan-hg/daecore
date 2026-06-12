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


def format_lessons_style(label: str, results: list[dict]) -> list[str]:
    """Bullet-list rendering used by lessons-shaped sources."""
    if not results:
        return []
    parts = [f"## Relevant {label} ({len(results)} matches)\n"]
    for r in results:
        parts.append(
            f"- [{score_str(r)}] ({r.get('type', '?')}, {r.get('date', '?')}): "
            f"{wrap_excerpt(r['text'], r.get('source_path'))}"
        )
        evidence = format_evidence_line(r)
        if evidence:
            parts.append(f"  `{evidence}`")
    return parts


def format_errors_style(label: str, results: list[dict]) -> list[str]:
    """Compact rendering for reconstituted errors entries."""
    if not results:
        return []
    parts = [f"## Relevant {label} ({len(results)} matches)\n"]
    for r in results:
        preview = r['text'][:300]
        parts.append(
            f"- [{score_str(r)}] ({r.get('date', '?')} -- {r.get('title', '?')}): "
            f"{wrap_excerpt(preview + '...', r.get('source_path'))}"
        )
        evidence = format_evidence_line(r)
        if evidence:
            parts.append(f"  `{evidence}`")
    return parts


def format_memory_results(label: str, items: list[dict]) -> list[str]:
    """Render generated-memory items returned by `retrieve_memory_context`.

    Memory items carry `memory_id`, `tier`, `state`, `lifecycle_score`,
    `authority_score`, and `composite_score` instead of the corpus-style
    `chunk_id`/`source_path` shape. Authority is signalled in the suffix line
    so agents can weigh memory against canonical evidence.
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
        # `score` here is the raw similarity; `composite_score` adds
        # authority + lifecycle. Agents care about composite for ranking.
        composite = item.get('composite_score')
        score_token = (
            f"{composite:.2f}" if isinstance(composite, int | float)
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
        if isinstance(lifecycle, int | float):
            suffix_bits.append(f"lifecycle_score={lifecycle:.3f}")
        if isinstance(authority, int | float):
            suffix_bits.append(f"authority_score={authority:.3f}")
        parts.append(f"`{' '.join(suffix_bits)}`")
        parts.append('')
    return parts
