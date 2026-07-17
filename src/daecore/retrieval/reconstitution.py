"""Shared retrieval-result reconstitution helpers."""
from __future__ import annotations

from typing import Any

BULLET_ORDER = {
    'Issue': 0,
    'Root Cause': 1,
    'Fix': 2,
    'Verification': 3,
    'Test Added': 4,
    'Reversal notes': 5,
}


def reconstitute_errors_entries(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group `dated_incidents`-shaped sibling chunks into one merged result."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    passthrough: list[tuple[int, dict[str, Any]]] = []
    seen_groups: set[tuple[str, str]] = set()
    group_first_rank: dict[tuple[str, str], int] = {}

    for rank, result in enumerate(results):
        section_path = result.get('section_path') or ''
        if ' :: ' not in section_path:
            passthrough.append((rank, result))
            continue
        base, label = section_path.split(' :: ', 1)
        label = label.strip()
        key = (result.get('source_path') or '', base)
        if key not in seen_groups:
            seen_groups.add(key)
            group_first_rank[key] = rank
            groups[key] = {
                'bullets': {},
                'best_score': result.get('score'),
                'chunk_id': result.get('chunk_id'),
                'chunk_ids': [],
                'date': result.get('date'),
                'title': result.get('title'),
                'source': result.get('source'),
                'source_path': result.get('source_path'),
                'section_path': base,
                # Facets are per-section (same source_path+base → same root),
                # so the first sibling's stamp applies to the merged entry.
                # Dropping them here would fail-open: a reconstituted hit under
                # a local/imported root would reach from_corpus_hit with no
                # authority and fire as canonical (pedigree-floor bypass).
                'content_type': result.get('content_type'),
                'lifecycle_state': result.get('lifecycle_state'),
                'authority': result.get('authority'),
                'facet_confidence': result.get('facet_confidence'),
                'action_vector': result.get('action_vector'),
                # Per-section temporal stamp — carried so a reconstituted hit
                # keeps its date for timeline ordering (same source_path+base
                # → same document → same corpus_date).
                'corpus_date': result.get('corpus_date'),
            }
        chunk_id = result.get('chunk_id')
        if chunk_id and chunk_id not in groups[key]['chunk_ids']:
            groups[key]['chunk_ids'].append(chunk_id)
        text = result.get('text') or ''
        title = result.get('title') or ''
        if title and text.startswith(title + '\n'):
            text = text[len(title) + 1:].lstrip('\n')
        groups[key]['bullets'][label] = text
        score = result.get('score')
        if isinstance(score, int | float):
            best = groups[key]['best_score']
            if not isinstance(best, int | float) or score > best:
                groups[key]['best_score'] = score
                groups[key]['chunk_id'] = result.get('chunk_id')

    merged: list[tuple[int, dict[str, Any]]] = []
    for key, group in groups.items():
        labels_sorted = sorted(
            group['bullets'].keys(),
            key=lambda label: BULLET_ORDER.get(label, 100),
        )
        body_parts = [group['bullets'][label] for label in labels_sorted]
        merged_text = (
            f"{group['title']}\n\n" + '\n\n'.join(body_parts)
            if group.get('title')
            else '\n\n'.join(body_parts)
        )
        merged.append((group_first_rank[key], {
            'text': merged_text,
            'chunk_id': group['chunk_id'],
            'chunk_ids': list(group['chunk_ids']),
            'source': group['source'],
            'source_path': group['source_path'],
            'section_path': group['section_path'],
            'date': group['date'],
            'title': group['title'],
            'content_type': group['content_type'],
            'lifecycle_state': group['lifecycle_state'],
            'authority': group['authority'],
            'facet_confidence': group['facet_confidence'],
            'action_vector': group['action_vector'],
            'corpus_date': group['corpus_date'],
            'score': group['best_score'],
        }))

    combined = passthrough + merged
    combined.sort(key=lambda item: item[0])
    return [result for _, result in combined]
