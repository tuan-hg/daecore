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
    """Group `bullet_errors`-shaped sibling chunks into one merged result."""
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
                'date': result.get('date'),
                'title': result.get('title'),
                'source': result.get('source'),
                'source_path': result.get('source_path'),
                'section_path': base,
            }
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
            'source': group['source'],
            'source_path': group['source_path'],
            'section_path': group['section_path'],
            'date': group['date'],
            'title': group['title'],
            'score': group['best_score'],
        }))

    combined = passthrough + merged
    combined.sort(key=lambda item: item[0])
    return [result for _, result in combined]
