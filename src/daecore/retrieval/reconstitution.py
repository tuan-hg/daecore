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
                # Best (lowest) position the group's components reached in the
                # shared cross-encoder order. A merged entry stands for all of
                # them, so it inherits the strongest one's rank; dropping the
                # field entirely made the whole group sort as unscored and land
                # behind every scored result of the other channel.
                'best_fused_rank': None,
                'chunk_id': result.get('chunk_id'),
                'chunk_ids': [],
                'qrel_target_id': result.get('qrel_target_id'),
                'qrel_target_ids': [],
                'date': result.get('date'),
                'title': result.get('title'),
                'source': result.get('source'),
                'source_path': result.get('source_path'),
                'section_path': base,
                'content_type': result.get('content_type'),
                'content_types': result.get('content_types'),
                'origin': result.get('origin'),
                'origin_subtype': result.get('origin_subtype'),
                'standing': result.get('standing'),
                'governance': result.get('governance'),
                'corpus_state': result.get('corpus_state'),
                'facet_confidence': result.get('facet_confidence'),
                # Per-section temporal stamp — carried so a reconstituted hit
                # keeps its date for timeline ordering (same source_path+base
                # → same document → same corpus_date).
                'corpus_date': result.get('corpus_date'),
            }
        chunk_id = result.get('chunk_id')
        if chunk_id and chunk_id not in groups[key]['chunk_ids']:
            groups[key]['chunk_ids'].append(chunk_id)
        qrel_target_id = result.get('qrel_target_id')
        if qrel_target_id and qrel_target_id not in groups[key]['qrel_target_ids']:
            groups[key]['qrel_target_ids'].append(qrel_target_id)
        text = result.get('text') or ''
        title = result.get('title') or ''
        if title and text.startswith(title + '\n'):
            text = text[len(title) + 1:].lstrip('\n')
        groups[key]['bullets'][label] = text
        fused_rank = result.get('fused_rank')
        if fused_rank is not None:
            best_rank = groups[key]['best_fused_rank']
            if best_rank is None or int(fused_rank) < best_rank:
                groups[key]['best_fused_rank'] = int(fused_rank)
        score = result.get('score')
        if isinstance(score, int | float):
            best = groups[key]['best_score']
            if not isinstance(best, int | float) or score > best:
                groups[key]['best_score'] = score
                groups[key]['chunk_id'] = result.get('chunk_id')
                groups[key]['qrel_target_id'] = result.get('qrel_target_id')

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
        merged_result = {
            'text': merged_text,
            'chunk_id': group['chunk_id'],
            'chunk_ids': list(group['chunk_ids']),
            'qrel_target_id': group['qrel_target_id'],
            'qrel_target_ids': list(group['qrel_target_ids']),
            'source': group['source'],
            'source_path': group['source_path'],
            'section_path': group['section_path'],
            'date': group['date'],
            'title': group['title'],
            'content_type': group['content_type'],
            'content_types': group['content_types'],
            'origin': group['origin'],
            'origin_subtype': group['origin_subtype'],
            'standing': group['standing'],
            'governance': group['governance'],
            'corpus_state': group['corpus_state'],
            'facet_confidence': group['facet_confidence'],
            'corpus_date': group['corpus_date'],
            'score': group['best_score'],
        }
        # Absent on the single-channel path, where nothing assigns a fused
        # rank — stay silent there rather than inventing a null.
        if group['best_fused_rank'] is not None:
            merged_result['fused_rank'] = group['best_fused_rank']
        merged.append((group_first_rank[key], merged_result))

    combined = passthrough + merged
    combined.sort(key=lambda item: item[0])
    return [result for _, result in combined]
