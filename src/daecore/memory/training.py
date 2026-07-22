"""Training-signal export for generated Daecore memory records."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any

from daecore.memory.schema import MemoryRecord, MemoryState

MEMORY_TRAINING_SCHEMA_VERSION = 3
HARD_NEGATIVE_STATES = {
    MemoryState.EXPIRED,
    MemoryState.QUARANTINED,
    MemoryState.SUPERSEDED,
}


def _split_for(memory_id: str, *, seed: int, validation_fraction: float, holdout_fraction: float) -> str:
    digest = hashlib.sha256(f'{seed}:{memory_id}'.encode()).hexdigest()
    bucket = int(digest[:12], 16) / float(0xFFFFFFFFFFFF)
    if bucket < holdout_fraction:
        return 'holdout'
    if bucket < holdout_fraction + validation_fraction:
        return 'validation'
    return 'train'


def _metadata_flags(record: MemoryRecord) -> list[str]:
    return sorted(str(key) for key, value in record.metadata.items() if value)


def _is_validated_positive(record: MemoryRecord) -> bool:
    if record.state not in {MemoryState.ACTIVE, MemoryState.CANDIDATE, MemoryState.DECAYED}:
        return False
    return bool(record.validated_use_count or record.successful_use_count)


def _is_unvalidated_candidate(record: MemoryRecord) -> bool:
    return (
        record.state == MemoryState.CANDIDATE
        and not record.validated_use_count
        and not record.successful_use_count
    )


def _edge_index(store) -> dict[str, list[dict[str, Any]]]:
    edges_by_record: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in store.list_edges():
        payload = {
            'edge_id': edge.id,
            'other_memory_id': edge.target_id,
            'edge_type': edge.edge_type.value,
            'weight': edge.weight,
            'activation_count': edge.activation_count,
        }
        edges_by_record[edge.source_id].append(payload)
        reverse_payload = dict(payload)
        reverse_payload['other_memory_id'] = edge.source_id
        edges_by_record[edge.target_id].append(reverse_payload)
    return edges_by_record


def _event_counts(store) -> dict[str, Counter[str]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for event in store.list_events():
        counts[event.record_id][event.event_type.value] += 1
    return counts


def _base_example(
    record: MemoryRecord,
    *,
    label: str,
    reason: str,
    split_seed: int,
    validation_fraction: float,
    holdout_fraction: float,
    source_event_counts: Counter[str],
    edges: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        'schema_version': MEMORY_TRAINING_SCHEMA_VERSION,
        'label': label,
        'split': _split_for(
            record.id,
            seed=split_seed,
            validation_fraction=validation_fraction,
            holdout_fraction=holdout_fraction,
        ),
        'query': record.content,
        'text': record.content,
        # The query IS the record body, so a row in this export can never
        # serve as retrieval-ranking ground truth: hit@k against a query
        # copied from the target is tautological. Machine-readable so a
        # downstream memory-ranking eval fails closed instead of silently
        # inheriting these rows as qrels.
        'ranking_truth': False,
        'query_origin': 'self_content',
        'memory_id': record.id,
        'tier': record.tier.value,
        'state': record.state.value,
        'type': record.type,
        'types': list(record.types),
        'workspace_id': record.workspace_id,
        'facet_confidence': record.facet_confidence,
        'strength': record.strength,
        'recall_count': record.recall_count,
        'successful_use_count': record.successful_use_count,
        'validated_use_count': record.validated_use_count,
        'conflict_count': record.conflict_count,
        'metadata_flags': _metadata_flags(record),
        'source_event_counts': dict(sorted(source_event_counts.items())),
        'edge_ids': [edge['edge_id'] for edge in edges],
        'linked_memory_ids': sorted({*record.linked_memory_ids, *(edge['other_memory_id'] for edge in edges)}),
        'reason': reason,
    }


def _manifest(
    examples: list[dict[str, Any]],
    *,
    store,
    excluded_counts: Counter[str],
    split_seed: int,
    validation_fraction: float,
    holdout_fraction: float,
) -> dict[str, Any]:
    label_counts = Counter(example['label'] for example in examples)
    split_counts = Counter(example['split'] for example in examples)
    tier_counts = Counter(example['tier'] for example in examples)
    state_counts = Counter(example['state'] for example in examples)
    return {
        'format': 'daecore-memory-training-dataset',
        'intended_use': 'retriever_or_reranker_tuning',
        'example_count': len(examples),
        'label_counts': dict(sorted(label_counts.items())),
        'split_counts': dict(sorted(split_counts.items())),
        'tier_counts': dict(sorted(tier_counts.items())),
        'state_counts': dict(sorted(state_counts.items())),
        'edge_count': len(store.list_edges()),
        'excluded_counts': dict(sorted(excluded_counts.items())),
        'split_seed': split_seed,
        'validation_fraction': validation_fraction,
        'holdout_fraction': holdout_fraction,
    }


def build_training_dataset(
    store,
    *,
    split_seed: int = 0,
    validation_fraction: float = 0.20,
    holdout_fraction: float = 0.20,
) -> dict[str, Any]:
    """Build a manifest-backed dataset from validated memory lifecycle signals."""
    if validation_fraction < 0 or holdout_fraction < 0 or validation_fraction + holdout_fraction >= 1:
        raise ValueError('validation_fraction and holdout_fraction must be non-negative and sum to less than 1')

    by_id = {record.id: record for record in store.list_records(include_inactive=True)}
    event_counts = _event_counts(store)
    edges_by_record = _edge_index(store)
    excluded_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for record in by_id.values():
        if _is_unvalidated_candidate(record):
            excluded_counts['unvalidated_candidate'] += 1
            continue
        if record.metadata.get('overload') and not (record.validated_use_count or record.successful_use_count):
            excluded_counts['unvalidated_overload'] += 1
            continue
        if _is_validated_positive(record):
            examples.append(_base_example(
                record,
                label='positive',
                reason='validated_or_successfully_used',
                split_seed=split_seed,
                validation_fraction=validation_fraction,
                holdout_fraction=holdout_fraction,
                source_event_counts=event_counts[record.id],
                edges=edges_by_record[record.id],
            ))
            continue
        if record.state in HARD_NEGATIVE_STATES:
            query = by_id[record.superseded_by].content if record.superseded_by and record.superseded_by in by_id else record.content
            example = _base_example(
                record,
                label='hard_negative',
                reason=f'lifecycle_state:{record.state.value}',
                split_seed=split_seed,
                validation_fraction=validation_fraction,
                holdout_fraction=holdout_fraction,
                source_event_counts=event_counts[record.id],
                edges=edges_by_record[record.id],
            )
            example['query'] = query
            example['positive_memory_id'] = record.superseded_by
            examples.append(example)
            continue
        excluded_counts['insufficient_signal'] += 1

    examples.sort(key=lambda example: (example['split'], example['label'], example['memory_id']))
    return {
        'schema_version': MEMORY_TRAINING_SCHEMA_VERSION,
        'manifest': _manifest(
            examples,
            store=store,
            excluded_counts=excluded_counts,
            split_seed=split_seed,
            validation_fraction=validation_fraction,
            holdout_fraction=holdout_fraction,
        ),
        'examples': examples,
    }


def build_training_examples(store) -> list[dict[str, Any]]:
    """Return JSONL-compatible training examples for backward-compatible CLI use."""
    return build_training_dataset(store)['examples']
