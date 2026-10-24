"""Provenance for owned memory that came from another device's native memory.

Continuity transfer converts an old installation's Claude, Codex, and other
native ``imp_`` records into ordinary Daecore-owned ``mem_`` records. What
survives the move is a small, closed, bounded description of where the wording
came from: the product kinds, when the old device first and last saw it, and
how many old native records folded onto this one identity.

Nothing here is live source authority. Consent keys, source ids, source paths,
parser paths, workspace ids, and watcher state are deliberately absent: the
destination's own Claude and Codex installations are different sources that
enter the ordinary consent flow on their own. The shape is descriptive, so it
never creates a different rights class -- a converted record is corrected,
annotated, superseded, merged, tiered, and forgotten exactly like any other
owned memory.
"""
from __future__ import annotations

from typing import Any

from daecore.time_utils import format_time, parse_time

CONTINUITY_PROVENANCE_KEY = 'continuity_provenance'
"""Record metadata key carrying the converted-native description."""

CONTINUITY_NATIVE_RECORDS_KEY = 'continuity_native_records'
"""Native-row count carried by a creation or absorption event during transfer."""

CONTINUITY_TRANSFER_SUBTYPE = 'continuity-transfer'
"""Producer stamped on memory a continuity transfer minted from native memory.

It is an ordinary authored producer name. What binds it to real conversion is
the record validator: this producer requires the bounded provenance below, and
that provenance requires owned memory, so a record cannot claim the name
without carrying the description that explains it.
"""

CONTINUITY_PROVENANCE_SCHEMA = 1

CONTINUITY_PROVENANCE_FIELDS = frozenset({
    'schema_version', 'kinds', 'first_seen_at', 'last_seen_at', 'combined',
})

MAX_CONTINUITY_PROVENANCE_KINDS = 16
"""Distinct native product kinds one converted identity may name."""

_MAX_KIND_LENGTH = 64


def is_native_absorption(event: Any) -> bool:
    """Whether an event records only a received copy, without new author inputs.

    A copy is independent work for deletion eligibility. It changes continuity
    provenance, not the original author or workspace, so a selective inverse
    of an unrelated correction keeps that provenance without replaying it as
    a deliberate author assertion. Unknown or mixed metadata is not proof.
    """
    from daecore.memory.records.contracts import MemoryEventType

    metadata = event.metadata
    count = metadata.get(CONTINUITY_NATIVE_RECORDS_KEY)
    return (
        event.event_type is MemoryEventType.REINFORCED
        and set(metadata) == {CONTINUITY_NATIVE_RECORDS_KEY, 'lifecycle_credit'}
        and type(count) is int and count > 0
        and metadata['lifecycle_credit'] is False
    )


def validate_continuity_provenance(raw: object) -> dict[str, Any]:
    """Validate one converted-native description against the sole current shape."""

    if not isinstance(raw, dict) or set(raw) != CONTINUITY_PROVENANCE_FIELDS:
        raise ValueError(
            'continuity provenance must contain exactly schema_version, kinds, '
            'first_seen_at, last_seen_at, and combined'
        )
    if raw['schema_version'] != CONTINUITY_PROVENANCE_SCHEMA:
        raise ValueError(
            f'continuity provenance schema {raw["schema_version"]!r} is not '
            f'current ({CONTINUITY_PROVENANCE_SCHEMA})'
        )
    kinds = raw['kinds']
    if (
        not isinstance(kinds, list)
        or not kinds
        or len(kinds) > MAX_CONTINUITY_PROVENANCE_KINDS
        or any(
            type(kind) is not str
            or not kind
            or len(kind) > _MAX_KIND_LENGTH
            or kind != kind.strip()
            for kind in kinds
        )
        or list(kinds) != sorted(set(kinds))
    ):
        raise ValueError(
            'continuity provenance kinds must be a sorted, distinct, bounded '
            'list of native product kinds'
        )
    first_seen = parse_time(raw['first_seen_at'])
    last_seen = parse_time(raw['last_seen_at'])
    if first_seen is None or last_seen is None:
        raise ValueError('continuity provenance timestamps must be canonical UTC')
    if format_time(first_seen) != raw['first_seen_at'] or format_time(last_seen) != raw['last_seen_at']:
        raise ValueError('continuity provenance timestamps must use the canonical UTC format')
    if last_seen < first_seen:
        raise ValueError('continuity provenance last_seen_at cannot precede first_seen_at')
    if type(raw['combined']) is not int or raw['combined'] < 1:
        raise ValueError('continuity provenance combined must be a positive record count')
    return dict(raw)


def describe_continuity_provenance(
    provenance: dict[str, Any],
    *,
    converted: bool,
    show=None,
) -> str:
    """One plain sentence for inspection, recall, and agent-facing surfaces.

    ``show`` renders the two sighting times, stored text by default.
    """
    from daecore.time_utils import parse_time

    def seen(key: str) -> str:
        return provenance[key] if show is None else show(parse_time(provenance[key]))

    kinds = ', '.join(provenance['kinds'])
    combined = int(provenance['combined'])
    folded = (
        f' combined from {combined} native records,'
        if combined > 1
        else ''
    )
    subject = (
        'Owned memory converted from native memory on a previous device'
        if converted
        else 'Owned memory that also carries native history from a previous device'
    )
    return (
        f'{subject} ({kinds}):{folded} first seen '
        f'{seen("first_seen_at")}, last seen {seen("last_seen_at")}. '
        'It is ordinary owned memory here and can be annotated, superseded, '
        'merged, tiered, and forgotten.'
    )


def combine_continuity_provenance(existing: Any, added: Any) -> dict[str, Any]:
    """Fold a second bounded description onto one already carried, losing nothing.

    An owned memory that absorbed native duplicates on an earlier move keeps
    its earliest sighting, its latest sighting, every product kind, and the
    running total of native records it stands for.
    """
    from daecore.time_utils import format_time, parse_time

    older = validate_continuity_provenance(existing)
    newer = validate_continuity_provenance(added)
    kinds = sorted(set(older['kinds']) | set(newer['kinds']))
    if len(kinds) > MAX_CONTINUITY_PROVENANCE_KINDS:
        raise ValueError(
            f'continuity provenance cannot name more than '
            f'{MAX_CONTINUITY_PROVENANCE_KINDS} native product kinds'
        )
    first_seen = min(parse_time(older['first_seen_at']), parse_time(newer['first_seen_at']))
    last_seen = max(parse_time(older['last_seen_at']), parse_time(newer['last_seen_at']))
    return validate_continuity_provenance({
        'schema_version': CONTINUITY_PROVENANCE_SCHEMA,
        'kinds': kinds,
        'first_seen_at': format_time(first_seen),
        'last_seen_at': format_time(last_seen),
        'combined': older['combined'] + newer['combined'],
    })


__all__ = [
    'CONTINUITY_NATIVE_RECORDS_KEY',
    'CONTINUITY_PROVENANCE_FIELDS',
    'CONTINUITY_PROVENANCE_KEY',
    'CONTINUITY_PROVENANCE_SCHEMA',
    'CONTINUITY_TRANSFER_SUBTYPE',
    'MAX_CONTINUITY_PROVENANCE_KINDS',
    'combine_continuity_provenance',
    'describe_continuity_provenance',
    'is_native_absorption',
    'validate_continuity_provenance',
]
