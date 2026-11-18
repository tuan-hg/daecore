"""Capture the state each correction needs to restore its participants."""
from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

from daecore.memory.records.authorship import author_chain
from daecore.memory.records.succession import SUCCESSION_KEY
from daecore.time_utils import format_time

from .contracts import _PROVENANCE_FIELDS

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord


def retirement_state(record: MemoryRecord) -> dict[str, Any]:
    """The effective validity fields, separate from a retained history occurrence."""
    return {'superseded_by': record.superseded_by,
            'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
            'closed_by': record.closed_by,
            SUCCESSION_KEY: record.succession.to_dict() if record.succession is not None else None}


def retirement_snapshot(record: MemoryRecord) -> dict[str, Any]:
    """Capture validity ownership and the bounded authorship it can displace.

    Notes, citations, body text and delivery bookkeeping are not overwritten
    when a target is restored, so they do not belong in this snapshot.
    """
    return {
        'incarnation_id': record.incarnation_id,
        **retirement_state(record),
        'authors': deepcopy(author_chain(record)),
        'first_recorded': {'created_at': format_time(record.created_at),
                           'carried': dict(record.correction_dates)},
    }


def winner_snapshot(record: MemoryRecord) -> dict[str, Any]:
    """Capture the replacement's prior validity, linked predecessors and provenance for its inverse."""
    return {
        **retirement_snapshot(record),
        'linked_memory_ids': list(record.linked_memory_ids),
        'provenance': {key: deepcopy(record.metadata[key]) for key in _PROVENANCE_FIELDS if key in record.metadata},
    }
