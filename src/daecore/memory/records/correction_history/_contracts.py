"""Correction occurrence vocabulary, result record and retained event meaning."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from ..contracts import MemoryEventType

if TYPE_CHECKING:
    from ..schema import MemoryEvent


class CorrectionHistoryError(ValueError):
    """Retained facts cannot establish one complete correction occurrence."""


CORRECTION_OCCURRENCE_SCHEMA_VERSION = 2



CORRECTION_HISTORY_TYPES = frozenset({MemoryEventType.SUPERSEDED, MemoryEventType.CANCELED_CORRECTION})



REOPENED_INCARNATION_KEY = 'reopened_incarnation_id'



_PROVENANCE_FIELDS = ('producer_history', 'corroboration_origins')



class WinnerDisposition(str, Enum):
    NONE = 'none'
    CREATED = 'created'
    REUSED_CURRENT = 'reused_current'
    REOPENED_RETIRED = 'reopened_retired'



@dataclass(frozen=True)
class CorrectionOccurrence:
    correction_id: str
    mode: str
    targets: tuple[MemoryEvent, ...]
    winner_id: str | None
    winner_incarnation_id: str | None
    winner_disposition: WinnerDisposition | None
    winner_before: dict[str, Any] | None
    owned_event_ids: tuple[str, ...]
    header: MemoryEvent | None
    legacy: bool
    complete: bool
    canceled: bool



def correction_mode(metadata: dict) -> str:
    """Read current event meaning or the named retained legacy representation."""
    if 'mode' in metadata:
        mode = metadata['mode']
        if mode not in {'retire', 'replace', 'merge'}:
            raise CorrectionHistoryError('the correction mode is invalid')
        return mode
    if metadata.get('merge'):
        return 'merge'
    # Legacy erasure removed a winner key entirely; that does not prove that
    # the original action was a pure retirement.
    return ('retire' if 'winner_id' in metadata and metadata['winner_id'] is None
            and metadata.get('winner_erased') is not True else 'replace')
