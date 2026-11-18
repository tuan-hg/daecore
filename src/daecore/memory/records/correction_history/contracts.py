"""The kinds of correction decisions and their stored evidence."""
from __future__ import annotations

from enum import Enum


class CorrectionHistoryError(ValueError):
    """Retained facts cannot establish one complete correction occurrence."""
    code = 'correction_history_conflict'


class CorrectionVerificationLimit(CorrectionHistoryError):
    """Proving a write would exceed the bounded work allowed inside its transaction."""
    code = 'correction_history_limit'


_PROVENANCE_FIELDS = ('producer_history', 'corroboration_origins')


class WinnerDisposition(str, Enum):
    NONE = 'none'
    CREATED = 'created'
    REUSED_CURRENT = 'reused_current'
    REOPENED_RETIRED = 'reopened_retired'
