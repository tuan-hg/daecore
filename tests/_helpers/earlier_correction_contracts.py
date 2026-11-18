"""Stored correction vocabulary used by the historical event decoder."""
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError

CORRECTION_OCCURRENCE_SCHEMA_VERSION = 2


REOPENED_INCARNATION_KEY = 'reopened_incarnation_id'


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
