"""Shared wording for destructive-operation rollback failure paths."""
from __future__ import annotations


def rollback_preserved_message(
    action: str,
    failure: BaseException,
    rollback_exc: BaseException,
    snapshot_path,
) -> str:
    """One message shape for 'rollback failed; snapshot preserved' faults.

    Every destructive replacement path (checkpoint restore, continuity-transfer
    publication) reports the preserved recovery-snapshot path through this formatter so
    operators and runbooks can rely on a single wording, and a fix to the
    preserve-on-double-failure behavior lands everywhere at once.
    """
    return (
        f'{action} failed ({failure}); rollback also failed ({rollback_exc}); '
        f'recovery snapshot preserved at {snapshot_path}'
    )


__all__ = ['rollback_preserved_message']
