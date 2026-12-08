"""Pure reviewed-state values, separate from stored content and citation identity."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from daecore.memory.records.schema import MemoryRecord

# A memory_revision is this prefix and this many lowercase hexadecimal digits. The prefix names the format,
# so a token of any other format never matches.
REVISION_PREFIX = 'mrv2_'
REVISION_DIGITS = 32
_TOKEN = re.compile(rf'{REVISION_PREFIX}[0-9a-f]{{{REVISION_DIGITS}}}\Z')
_RETIREMENT_TOKEN = re.compile(r'rrv1_[0-9a-f]{64}\Z')
_BOOKKEEPING_FIELDS = frozenset({'updated_at'})
_BOOKKEEPING_METADATA = frozenset({'_daecore_imported_at'})


@dataclass(frozen=True)
class ObservedMemory:
    """One canonical record and the exact state token read with it.

    The token belongs to this observation, never to the persisted body or a
    source's citation identity. It grants no mutation or disclosure authority.
    """

    record: MemoryRecord
    memory_revision: str


class MemoryRevisionError(ValueError):
    """A reviewed-state token is missing, invalid or no longer matches."""

    retryable = False

    def __init__(self, code: str, message: str, *, field: str | None = None):
        super().__init__(message)
        self.code = code
        self.field = field


def replacement_exists(record_id: str) -> MemoryRevisionError:
    """The refusal of new replacement text that a stored memory already holds: taking over an existing
    memory is a named, reviewed choice, never a side effect of matching wording."""
    return MemoryRevisionError('replacement_exists', (
        f'This exact wording is already saved as {record_id}. To make that memory the replacement, pass it as '
        'replacement with its memory_revision in place of new_content; otherwise change the wording.'))


class RepairedMemoryReview(MemoryRevisionError):
    """The repair committed independently and the proposed edit was discarded."""

    def __init__(self, count):
        noun = 'memory' if count == 1 else 'memories'
        super().__init__('memory_changed', f'Daecore repaired retirement information for {count} {noun}. '
                        'The requested edit was discarded. Inspect the affected memory again before retrying.')


def require_revision_token(value: Any, *, field: str = 'memory_revision') -> str:
    """Validate an opaque token without normalizing, refreshing or shortening it."""
    if not isinstance(value, str) or _TOKEN.fullmatch(value) is None:
        raise MemoryRevisionError(
            'invalid_request',
            f'{field} must be the exact token returned with the memory you reviewed; '
            'inspect the memory and copy that token.', field=field,
        )
    return value


def require_retirement_revision(value: Any) -> str:
    """A readoption token is exact action data, never a shortened memory id."""
    if not isinstance(value, str) or _RETIREMENT_TOKEN.fullmatch(value) is None:
        raise MemoryRevisionError(
            'invalid_request',
            'retirement_revision must be the exact token returned with the retirement you reviewed; '
            'inspect the memory before deciding to readopt it.', field='retirement_revision',
        )
    return value


def retirement_revision(path: tuple[ObservedMemory, ...]) -> str:
    """Bind one ordered retirement path, including every instance and state.

    Each memory revision already binds its publication epoch. A restored store,
    a changed intermediate record or a later save of the same body changes this
    token even if the visible endpoint looks the same.
    """
    encoded = json.dumps(
        ['daecore-retirement-revision-v1', [(item.record.id, item.memory_revision) for item in path]],
        separators=(',', ':'),
    ).encode('utf-8')
    return 'rrv1_' + hashlib.sha256(encoded).hexdigest()


def require_exact_revisions(record_ids, values) -> dict[str, str]:
    """One exact token per explicitly reviewed participant, with no extra targets."""
    if not isinstance(values, Mapping) or set(values) != set(record_ids):
        raise MemoryRevisionError(
            'invalid_request',
            'Supply exactly the reviewed target tokens this operation requires, with no missing or additional IDs. '
            'Inspect those memories before deciding again.', field='targets',
        )
    return {record_id: require_revision_token(token) for record_id, token in values.items()}


def require_observed_revision(actual: str | None, expected: str | None) -> None:
    """An optional pinned read refuses substitution of another retained state."""
    if expected is not None and actual != require_revision_token(expected):
        raise MemoryRevisionError('memory_changed', 'This is no longer the reviewed memory state; '
                                  'read its bare id again before deciding on a new change.')


def semantic_state(payload: dict[str, Any]) -> str:
    """Canonical comparison of state an edit can depend on.

    Bookkeeping times do not invalidate a reviewed body. Authored metadata,
    notes, citations, origin, validity and source
    identity do. Unknown fields remain included so adding state cannot
    silently remove it from the concurrency check.
    """
    state = {key: value for key, value in payload.items() if key not in _BOOKKEEPING_FIELDS}
    metadata = state.get('metadata')
    if isinstance(metadata, dict):
        state['metadata'] = {key: value for key, value in metadata.items() if key not in _BOOKKEEPING_METADATA}
    # JSON distinguishes true from 1, unlike Python's container equality.
    return json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def memory_revision(*, epoch: str, record_id: str, incarnation_id: str, state_revision: int) -> str:
    """Bind an installation publication and a particular saved instance/state.

    The token keeps the digest's first 128 bits: far more than two states
    need to stay apart, and short enough to copy into every edit.
    """
    encoded = json.dumps(
        ['daecore-memory-revision-v1', epoch, record_id, incarnation_id, state_revision],
        ensure_ascii=False, separators=(',', ':'),
    ).encode('utf-8')
    return REVISION_PREFIX + hashlib.sha256(encoded).hexdigest()[:REVISION_DIGITS]
