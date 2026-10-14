"""Shared typed readiness facts carried beside the human health report.

The server produces this user-content-free block and install consumes it.
Keeping the wire contract below both packages avoids making setup depend on
the server package merely to type the result of one MCP call.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HEALTH_READINESS_META_KEY = 'daecore/health-readiness'
HEALTH_READINESS_SCHEMA = 1

MEMORY_POSTURES = ('ready', 'locked', 'unavailable')
INDEX_POSTURES = ('ready', 'building', 'missing', 'unavailable')
_REQUIRED_KEYS = frozenset({'schema', 'memory', 'index', 'chunk_count'})


def _validate_values(memory: object, index: object, chunk_count: object) -> None:
    if memory not in MEMORY_POSTURES:
        raise ValueError(
            f'health reported unknown memory posture {memory!r}; expected one '
            f'of {", ".join(MEMORY_POSTURES)}'
        )
    if index not in INDEX_POSTURES:
        raise ValueError(
            f'health reported unknown index posture {index!r}; expected one '
            f'of {", ".join(INDEX_POSTURES)}'
        )
    if not isinstance(chunk_count, int) or isinstance(chunk_count, bool):
        raise ValueError(
            f'health reported a non-integer chunk_count {chunk_count!r}'
        )
    if chunk_count < 0:
        raise ValueError(f'health reported a negative chunk_count {chunk_count}')
    if memory == 'locked' and (index != 'unavailable' or chunk_count != 0):
        raise ValueError(
            f'health memory posture {memory!r} requires index posture '
            "'unavailable' and zero chunks"
        )
    if index in ('missing', 'unavailable') and chunk_count:
        raise ValueError(
            f'health reported {chunk_count} indexed chunks with index posture '
            f'{index!r}; the two cannot both be true'
        )


@dataclass(frozen=True, slots=True)
class HealthReadiness:
    """Schema-1 readiness facts, validated on both production and parsing."""

    memory: str
    index: str
    chunk_count: int

    def __post_init__(self) -> None:
        _validate_values(self.memory, self.index, self.chunk_count)

    @property
    def memory_usable(self) -> bool:
        return self.memory == 'ready'

    @property
    def index_populated(self) -> bool:
        return self.index == 'ready' and self.chunk_count > 0

    def as_metadata(self) -> dict[str, Any]:
        return {
            'schema': HEALTH_READINESS_SCHEMA,
            'memory': self.memory,
            'index': self.index,
            'chunk_count': self.chunk_count,
        }


def parse_health_readiness(payload: Any) -> HealthReadiness:
    """Validate one exact metadata block with an actionable diagnostic."""
    if payload is None:
        raise ValueError(
            f'health returned no {HEALTH_READINESS_META_KEY} metadata; the '
            'running Daecore predates structured readiness or is not the installed runtime'
        )
    if not isinstance(payload, dict):
        raise ValueError(
            f'{HEALTH_READINESS_META_KEY} metadata is '
            f'{type(payload).__name__}, expected an object'
        )
    keys = set(payload)
    missing = sorted(_REQUIRED_KEYS - keys)
    unexpected = sorted(keys - _REQUIRED_KEYS)
    if missing or unexpected:
        details = []
        if missing:
            details.append('missing key(s): ' + ', '.join(missing))
        if unexpected:
            details.append('unexpected key(s): ' + ', '.join(unexpected))
        raise ValueError(
            f'{HEALTH_READINESS_META_KEY} metadata has ' + '; '.join(details)
        )
    schema = payload['schema']
    if not isinstance(schema, int) or isinstance(schema, bool):
        raise ValueError(
            f'{HEALTH_READINESS_META_KEY} schema must be integer '
            f'{HEALTH_READINESS_SCHEMA}, got {schema!r}'
        )
    if schema != HEALTH_READINESS_SCHEMA:
        raise ValueError(
            f'{HEALTH_READINESS_META_KEY} metadata declares schema {schema!r}; '
            f'this install understands {HEALTH_READINESS_SCHEMA}'
        )
    memory = payload['memory']
    index = payload['index']
    chunk_count = payload['chunk_count']
    _validate_values(memory, index, chunk_count)
    return HealthReadiness(
        memory=memory,
        index=index,
        chunk_count=chunk_count,
    )


__all__ = [
    'HEALTH_READINESS_META_KEY',
    'HEALTH_READINESS_SCHEMA',
    'INDEX_POSTURES',
    'MEMORY_POSTURES',
    'HealthReadiness',
    'parse_health_readiness',
]
