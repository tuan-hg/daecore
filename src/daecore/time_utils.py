"""Canonical wall-clock helpers — tz-aware UTC now, ISO-8601 ``Z`` formatting.

Root leaf: any package (assurance, storage, server, memory) can take or render
a timestamp without acquiring a memory-schema dependency. Parsing lives in
:mod:`daecore.relay`, which validates the same timestamps in control-plane
records without importing this package.
"""
from __future__ import annotations

from datetime import UTC, datetime

from daecore.relay import parse_time


def utc_now() -> datetime:
    return datetime.now(UTC)


def format_time(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


__all__ = ['format_time', 'parse_time', 'utc_now']
