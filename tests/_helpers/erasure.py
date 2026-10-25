"""Test builders for completed encrypted erasure requests."""
from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta

from daecore.memory.canonical.erasure_ledger import (
    ErasureAuthority,
    ErasureRequest,
    ErasureTarget,
)
from daecore.memory.records.succession import SuccessionEndpoint


def seal_erasure(
    authority: ErasureAuthority,
    targets: Iterable[ErasureTarget],
    *,
    request_id: str,
    at: datetime,
    successions: dict[str, SuccessionEndpoint] | None = None,
) -> int:
    """Create, commit, and close one request through the real authority."""

    ordered = tuple(targets)
    request = ErasureRequest(
        request_id=request_id,
        scope_kind='all',
        scope_label=None,
        record_count=len(ordered),
        direct_match_count=len(ordered),
        shared_origin_count=0,
        quarantined_count=0,
        unattributable_held_count=0,
        status='pending',
        created_at=at - timedelta(hours=24),
        execute_after=at,
    )
    authority.create_request(request, ordered)
    executing, committed_targets = authority.begin_execution(request_id, at=at, successions=successions)
    assert committed_targets == ordered
    authority.complete_request(request_id, at=at)
    assert executing.generation is not None
    return executing.generation
