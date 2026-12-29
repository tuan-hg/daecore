"""Test builders for completed encrypted erasure requests."""
from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta

from daecore.memory.canonical.erasure_ledger import (
    ERASURE_LEDGER_FILENAME,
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


def full_ledger_checks(monkeypatch, *, during=None) -> list[str]:
    """Each full check a reader makes of a ledger from now on, seen as the SQL it runs.

    ``during`` runs once, inside the first of them.
    """
    from daecore.storage import database

    seen, waiting, open_database = [], [during] if during is not None else [], database.open_encrypted_db

    def opened(path, *args, mode='active', **kwargs):
        connection = open_database(path, *args, mode=mode, **kwargs)
        if mode != 'active' and path.name == ERASURE_LEDGER_FILENAME:
            def trace(sql):
                if 'quick_check' in sql:
                    seen.append(sql)
                    if waiting:
                        waiting.pop()()

            connection.set_trace_callback(trace)
        return connection

    monkeypatch.setattr(database, 'open_encrypted_db', opened)
    return seen
