"""What the running service says about live updates, and whether that needs a person."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from daecore import exception_text

_COUNTERS = ('queue_depth', 'inflight', 'dirty_scopes', 'blocked_scopes')


def read_watcher_evidence() -> tuple[bool, dict[str, Any], dict | None]:
    """Whether the service runs, its live updates, and its dated review counts, from one observation."""
    alive, review = False, None
    live_updates: dict[str, Any] = {
        'corpus': {'state': 'not_running'},
        'native_memory': {'state': 'not_running'},
    }
    try:
        from daecore.daemon.status import build_snapshot

        snapshot = build_snapshot()
        alive = bool(snapshot.get('alive'))
        review = snapshot.get('document_review')
        updates = snapshot.get('live_updates')
        if isinstance(updates, dict):
            live_updates = dict(updates)
        if snapshot.get('health_error'):
            live_updates['error'] = 'daemon health unavailable: ' + str(snapshot['health_error']).replace('_', ' ')
    except Exception as exc:  # noqa: BLE001 - persisted sources remain reportable
        live_updates['error'] = f'daemon health unavailable: {exception_text.reason(exc)}'
    return alive, live_updates, review


def pending_work_unknown(watcher: Mapping[str, Any], families: Collection[str], *, daemon_alive: bool) -> bool:
    """Whether no live observer can prove how much work waits for one of these families."""
    return bool(families) and not (daemon_alive and all(_counts_its_work(watcher.get(family)) for family in families))


def _counts_its_work(evidence: object) -> bool:
    return _is_active(evidence) and type(evidence.get('worker_running')) is bool and all(
        _counter(evidence, field) is not None for field in _COUNTERS)


def has_stalled(watcher: Mapping[str, Any], families: Collection[str]) -> bool:
    """Whether a live queue is stuck, as opposed to ordinary work in progress."""
    return any(_is_stuck(watcher[family]) for family in families if _is_active(watcher.get(family)))


def _is_stuck(evidence: Mapping[str, Any]) -> bool:
    waiting = (_counter(evidence, 'queue_depth') or 0) + (_counter(evidence, 'dirty_scopes') or 0)
    # A given-up file stays stale until it changes again or its workspace is
    # rebuilt; an unread record of them may name more.
    return bool(_counter(evidence, 'blocked_scopes')) or waiting > 0 and evidence.get('worker_running') is False


def _is_active(evidence: object) -> bool:
    return isinstance(evidence, dict) and evidence.get('state') == 'active'


def _counter(evidence: Mapping[str, Any], field: str) -> int | None:
    value = evidence.get(field)
    return value if type(value) is int and value >= 0 else None


__all__ = ['has_stalled', 'pending_work_unknown', 'read_watcher_evidence']
