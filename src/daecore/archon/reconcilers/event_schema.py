"""EventSchemaReconciler wrapper over the SemConv event verifier.

The semconv layer ships :mod:`daecore.observability.semconv` (event-name
registry + payload checks) + ``daecore verify events`` (CI lint +
runtime drop-on-unknown). This reconciler is the thin wrapper: read the
event-verifier report and emit a typed :class:`ReconcilerEvaluation`.

Persistent runtime drift (≥3 same unknown name in 24h) escalates as
``REPAIR_BLOCKED_EXTERNAL`` so an operator extends the registry.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)


class EventSchemaReconciler(ReconcilerBase):
    reconciler_id = 'EventSchemaReconciler'
    catalog_categories = ('archon_bus',)
    cadence = ReconcilerCadence.EVENT_DRIVEN

    DEFAULT_PERSISTENT_DRIFT_THRESHOLD = 3
    """Same unknown event name appearing >= N times → upstream-patch surface."""

    def __init__(
        self,
        *,
        report_supplier: Callable[[], Any] | None = None,
        persistent_drift_threshold: int = DEFAULT_PERSISTENT_DRIFT_THRESHOLD,
    ):
        # ``report_supplier`` is a zero-arg callable returning an object
        # with an ``issues`` attribute — typically
        # :class:`EventVerificationReport`. Tests pass a stub.
        self._supplier = report_supplier
        self._threshold = int(persistent_drift_threshold)

    def set_supplier(self, supplier: Callable[[], Any]) -> None:
        self._supplier = supplier

    def evaluate(self) -> ReconcilerEvaluation:
        if self._supplier is None:
            return self._evaluation(
                ReconcilerState.NOT_OBSERVING,
                detail='no verify-events report supplier wired; not observing',
            )
        report = self._supplier()
        issues = getattr(report, 'issues', None)
        if issues is None:
            issues = report.get('issues') if isinstance(report, dict) else []
        if not issues:
            return self._evaluation(ReconcilerState.IN_SYNC)
        # Count unknown-event-name issues to detect persistent drift.
        unknown_counts: dict[str, int] = {}
        unknowns: list[dict[str, Any]] = []
        all_issues: list[dict[str, Any]] = []
        for issue in issues:
            code = getattr(issue, 'code', None) or (issue.get('code') if isinstance(issue, dict) else None)
            name = getattr(issue, 'event_name', None) or (issue.get('event_name') if isinstance(issue, dict) else None)
            entry = {'code': code, 'event_name': name}
            all_issues.append(entry)
            if code == 'unknown_event_name' and name:
                unknown_counts[name] = unknown_counts.get(name, 0) + 1
                unknowns.append(entry)
        persistent = [
            name for name, n in unknown_counts.items()
            if n >= self._threshold
        ]
        if persistent:
            return self._evaluation(
                ReconcilerState.REPAIR_BLOCKED_EXTERNAL,
                drift_evidence={
                    'persistent_unknown_names': persistent,
                    'counts': unknown_counts,
                },
                detail=(
                    f'{len(persistent)} unknown event name(s) recurring '
                    f'≥{self._threshold}× — SemConv registry extension required'
                ),
            )
        return self._evaluation(
            ReconcilerState.DRIFT_DETECTED,
            drift_evidence={'issues': all_issues},
            detail=f'{len(all_issues)} SemConv validation issue(s)',
        )


__all__ = ['EventSchemaReconciler']
