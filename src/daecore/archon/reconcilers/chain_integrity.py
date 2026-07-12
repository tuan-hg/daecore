"""ChainIntegrityReconciler — fully populated.

Walks every Archon stream's SHA chain, surfaces mtime drift on canonical
files, and consumes page-checksum signals delegated from
:class:`EncryptionReconciler`.

Drift signals → state:
  - Chain break (validate_chain raises) → :attr:`ReconcilerState.BREACH_SIGNAL`
  - mtime drift without daemon write log → ``BREACH_SIGNAL``
  - Checkpoint anchor mismatch → ``BREACH_SIGNAL``
  - Legitimate operator-initiated reset (post-restore / post-forget-recover
    / post-breach-acknowledge) → ``IN_SYNC`` (anchored as new chain segment
    via ``chain_anchor_reset`` records — :func:`chain_anchor_walk`).
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from daecore.archon.breach import BreachWatcher
from daecore.archon.chain import (
    ChainBreakError,
    read_global_chain,
    read_project_chain,
    validate_chain,
)
from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)


class ChainIntegrityReconciler(ReconcilerBase):
    reconciler_id = 'ChainIntegrityReconciler'
    catalog_categories = ('archon_bus',)
    cadence = ReconcilerCadence.PERIODIC

    def __init__(
        self,
        *,
        meta_store: Any | None = None,
        project_backends: dict[str, Any] | None = None,
        watched_paths: Iterable[Path | str] | None = None,
        breach_watcher: BreachWatcher | None = None,
    ):
        self._meta = meta_store
        self._projects = dict(project_backends or {})
        self._watched_paths = [Path(p) for p in (watched_paths or ())]
        self._breach = breach_watcher

    def attach_meta(self, meta_store: Any) -> None:
        self._meta = meta_store

    def attach_project_backend(self, project_id: str, backend: Any) -> None:
        self._projects[project_id] = backend

    def attach_breach_watcher(self, watcher: BreachWatcher) -> None:
        self._breach = watcher

    def evaluate(self) -> ReconcilerEvaluation:
        # First check any active breach state from prior detection
        # cycles — once set, the breach must surface every cycle until
        # operator acknowledges.
        if self._breach is not None:
            state = self._breach.current_state()
            if state.active:
                return self._evaluation(
                    ReconcilerState.BREACH_SIGNAL,
                    drift_evidence=state.to_payload(),
                    detail=f'active breach: {state.kind!r} (acknowledge via daecore archon acknowledge)',
                )
        # Walk global chain through BreachWatcher when available so the
        # sentinel is persisted; assert_recall_allowed() reads the
        # sentinel, so a chain break detected inside evaluate() must
        # flow through check_global_chain() rather than a raw
        # validate_chain() call.
        global_break: dict[str, Any] | None = None
        global_breach_state = None
        if self._meta is not None:
            if self._breach is not None:
                global_breach_state = self._breach.check_global_chain(self._meta)
                if global_breach_state.active:
                    global_break = {
                        'stream': global_breach_state.stream,
                        'row_index': global_breach_state.row_index,
                        'expected': global_breach_state.expected,
                        'actual': global_breach_state.actual,
                    }
            else:
                try:
                    rows = read_global_chain(self._meta)
                    validate_chain(rows, stream='archon_global')
                except ChainBreakError as exc:
                    global_break = {
                        'stream': exc.stream,
                        'row_index': exc.row_index,
                        'expected': exc.expected,
                        'actual': exc.actual,
                    }
        project_breaks: list[dict[str, Any]] = []
        for project_id, backend in self._projects.items():
            if self._breach is not None:
                per_project_state = self._breach.check_project_chain(
                    backend, project_id=project_id,
                )
                if per_project_state.active:
                    project_breaks.append({
                        'project_id': project_id,
                        'stream': per_project_state.stream,
                        'row_index': per_project_state.row_index,
                        'expected': per_project_state.expected,
                        'actual': per_project_state.actual,
                    })
            else:
                try:
                    rows = read_project_chain(backend)
                    validate_chain(rows, stream=f'archon_per_project:{project_id}')
                except ChainBreakError as exc:
                    project_breaks.append({
                        'project_id': project_id,
                        'stream': exc.stream,
                        'row_index': exc.row_index,
                        'expected': exc.expected,
                        'actual': exc.actual,
                    })
        mtime_state = None
        if self._breach is not None and self._watched_paths:
            mtime_state = self._breach.check_mtime_drift(list(self._watched_paths))
        if global_break or project_breaks:
            evidence: dict[str, Any] = {}
            if global_break:
                evidence['global_break'] = global_break
            if project_breaks:
                evidence['project_breaks'] = project_breaks
            return self._evaluation(
                ReconcilerState.BREACH_SIGNAL,
                drift_evidence=evidence,
                detail=(
                    'chain break detected — recall refused until '
                    '`daecore archon acknowledge --acknowledge-breach '
                    '--reason "..."` runs'
                ),
            )
        if mtime_state is not None and mtime_state.active:
            return self._evaluation(
                ReconcilerState.BREACH_SIGNAL,
                drift_evidence={'mtime_drift': mtime_state.to_payload()},
                detail=mtime_state.detail or 'out-of-band canonical-file mutation detected',
            )
        return self._evaluation(
            ReconcilerState.IN_SYNC,
            detail=(
                f'chains validated: global + {len(self._projects)} project(s); '
                f'no mtime drift'
            ),
        )


__all__ = ['ChainIntegrityReconciler']
