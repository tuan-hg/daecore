"""Owned cleanup composed with durable receipts and released-work collection.

Artifact ownership decides what may be removed. Audit recovery admits each
cleanup only after its predecessor's receipt is delivered. Unknown legacy
files, manual recovery trees, models, canonical state and history stay intact.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from daecore.operation_files import collection
from daecore.operation_files.results import WorkResult
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.paths import home as default_home

from . import _artifacts, _audit
from ._artifacts import PruneAction, PrunePlan


def plan_prune(
    home: Path, *, now: float | None = None, index_paths: Sequence[Path] = (),
) -> PrunePlan:
    """Preview owned release decisions without writing or provisioning state."""
    home = Path(home).absolute()
    planned = _artifacts.plan_owned(home, now=now, index_paths=index_paths)
    actions = PrunePlan((
        dataclasses.replace(action, preimage=_artifacts.preimage(action.path))
        for action in planned
    ), outcomes=planned.outcomes)
    removals, uninspected = collection.preview(home)
    actions.extend(PruneAction(removal.path, 'work_group', removal.reason, 0,
                               owner_home=home, work=removal, size_known=False) for removal in removals)
    actions.outcomes.extend(uninspected)
    return actions


def execute_prune(
    actions: Sequence[PruneAction], *, audit_path: Path | None = None,
    owner_collections: Sequence[tuple[Path, Callable[[], Iterable[WorkResult]]]] = (),
) -> dict:
    """Revalidate ownership, release policy and preimage under the owner's lease."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    destination = Path(audit_path) if audit_path is not None else default_home() / 'prune_audit.jsonl'
    return _audit.run(destination, lambda: _execute_actions(actions, owner_collections))


def _execute_actions(actions, owner_collections):
    results = list(actions.outcomes) if isinstance(actions, PrunePlan) else []
    results.extend(_artifacts.remove_owned([action for action in actions if action.work is None]))
    results.extend(collection.remove(action.owner_home, action.work) for action in actions
                   if action.work is not None and action.owner_home is not None)
    results.extend(_collect_owners(owner_collections))
    return results, {action.path: action for action in actions}


def collect_released_work(
    home: Path, *, index_paths: Sequence[Path] = (),
    owner_collections: Sequence[tuple[Path, Callable[[], Iterable[WorkResult]]]] = (),
) -> dict:
    """A short scheduler pass; canonical stores are never opened here."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    from daecore.storage.index.shared_generations import collect_shared_storage

    def collect():
        results = list(released_work(home))
        results.extend(_collect_owners(owner_collections))
        results.extend(_collect_owners((path, lambda path=path: collect_shared_storage(path)) for path in index_paths))
        return results, {}

    return _audit.run(Path(home) / 'prune_audit.jsonl', collect)


def released_work(home: Path) -> tuple[WorkResult, ...]:
    """Collect released files for an admitted, audited maintenance caller."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    from daecore._atomic_file import collect_publication_work

    work = Path(home) / 'work'
    return tuple(_collect_owners((
        (work, lambda: collection.collect(home)),
        (work, collect_publication_work),
    )))


def _collect_owners(owner_collections):
    for owner_path, collect in owner_collections:
        try:
            yield from collect()
        except Exception as exc:  # noqa: BLE001 - one owner failing is reported for retry; the rest still run
            yield WorkResult(owner_path, 'failed', f'cleanup owner: {exc}')


def collect_disposable(
    home: Path, *, index_paths: Sequence[Path] = (),
    owner_collections: Sequence[tuple[Path, Callable[[], Iterable[WorkResult]]]] = (),
) -> dict:
    """Run independent cleanup owners and report failures for bounded retry."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    home = Path(home).absolute()
    return _audit.run(home / 'prune_audit.jsonl', lambda: _collect_disposable(home, index_paths, owner_collections))


def _collect_disposable(home, index_paths, owner_collections):
    results = []
    actions = []
    try:
        planned = _artifacts.plan_maintained(home, index_paths)
        results.extend(planned.outcomes)
        actions = list(planned)
        results.extend(_artifacts.remove_owned(actions, previewed=False))
    except Exception as exc:  # noqa: BLE001 - one owner failing is reported for retry; the rest still run
        results.append(WorkResult(home, 'failed', f'artifact owner: {exc}'))
    results.extend(_collect_owners(owner_collections))
    try:
        results.extend(released_work(home))
    except Exception as exc:  # noqa: BLE001 - one owner failing is reported for retry; the rest still run
        results.append(WorkResult(home / 'work', 'failed', f'work owner: {exc}'))
    return results, {action.path: action for action in actions}


__all__ = ['PruneAction', 'PrunePlan', 'plan_prune', 'execute_prune', 'collect_disposable', 'collect_released_work', 'released_work']
