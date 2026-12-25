"""Installation artifact owners, and the one cleanup pass that runs them."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CapacityPreparation[Plan]:
    """Before/after observations keep logical removal distinct from volume space."""

    before: Plan
    after: Plan
    sufficient: bool | None
    cleanup: dict | None = None

    @property
    def allowed(self) -> bool:
        return self.sufficient is True


def prepare_capacity[Plan](
    home: Path, *, inspect: Callable[[], Plan], fits: Callable[[Plan], bool | None],
    index_path: Path | None = None, initial: Plan | None = None,
) -> CapacityPreparation[Plan]:
    """On a proven shortfall, run eligible cleanup once and observe again.

    Cleanup uses only the caller's admitted authority and legal phase. Without
    it the shortfall remains a refusal. Unknown evidence alone never triggers
    deletion, and no files are reserved by a fit.
    """
    before = inspect() if initial is None else initial
    after, cleanup = before, None
    if fits(before) is False:
        cleanup = _reclaim_for_capacity(home, index_path=index_path)
        if cleanup is not None:
            after = inspect()
    return CapacityPreparation(before, after, fits(after), cleanup)


def _reclaim_for_capacity(home: Path, *, index_path: Path | None):
    from daecore.operations.context import OperationAuthorityError, current_operation_context
    from daecore.operations.contract import Authority, Effect, Initiator, Posture
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    current = current_operation_context()
    if current is None or not current.active or not current.descriptor.permits(Authority.RECOVERY_ARTIFACT, Effect.DESTROY):
        return None
    if current.descriptor.minimum_posture is Posture.OFFLINE and not current.offline_ready:
        # An offline caller has no exclusive lease yet. Admit ordinary cleanup
        # before its fence instead of weakening the frozen operation's phases.
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.INTERNAL):
            return reclaim_space(home, index_path=index_path)
    try:
        current.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    except OperationAuthorityError:
        # A snapshot may be prepared during an offline phase that forbids
        # deletion. Capacity refusal must not enlarge that parent's grant.
        return None
    return reclaim_space(home, index_path=index_path)


def prepare_model_capacity(config, *, initial=None):
    """Setup and update share the same model-space cleanup and remeasurement."""
    from daecore.inference.model_preparation import preparation_plan
    from daecore.paths import home

    return prepare_capacity(
        home(), inspect=lambda: preparation_plan(config), fits=lambda plan: plan.disk_sufficient,
        index_path=config.index_path, initial=initial,
    )


def incremental_cleanup_owners(home: Path, *, index_path: Path | None = None):
    """Released work, runtime retirement and small database steps shared by
    quick and full passes.

    Runtime retirement belongs here because an update usually cannot retire
    its predecessor while the old daemon is still exiting; the quick pass
    retires it within minutes instead of leaving gigabytes for a day."""
    from daecore.daemon.maintenance.completion import collect_completed_operation_work
    from daecore.daemon.relocation.copy import relocation_work_home
    from daecore.daemon.relocation.retirement import collect_relocation_artifacts
    from daecore.daemon.runtime_retirement import collect_runtime_artifacts
    from daecore.storage.index.shared_generations import collect_shared_storage

    return (
        (home / 'work', lambda: collect_completed_operation_work(home)),
        (home / 'runtime', lambda: collect_runtime_artifacts(home)),
        (relocation_work_home(), collect_relocation_artifacts),
        (index_path or home / 'index.db', lambda: collect_shared_storage(index_path or home / 'index.db')),
    )


def artifact_cleanup_owners(home: Path, *, index_path: Path | None = None):
    """Wire the bounded owners that every cleanup pass runs.

    This composition owns registration; each domain owns its deletion
    rules, and the janitor owns execution and durable audit delivery.
    """
    from daecore.backup.checkpoint.engine import collect_checkpoint_artifacts
    from daecore.daemon.runtime import lease_runtime_targets
    from daecore.daemon.update.artifacts import collect_update_artifacts
    from daecore.inference.model.cache import collect_model_artifacts
    from daecore.package_build import collect_core_wheels
    from daecore.package_install import PACKAGE_CACHE_NAME
    from daecore.paths import models_home
    from daecore.storage.index.generations.retention import collect_generation_artifacts
    from daecore.subprocesses import collect_failure_logs

    return (
        (index_path or home / 'index.db', lambda: collect_generation_artifacts(index_path or home / 'index.db')),
        *incremental_cleanup_owners(home, index_path=index_path),
        (home / 'recovery' / 'updates', lambda: collect_update_artifacts(home)),
        (home / 'update-errors', lambda: collect_failure_logs(home)),
        (home / 'recovery', lambda: collect_checkpoint_artifacts(home)),
        (home / 'core-wheels', lambda: collect_core_wheels(home)),
        (home / 'runtime' / PACKAGE_CACHE_NAME, lambda: _collect_package_cache(home)),
        (models_home(), lambda: collect_model_artifacts(runtime_targets=lease_runtime_targets)),
    )


def _collect_package_cache(home: Path):
    """Clean the package cache, of a GPU's packages too when the CPU beat that GPU here. A device change that runs now can
    be installing them, so then they wait."""
    from daecore.daemon.update.ownership import update_lock_path
    from daecore.held_lock import acquire_held_lock
    from daecore.inference.profile import cpu_timed_faster, load_speed_check, load_state
    from daecore.package_install import collect_package_cache

    check = load_speed_check(home)
    if check is None or check.stale or not cpu_timed_faster(load_state(home).record, check):
        return collect_package_cache(home)
    with acquire_held_lock(update_lock_path(home), purpose='package-cache-cleanup') or nullcontext() as alone:
        return collect_package_cache(home, lost_mode=check.mode if alone else None)


def reclaim_space(home: Path, *, index_path: Path | None = None) -> dict:
    """Run every cleanup owner once and return the janitor's report.

    The daemon's daily cleanup and a disk-space refusal share this pass, so
    both delete the same artifacts and append to the same ``prune_audit.jsonl``.
    """
    from daecore.storage.janitor import collect_disposable

    return collect_disposable(
        home, index_paths=(index_path,) if index_path else (),
        owner_collections=artifact_cleanup_owners(home, index_path=index_path),
    )
