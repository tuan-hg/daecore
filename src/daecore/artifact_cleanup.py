"""Installation artifact owners, and the one cleanup pass that runs them."""
from __future__ import annotations

from pathlib import Path


def completed_operation_cleanup_owners(home: Path):
    """Completed-operation retries shared by quick and full cleanup passes."""
    from daecore.daemon.recovery import collect_completed_operation_work
    from daecore.daemon.relocation_copy import relocation_work_home
    from daecore.daemon.relocation_retirement import collect_relocation_artifacts

    return (
        (home / 'work', lambda: collect_completed_operation_work(home)),
        (relocation_work_home(), collect_relocation_artifacts),
    )


def artifact_cleanup_owners(home: Path, *, index_path: Path | None = None):
    """Wire the bounded owners that every cleanup pass runs.

    This composition owns registration; each domain owns its deletion
    rules, and the janitor owns execution and durable audit delivery.
    """
    from daecore.admission.cache import AdmissionDecisionCache, PrototypeCache
    from daecore.backup.checkpoint.engine import collect_checkpoint_artifacts
    from daecore.daemon.switching import collect_runtime_artifacts
    from daecore.daemon.update_transaction import collect_update_artifacts
    from daecore.package_build import collect_core_wheels
    from daecore.storage.index.generations import collect_generation_artifacts
    from daecore.storage.index.shared_generations import collect_shared_storage
    from daecore.subprocesses import collect_failure_logs
    from daecore.transfer.cleanup import collect_transfer_artifacts

    return (
        (index_path or home / 'index.db', lambda: collect_generation_artifacts(index_path or home / 'index.db')),
        (index_path or home / 'index.db', lambda: collect_shared_storage(index_path or home / 'index.db')),
        *completed_operation_cleanup_owners(home),
        (home / 'runtime', lambda: collect_runtime_artifacts(home)),
        (home / 'recovery' / 'updates', lambda: collect_update_artifacts(home)),
        (home / 'update-errors', lambda: collect_failure_logs(home)),
        (home / 'recovery', lambda: collect_checkpoint_artifacts(home)),
        (home / 'transfer', lambda: collect_transfer_artifacts(home)),
        (home / 'core-wheels', lambda: collect_core_wheels(home)),
        (home / 'admission' / 'decisions.sqlite3', lambda: (
            AdmissionDecisionCache(home / 'admission' / 'decisions.sqlite3').collect(),
        )),
        (home / 'admission' / 'prototype_cache', lambda: (
            PrototypeCache(owner_home=home).collect()
        )),
    )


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
