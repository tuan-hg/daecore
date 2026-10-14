"""Exclusive refresh execution and publication recovery under one fence."""
from __future__ import annotations

from dataclasses import dataclass

from daecore import exception_text
from daecore.retrieval import rebuild


@dataclass(frozen=True)
class OfflineRefreshResult:
    """A build receipt or publication's (complete, detail) result."""

    build: dict | None
    publication: tuple[bool, str] | None


def refresh_offline(
    config, decision, *, cold=False, registry_override=None,
    workspace_config_overrides=None, attempt_publication_recovery=False,
) -> OfflineRefreshResult:
    """Rebuild or complete publication under the admitted offline operation.

    Before cutover, failures prove the predecessor before reopening. After
    cutover, the existing adjudicated recovery owns convergence. Interrupted
    publication can mutate the served generation and must prove current state.
    """
    import uuid

    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.refresh_recovery import (
        RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
    )
    from daecore.operations.registry import REFRESH_OFFLINE_OPERATION_TYPE
    from daecore.operations.runtime import domain_operation_scope
    from daecore.storage.index.pointer import read_pointer

    operation_type = REFRESH_OFFLINE_OPERATION_TYPE
    journal_id = uuid.uuid4().hex
    publication_recovery = None
    recovery_was_entered = False
    result = None
    with domain_operation_scope(operation_type) as operation:
        fence = enter_offline_maintenance(
            config,
            operation_context=operation,
            operation_journal_kind=RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
            operation_journal_id=journal_id,
        )
        with fence:
            try:
                if attempt_publication_recovery:
                    recovery_was_entered = True
                    publication_recovery = rebuild.complete_interrupted_publication(
                        config, registry_override,
                    )
                    if publication_recovery is not None and publication_recovery.requires_rebuild:
                        publication_recovery = None
                    if publication_recovery is None:
                        recovery_was_entered = False
                if publication_recovery is None:
                    result = rebuild.rebuild_in_maintenance(
                        config,
                        before_publish=fence.before_index_publication,
                        cold=cold,
                        registry_override=registry_override,
                        workspace_config_overrides=workspace_config_overrides,
                    )
            except BaseException as exc:
                # A failure before cutover (or during rollback) reopens on
                # the frozen identity: the build kernel never tore the
                # serving pointer, so the prior generation is intact. A
                # failure AFTER cutover defers to adjudicated recovery
                # (fence __exit__), which the recovery adapter converges by
                # attesting the current durable index.
                if (
                    recovery_was_entered
                    and fence.manifest.phase is MaintenancePhase.FENCED
                ):
                    # Publication recovery can mutate the already-served
                    # generation without a pointer cutover. Verify the
                    # selected current identity; claiming the frozen entry
                    # identity here would be false after a partial apply.
                    fence.verify_current_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'publication-recovery-failed',
                        'error_type': exception_text.type_name(exc),
                    })
                elif fence.manifest.phase in {
                    MaintenancePhase.FENCED,
                    MaintenancePhase.ROLLBACK,
                }:
                    fence.verify_frozen_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': (
                            'preflight-refused'
                            if fence.manifest.phase is MaintenancePhase.FENCED
                            else 'rolled-back'
                        ),
                        'error_type': exception_text.type_name(exc),
                    })
                raise
            if publication_recovery is not None:
                try:
                    pointer = read_pointer(config.index_path)
                    generation = pointer.generation if pointer is not None else None
                except Exception:  # noqa: BLE001 - advisory evidence only
                    generation = None
                fence.verify_current_and_reopen(evidence={
                    'schema_version': 1,
                    'operation_type': operation_type,
                    'journal_id': journal_id,
                    'outcome': (
                        'publication-recovered'
                        if publication_recovery.complete
                        else 'publication-recovery-incomplete'
                    ),
                    'residency': decision.to_payload(),
                    'generation': generation,
                    'note': publication_recovery.summary,
                })
            else:
                assert result is not None
                chunk_count = int(result.get('chunk_count', 0))
                publication_incomplete = result.get('publication_incomplete')
                try:
                    pointer = read_pointer(config.index_path)
                    generation = pointer.generation if pointer is not None else None
                except Exception:  # noqa: BLE001 - generation is advisory evidence only
                    generation = None
                fence.verify_current_and_reopen(evidence={
                    'schema_version': 1,
                    'operation_type': operation_type,
                    'journal_id': journal_id,
                    'outcome': 'index-rebuilt',
                    'mode': 'cold' if cold else 'full',
                    'residency': decision.to_payload(),
                    'generation': generation,
                    'chunk_count': chunk_count,
                    'publication_incomplete': publication_incomplete,
                })
    return OfflineRefreshResult(
        result,
        None if publication_recovery is None
        else (publication_recovery.complete, publication_recovery.summary),
    )
