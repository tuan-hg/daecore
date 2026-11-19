"""Publish the validated contents of an export file into an empty memory store.

The import command yields its admission to the offline publication operation.
That operation journals the store and index, validates the candidate, and
restores the original state if publication fails before verification is recorded.
The device's forget ledger stays under its existing owner.
"""
from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

from daecore import exception_text, term
from daecore.time_utils import utc_now
from daecore.transfer.completion import publication_evidence
from daecore.transfer.contracts import (
    PUBLICATION_JOURNAL_KIND,
    PUBLICATION_OPERATION_TYPE,
    TransferError,
    TransferRecoveryRequired,
    TransferRefusal,
)
from daecore.transfer.export_payload import ExportManifest
from daecore.transfer.import_job import ImportJob
from daecore.transfer.members import (
    REPAIR_DOCTOR,
    REPAIR_SOURCES,
)
from daecore.transfer.publication import (
    complete_publication,
    plan_publication,
    prepare_publication,
    validate_publication_source,
)
from daecore.transfer.recovery import (
    ROLLBACK_FAMILY,
    restore_publication_targets,
    snapshot_publication_targets,
)

Progress = Callable[[str, str], None]

REPAIR_STATUS = 'daecore status'
REPAIR_ABSORB = 'daecore add <repository>'


def _silent(_stage: str, _detail: str) -> None:
    return None


# ---------------------------------------------------------------------------
# Preflight: emptiness across every canonical surface, and a workspace
# ---------------------------------------------------------------------------


def workspace_refusal() -> TransferRefusal | None:
    """Publication rebuilds the derived index, which needs one enabled workspace."""
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
    except ValueError as exc:
        return TransferRefusal(
            'destination_not_ready',
            f'the workspace registry cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        )
    if registry is None or not registry.enabled_workspaces():
        return TransferRefusal(
            'workspace_required',
            'adding saved memories requires an enabled workspace on this device',
            repair=REPAIR_ABSORB,
        )
    return None


def destination_admission(config: Any, master_key: bytes | None) -> tuple[int, bytes | None]:
    """Check local eligibility and read the erasure floor from the same store opening."""
    from daecore import file_probe
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.memory.consent import NativeConsentError, consent_state
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.security.key_material import (
        KeyMaterialUnavailableError,
        derive_memory_key,
        resolve_master,
    )

    if refusal := workspace_refusal():
        raise refusal
    floor = 0
    location = resolve_memory_store_location(config)
    if file_probe.path_exists(location.store_dir / 'store.enc'):
        try:
            if master_key is None:
                master_key = bytes(resolve_master(config=config, home=location.home).key)
            with closing(MemoryStore(config, create=False, recovery_ro=True,
                                     encryption_key=derive_memory_key(master_key))) as store:
                if not store.database.transfer_population_is_empty():
                    raise TransferRefusal(
                        'destination_not_empty',
                        'this device already holds memories. Adding memories from an export file requires an empty store',
                        repair=REPAIR_STATUS,
                    )
                floor = store.database.erasure_generation_floor()
        except StoreNotProvisionedError:
            pass  # The store disappeared before opening. Admission runs again under the fence.
        except (MemoryStoreIntegrityError, KeyMaterialUnavailableError) as exc:
            raise TransferRefusal('destination_not_ready', f'the memory store on this device cannot be read: {exc}',
                                  repair=REPAIR_DOCTOR) from exc
    try:
        ledger = consent_state()
    except NativeConsentError as exc:
        raise TransferRefusal('destination_not_ready', f'agent memory connections on this device cannot be read: {exc}',
                              repair=REPAIR_SOURCES) from exc
    live = sorted(str(entry.get('source_ref')) for entry in ledger.values() if entry.get('lifecycle') != 'disconnected')
    if live:
        raise TransferRefusal(
            'destination_not_empty',
            'this device has connected agent memory sources '
            f'({", ".join(live)}). Disconnect them before adding saved memories from an export file',
            repair=REPAIR_SOURCES,
        )
    return floor, master_key


def publish_import(
    config: Any,
    *,
    state: ImportJob,
    master_key: bytes,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Publish the authenticated file's staged payload as one journaled offline operation.

    Raises :class:`TransferRefusal` when this device refuses before any
    canonical byte changes or after a clean rollback, and
    :class:`TransferRecoveryRequired` when rollback itself failed and the
    installation's recovery owner must finish the job.
    """
    from daecore.daemon.fence import (
        MaintenanceFenceError,
        enter_offline_maintenance,
    )
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.operations.contract import Initiator
    from daecore.operations.errors import OperationAuthorityError, OperationRefusedError
    from daecore.operations.runtime import operation_scope, yield_operation_admission

    fence_failures = (MaintenanceFenceError, OperationAuthorityError, OperationRefusedError)

    report = progress or _silent
    home = resolve_memory_store_location(config).home
    manifest, digest = state.manifest, state.manifest_digest
    journal_id = uuid.uuid4().hex
    rollback_dir = ROLLBACK_FAMILY.rollback_dir_path(home, journal_id)

    try:
        with yield_operation_admission():
            with operation_scope(
                PUBLICATION_OPERATION_TYPE,
                initiator=Initiator.INTERNAL,
            ) as operation:
                fence = enter_offline_maintenance(
                    config,
                    operation_context=operation,
                    operation_journal_kind=PUBLICATION_JOURNAL_KIND,
                    operation_journal_id=journal_id,
                )
                with fence:
                    try:
                        receipt = _publish_fenced(
                            config,
                            home=home,
                            state=state,
                            manifest=manifest,
                            manifest_digest=digest,
                            master_key=master_key,
                            journal_id=journal_id,
                            rollback_dir=rollback_dir,
                            fence=fence,
                            report=report,
                        )
                    except BaseException as exc:
                        if (
                            fence.manifest.phase in {MaintenancePhase.FENCED, MaintenancePhase.ROLLBACK}
                            and not isinstance(exc, TransferRecoveryRequired)
                        ):
                            reopen = (
                                fence.verify_current_and_reopen
                                if fence.manifest.phase is MaintenancePhase.FENCED
                                else fence.verify_frozen_and_reopen
                            )
                            reopen(
                                evidence={
                                    'schema_version': 1,
                                    'operation_type': PUBLICATION_OPERATION_TYPE,
                                    'journal_id': journal_id,
                                    'outcome': (
                                        'preflight-refused'
                                        if fence.manifest.phase is MaintenancePhase.FENCED
                                        else 'rolled-back'
                                    ),
                                    'error_type': exception_text.type_name(exc),
                                },
                            )
                        raise
                    fence.verify_current_and_reopen(
                        evidence=publication_evidence(journal_id, receipt),
                    )
    except BaseExceptionGroup as group:
        # Under CLI dispatch the parent admission is yielded for publication
        # and resumed afterwards. When publication left a maintenance barrier
        # behind, that resumption is refused by design and the yield reports
        # both failures together. The child's failure is the one the operator
        # acts on: fence failures become the same typed refusals as below,
        # and every other leaf (typed transfer failure, interrupt, crash)
        # propagates as itself. The closed parent context ends with the
        # command anyway; the remaining cleanup takes no operation authority.
        leaf = _first_leaf(group)
        if isinstance(leaf, fence_failures):
            raise _fence_refusal(state, leaf) from group
        raise leaf from group
    except fence_failures as exc:
        raise _fence_refusal(state, exc) from exc
    return receipt


def _first_leaf(group: BaseExceptionGroup) -> BaseException:
    for member in group.exceptions:
        if isinstance(member, BaseExceptionGroup):
            return _first_leaf(member)
        return member
    raise ValueError('exception group without members')


def _fence_refusal(state: ImportJob, exc: BaseException) -> TransferRefusal:
    if state.phase == 'verified':
        # Cutover, verification, and the recorded publication are done; only
        # the fence's reopen failed. The next run finishes from the state.
        return TransferRefusal(
            'reopen_failed',
            f'the saved memories were added and verified, but the maintenance '
            f'fence could not reopen: {exc}. Run the same memory import command '
            'again to finish',
            repair=REPAIR_STATUS,
        )
    return TransferRefusal(
        'publication_refused',
        f'this device could not enter offline maintenance: {exc}',
        repair=REPAIR_STATUS,
    )


def _publish_fenced(
    config: Any,
    *,
    home: Path,
    state: ImportJob,
    manifest: ExportManifest,
    manifest_digest: str,
    master_key: bytes,
    journal_id: str,
    rollback_dir: Path,
    fence: Any,
    report: Progress,
) -> dict[str, Any]:
    from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access
    from daecore.memory.canonical.errors import MemoryStoreLockError
    from daecore.memory.publication import exclusive_publication
    from daecore.operations.contract import Authority, Effect
    from daecore.testing.crashpoints import crashpoint

    try:
        with (exclusive_publication(), store_access(home, operation='memory import'),
              ROLLBACK_FAMILY.allocate(home, journal_id) as rollback_work, ExitStack() as resources):
            crashpoint('transfer-before-snapshot')
            floor, _ = destination_admission(config, master_key)
            source = validate_publication_source(state)
            plan = plan_publication(config, home=home, state=state, master_key=master_key, source=source, at=utc_now(), floor=floor)
            if source.manifest != manifest or source.manifest_digest != manifest_digest:
                raise TransferError('the authenticated manifest changed during preparation')
            snapshot_publication_targets(
                config, home, rollback_dir,
                journal_id=journal_id,
                export_id=manifest.export_id, manifest_digest=manifest_digest, operation_id=fence.manifest.operation_id,
            )
            rollback_work.retain('resumable', reason='maintenance journal may require rollback', reference=journal_id)
            try:
                fence.mark_cutover()
                fence.operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
                fence.operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)

                prepared = resources.enter_context(prepare_publication(
                    config, home=home, state=state, master_key=master_key, plan=plan,
                ))
                receipt = complete_publication(
                    config, home=home, state=state,
                    master_key=master_key, journal_id=journal_id, operation_id=fence.manifest.operation_id,
                    prepared=prepared, report=report,
                )
            except BaseException as exc:
                try:
                    fence.begin_rollback(reason=f'publication did not commit: {term.error_kind(exc)}')
                    restore_publication_targets(home, rollback_dir, journal_id=journal_id)
                except BaseException as rollback_exc:
                    from daecore.operations.rollback_snapshot import rollback_preserved_message

                    raise TransferRecoveryRequired(
                        rollback_preserved_message('memory import', exc, rollback_exc, rollback_dir),
                    ) from rollback_exc
                if not isinstance(exc, Exception):
                    raise
                if isinstance(exc, TransferRefusal):
                    raise
                report('failed', term.reason(exc))
                raise TransferRefusal(
                    'publication_failed',
                    f'adding memories failed and this device’s original store and index were restored: '
                    f'{term.error_kind(exc)}',
                    repair=REPAIR_DOCTOR,
                ) from exc
    except StoreAccessBusyError as exc:
        raise TransferRefusal(
            'destination_busy',
            f'another process holds the memory store on this device: {exc}',
            repair=REPAIR_STATUS,
        ) from exc
    except MemoryStoreLockError as exc:
        # A lock fault before cutover lands here with nothing published; one
        # after cutover is rolled back above and refused as publication_failed.
        raise TransferRefusal(
            'destination_not_ready',
            f'this device could not lock its memory store: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    return receipt
