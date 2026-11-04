"""Transactional publication of one received transfer into an empty destination.

Publication runs as the internal offline operation registered for continuity
transfer: the live receiver yields its admission, the publication operation
enters the installation's offline fence, journals everything it may change,
and validates the complete candidate before writing. Before exclusion acceptance,
failure can restore the original empty destination. After acceptance, recovery
preserves those permanent decisions and finishes publication forward.
"""
from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from daecore import exception_text, term
from daecore.time_utils import utc_now
from daecore.transfer.completion import publication_evidence
from daecore.transfer.contracts import (
    PUBLICATION_JOURNAL_KIND,
    PUBLICATION_OPERATION_TYPE,
    TransferError,
    TransferManifest,
    TransferRecoveryRequired,
    TransferRefusal,
)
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
from daecore.transfer.receipt import (
    PublicationReceipt,
)
from daecore.transfer.recovery import (
    ROLLBACK_FAMILY,
    restore_publication_targets,
    snapshot_publication_targets,
)
from daecore.transfer.request import (
    PHASE_PUBLISHED,
    ReceiveRequestState,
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
            'received continuity is projected into the retrieval index, which '
            'needs at least one enabled registered workspace on this machine',
            repair=REPAIR_ABSORB,
        )
    return None


def destination_emptiness_refusal(config: Any) -> TransferRefusal | None:
    """Refuse unless every canonical surface a transfer publishes is empty.

    The canonical store may be absent or provisioned-but-empty. The native
    source ledger may hold only ``disconnected`` families, whose records are
    already gone. Permanent erasure markers are not emptiness violations: they
    are the destination's own authority and are honoured during publication.
    """
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.consent import NativeConsentError, consent_state
    from daecore.memory.store import (
        EcsRequiredButUnavailableError,
        MemoryStore,
        StoreNotProvisionedError,
    )

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        store = None
    except EcsRequiredButUnavailableError as exc:
        return TransferRefusal(
            'destination_not_ready',
            f'the destination memory store cannot be opened: {exc}',
            repair=REPAIR_DOCTOR,
        )
    if store is not None:
        try:
            empty = store.database.transfer_population_is_empty()
        except MemoryStoreIntegrityError as exc:
            return TransferRefusal(
                'destination_not_ready',
                f'the destination memory store cannot be read: {exc}',
                repair=REPAIR_DOCTOR,
            )
        finally:
            store.close()
        if not empty:
            return TransferRefusal(
                'destination_not_empty',
                'this installation already holds memory; continuity transfer '
                'publishes only into an empty destination',
                repair=REPAIR_STATUS,
            )
    try:
        ledger = consent_state()
    except NativeConsentError as exc:
        return TransferRefusal(
            'destination_not_ready',
            f'native-source consent cannot be read: {exc}',
            repair=REPAIR_SOURCES,
        )
    live = sorted(
        str(entry.get('source_ref'))
        for entry in ledger.values()
        if entry.get('lifecycle') != 'disconnected'
    )
    if live:
        return TransferRefusal(
            'destination_not_empty',
            'this installation already has native memory sources '
            f'({", ".join(live)}); continuity transfer publishes only into an '
            'empty destination',
            repair=REPAIR_SOURCES,
        )
    return None


def publish_received_transfer(
    config: Any,
    *,
    state: ReceiveRequestState,
    master_key: bytes,
    progress: Progress | None = None,
) -> PublicationReceipt:
    """Publish the request's staged payload as one journaled offline operation.

    Raises :class:`TransferRefusal` when the destination refuses before any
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
    manifest, digest = state.bound_manifest()
    if manifest is None or digest is None:
        raise TransferError('publication needs a bound manifest')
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


def _fence_refusal(state: ReceiveRequestState, exc: BaseException) -> TransferRefusal:
    if state.phase == PHASE_PUBLISHED:
        # Cutover, verification, and the recorded publication are done; only
        # the fence's reopen failed. The next run finishes from the state.
        return TransferRefusal(
            'reopen_failed',
            f'the transfer was published and verified, but the maintenance '
            f'fence could not reopen: {exc}. Run the same memory receive command '
            'again to finish',
            repair=REPAIR_STATUS,
        )
    return TransferRefusal(
        'publication_refused',
        f'the destination could not take its offline fence: {exc}',
        repair=REPAIR_STATUS,
    )


def _publish_fenced(
    config: Any,
    *,
    home: Path,
    state: ReceiveRequestState,
    manifest: TransferManifest,
    manifest_digest: str,
    master_key: bytes,
    journal_id: str,
    rollback_dir: Path,
    fence: Any,
    report: Progress,
) -> PublicationReceipt:
    from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access
    from daecore.memory.canonical.errors import MemoryStoreLockError
    from daecore.memory.publication import exclusive_publication
    from daecore.operations.contract import Authority, Effect
    from daecore.testing.crashpoints import crashpoint

    try:
        with (exclusive_publication(), store_access(home, operation='memory receive'),
              ROLLBACK_FAMILY.allocate(home, journal_id) as rollback_work, ExitStack() as resources):
            crashpoint('transfer-before-snapshot')
            refusal = destination_emptiness_refusal(config)
            if refusal is not None:
                raise refusal
            refusal = workspace_refusal()
            if refusal is not None:
                raise refusal
            source = validate_publication_source(state)
            plan = plan_publication(config, home=home, state=state, master_key=master_key, source=source, at=utc_now())
            if source.manifest != manifest or source.manifest_digest != manifest_digest:
                raise TransferError('the authenticated manifest changed during preparation')
            snapshot_publication_targets(
                config, home, rollback_dir,
                journal_id=journal_id,
                request_id=state.request().request_id,
            )
            rollback_work.retain('resumable', reason='maintenance journal may require rollback', reference=journal_id)
            try:
                fence.mark_cutover()
                fence.operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
                fence.operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)

                prepared = resources.enter_context(prepare_publication(
                    config, home=home, state=state, master_key=master_key, plan=plan,
                ))

                if prepared.accepts_authority:
                    state.begin_authority_admission(operation_id=fence.manifest.operation_id,
                                                    journal_id=journal_id, arrival_at=prepared.arrival.at,
                                                    authority_existed=prepared.authority_existed,
                                                    authority_generation=prepared.erasure.generation)
                    crashpoint('transfer-authority-accepted')

                receipt = complete_publication(
                    config, home=home, state=state,
                    master_key=master_key, journal_id=journal_id, operation_id=fence.manifest.operation_id,
                    prepared=prepared, report=report,
                )
            except BaseException as exc:
                if state.authority_admission() is not None:
                    raise TransferRecoveryRequired(
                        'The transfer accepted permanent exclusion decisions and must finish forward. '
                        'The installation remains fenced; run daecore doctor --verbose to recover.'
                    ) from exc
                try:
                    fence.begin_rollback(reason=f'publication did not commit: {term.error_kind(exc)}')
                    restore_publication_targets(home, rollback_dir, journal_id=journal_id)
                except BaseException as rollback_exc:
                    from daecore.operations.rollback_snapshot import rollback_preserved_message

                    raise TransferRecoveryRequired(
                        rollback_preserved_message('transfer', exc, rollback_exc, rollback_dir),
                    ) from rollback_exc
                if not isinstance(exc, Exception):
                    raise
                if isinstance(exc, TransferRefusal):
                    raise
                # The refusal travels to the source in a refuse frame, so its
                # reason carries only a content-free cause; the message stays
                # on the destination's terminal.
                report('failed', term.reason(exc))
                raise TransferRefusal(
                    'publication_failed',
                    f'publication failed and the destination was rolled back: '
                    f'{term.error_kind(exc)}',
                    repair=REPAIR_DOCTOR,
                ) from exc
    except StoreAccessBusyError as exc:
        raise TransferRefusal(
            'destination_busy',
            f'another process holds the destination store: {exc}',
            repair=REPAIR_STATUS,
        ) from exc
    except MemoryStoreLockError as exc:
        # A lock fault before cutover lands here with nothing published; one
        # after cutover is rolled back above and refused as publication_failed.
        raise TransferRefusal(
            'destination_not_ready',
            f'the destination store lease could not be taken: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    return receipt
