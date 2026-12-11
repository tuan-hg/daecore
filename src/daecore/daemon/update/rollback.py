"""The backward half of an update: put the predecessor back and check that it is what is selected again."""
from __future__ import annotations

from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import preimage as update_preimage
from daecore.daemon.update import progress as update_progress

_RESTORED_MISMATCH = {
    "runtime": "predecessor runtime did not read back after restoration",
    "profile": "predecessor profile did not read back after restoration",
    "receipt": "predecessor provenance did not read back after restoration",
    "pending": "predecessor provenance did not read back after restoration",
}


def _roll_back_before_mutation(config, journal: update_journal.Journal, fence) -> None:
    """Prove nothing changed, which is all a rollback owes before the preimage is sealed.

    No candidate mutation is admitted before that point. The proof uses the fence's frozen identity, so it also
    holds after a process death before predecessor metadata was persisted.
    """
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.maintenance.verification import (
        installation_identity_sha256,
        verify_reopen_state,
    )
    from daecore.operations.recovery_contracts import operation_evidence_sha256

    verify_reopen_state(
        config,
        expected_identity_sha256=installation_identity_sha256(fence.manifest.frozen_identity),
        operation_verification_sha256=operation_evidence_sha256({"update": journal.id}),
        entry_identity=fence.manifest.frozen_identity,
    )
    update_preimage.capture_predecessor(journal, fence)
    verify_predecessor(journal)
    if fence.manifest.phase is not MaintenancePhase.ROLLBACK:
        fence.begin_rollback(reason="update preparation failed before candidate mutation")


def _restore_selection(journal: update_journal.Journal) -> None:
    """Put back what the predecessor had selected: its runtime, profile and both update receipts."""
    from daecore.daemon import runtime
    from daecore.daemon.update import state as update_state
    from daecore.inference import profile

    state = journal.state
    runtime.restore_current_target(journal.old_runtime)
    previous = state["previous_profile"]
    if previous is None:
        profile.remove_state()
    else:
        profile.restore_record(profile.record_from_payload(previous))
    if state["previous_update"] is None:
        update_state.restore_update_state(None)
    else:
        update_state.write_update_state(update_state.update_state_from_payload(state["previous_update"]))
    if state["previous_pending"] is None:
        update_state.clear_pending_update_state()
    else:
        update_state.write_pending_update_state(
            update_state.update_state_from_payload(state["previous_pending"])
        )
    if journal.predecessor is not None:
        runtime.publish_relay(journal.predecessor)


def roll_back(config, journal: update_journal.Journal, fence) -> None:
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.testing.crashpoints import crashpoint

    update_progress.progress_stage("Restoring the previous installation and data")
    if not journal.state.get("preimage_sha256"):
        _roll_back_before_mutation(config, journal, fence)
        journal.record(rolled_back=True)
        return
    if update_preimage.FAMILY.snapshot_sha256(journal.directory / "preimage") != journal.state["preimage_sha256"]:
        raise RuntimeError("update predecessor snapshot failed its byte verification")
    if fence.manifest.phase is not MaintenancePhase.ROLLBACK:
        fence.begin_rollback(reason="normal update did not complete before reopening")
    update_preimage.restore(config, journal)
    crashpoint("update-predecessor-data-restored")
    _restore_selection(journal)
    verify_predecessor(journal)
    journal.record(rolled_back=True)


def verify_predecessor(journal: update_journal.Journal) -> None:
    mismatch = journal.restored_selection().mismatch()
    if mismatch is not None:
        raise RuntimeError(_RESTORED_MISMATCH[mismatch])
