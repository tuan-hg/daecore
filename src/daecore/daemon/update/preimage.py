"""The copy of the predecessor an update saves before it changes anything, and how that copy is put back.

The copy is the small record of what was selected (runtime, profile, update receipts), a verified
checkpoint, and a sealed snapshot of the data a rollback restores.
"""
from __future__ import annotations

from dataclasses import asdict
from functools import partial

from daecore import file_probe, paths
from daecore.daemon.maintenance.events import measure_update_step
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import progress as update_progress
from daecore.daemon.update import protocol as update_protocol
from daecore.file_replace import LONG_WAIT_S, while_busy
from daecore.operations.rollback_snapshot import RollbackSnapshotFamily
from daecore.tree_copy import remove_control_tree

FAMILY = RollbackSnapshotFamily("runtime-update", update_protocol.OPERATION, RuntimeError)


def capture_predecessor(journal: update_journal.Journal, fence) -> None:
    """Capture small predecessor metadata before fallible snapshot preparation."""
    from daecore.daemon.update import state as update_state
    from daecore.inference import profile

    if "previous_profile" in journal.state:
        return
    previous = profile.load_state_strict()
    receipt = update_state.read_update_state()
    pending = update_state.read_pending_update_state()
    journal.record(
        previous_profile=previous.payload() if previous else None,
        previous_update=update_state.update_state_payload(receipt) if receipt else None,
        previous_pending=update_state.update_state_payload(pending) if pending else None,
        daemon_was_running=fence.daemon_was_running,
    )


def capture(config, journal: update_journal.Journal, fence, *, next_phase) -> None:
    from daecore.backup import core
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.security.key_material import resolve_master
    from daecore.testing.crashpoints import crashpoint

    directory = journal.directory
    if journal.state.get("preimage_sha256"):
        update_progress.show(update_progress.SAVE, 'checking the saved copy')
        if FAMILY.snapshot_sha256(directory / "preimage") != journal.state["preimage_sha256"]:
            raise RuntimeError("update predecessor snapshot changed")
        return
    # Only the exclusive fence reaches this branch; no candidate mutation is
    # permitted before both the verified checkpoint and sealed preimage exist.
    capture_predecessor(journal, fence)
    update_progress.show(update_progress.SAVE, 'memories and settings')
    crashpoint("update-before-checkpoint")
    key = resolve_master(config=config).key
    with measure_update_step('checkpoint', update_id=journal.id):
        checkpoint = CanonicalCheckpointEngine(
            paths.home(), key,
            on_manifest_sealed=lambda: next_phase('manifest_to_cutover'),
        ).ensure_pre_mutation(held_store=fence.store_read)
    if checkpoint is None:
        raise RuntimeError("update did not produce a canonical checkpoint")
    update_progress.show(update_progress.SAVE, 'search index')
    staging = directory / ".preimage-stage"
    if file_probe.path_exists(staging):
        remove_control_tree(staging)
    with measure_update_step('preimage', update_id=journal.id):
        core.snapshot_restore_targets(
            config, staging, journal_id=journal.id, family=FAMILY,
            measure_index=lambda: measure_update_step('preimage_index', update_id=journal.id),
        )
    if file_probe.path_exists(directory / "preimage"):
        remove_control_tree(directory / "preimage")
    from daecore.storage.index.snapshots import protect_snapshot_move

    index_items = FAMILY.load_manifest_header(staging, journal_id=journal.id)['index']
    with protect_snapshot_move(staging, directory / "preimage", items=index_items):
        while_busy(partial(staging.rename, directory / "preimage"), seconds=LONG_WAIT_S)
    with measure_update_step('preimage_digest', update_id=journal.id):
        preimage_sha256 = FAMILY.snapshot_sha256(directory / "preimage")
    journal.record(
        preimage_sha256=preimage_sha256,
        checkpoint={**asdict(checkpoint), "path": str(checkpoint.path)},
    )
    crashpoint("update-checkpoint-sealed")


def restore(config, journal: update_journal.Journal) -> None:
    """Put stored data back as the saved copy holds it."""
    from daecore.backup import core

    core.restore_rollback(config, journal.directory / "preimage", journal_id=journal.id, family=FAMILY)
