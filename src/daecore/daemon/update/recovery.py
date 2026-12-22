"""How an interrupted update is finished: the adapter the central recovery owner calls, and the step that
makes an update's decision durable.
"""
from __future__ import annotations

from daecore.daemon.maintenance.events import measure_update_phases
from daecore.daemon.update import convergence as update_convergence
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import proof as update_proof
from daecore.daemon.update import protocol as update_protocol
from daecore.daemon.update import rollback as update_rollback


def record_decision(journal: update_journal.Journal) -> None:
    # The domain decision is durable before the fence reopens. Cleanup belongs
    # after reopening and is never a reason to restore a historical checkpoint.
    journal.record(decided=True)


class _UpdateRecoveryAdapter:
    @staticmethod
    def inspect(config, request):
        from daecore.operations.recovery_contracts import OperationRecoveryPlan

        payload, directory = update_journal.read_request(request.journal_id, executing=True)
        state = update_journal.read_state(directory)
        rollback = state["decision"] == "rollback"
        return OperationRecoveryPlan(
            request=request,
            disposition="roll_back" if rollback else "roll_forward",
            resume_phase="rollback" if rollback else "cutover",
            expected_identity_sha256=request.frozen_identity_sha256 if rollback else None,
            artifact_sha256=update_protocol.digest({"request": payload, "decision": state["decision"]}),
            reason="finish the pinned normal-update transaction before service reopens",
            verification_mode="preselected" if rollback else "post_commit_reobservation",
        )

    @staticmethod
    def apply(config, plan, *, operation_context, recovery_fence):
        from daecore.daemon.maintenance.identity import HeldReads

        journal = update_journal.Journal.open(*update_journal.read_request(plan.request.journal_id, executing=True))
        recovery_fence.restart_on_reopen = False
        update_proof.stop_survivor(journal)
        if not journal.forward:
            update_rollback.roll_back(config, journal, recovery_fence)
        else:
            # The recovery coordinator owns reopening after this adapter returns;
            # do not label its domain-convergence interval as a complete reopen.
            with measure_update_phases('recovery_convergence', update_id=journal.id):
                # The interrupted attempt's reads are gone. These serve only this attempt's own search.
                update_convergence.converge(config, journal, recovery_fence, next_phase=lambda _: None,
                                            held_reads=HeldReads())
        record_decision(journal)

    @staticmethod
    def verify(config, plan):
        from daecore.daemon.maintenance.identity import capture_installation_identity
        from daecore.daemon.maintenance.verification import installation_identity_sha256
        from daecore.operations.recovery_contracts import (
            OperationRecoveryVerification,
            operation_evidence_sha256,
        )

        journal = update_journal.Journal.open(*update_journal.read_request(plan.request.journal_id, executing=True))
        if journal.forward:
            update_convergence.verify_candidate(config, journal)
        elif not journal.state.get("rolled_back"):
            raise RuntimeError("predecessor restoration is incomplete")
        else:
            update_rollback.verify_predecessor(journal)
        identity = installation_identity_sha256(capture_installation_identity(config))
        return OperationRecoveryVerification(
            identity,
            operation_evidence_sha256(
                {"update": journal.id, "decision": journal.state["decision"], "identity": identity}
            ),
        )

    @staticmethod
    def finalize(config, plan, *, operation_context):
        record_decision(update_journal.Journal.open(*update_journal.read_request(plan.request.journal_id, executing=True)))


UPDATE_RECOVERY_ADAPTER = _UpdateRecoveryAdapter()
