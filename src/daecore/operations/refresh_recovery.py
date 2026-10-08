"""Recovery for an offline, resource-escalated index refresh.

When resource posture sends a refresh to the offline maintenance fence, the
fence's journal is keyed on ``(REFRESH_OFFLINE_OPERATION_TYPE,
RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND)``, and the recovery registry loads
this adapter for that key. An interrupted refresh rolls back while the
serving identity still matches the sealed predecessor; otherwise recovery
finishes its publication and re-observes the one verified served generation.
"""
from __future__ import annotations

import json
from typing import Any

# The maintenance journal kind for an offline resource-escalated refresh. The
# recovery adapter is keyed on ``(REFRESH_OFFLINE_OPERATION_TYPE, this)``.
RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND = "resource-escalated-refresh-v1"


def _verified_served_generation(config: Any) -> int:
    """Return one schema-current, quick-checked served generation."""
    from daecore.operations.recovery_contracts import OperationRecoveryError
    from daecore.storage.index import connections, model_policy, profiles
    from daecore.storage.index.generations import verify_index_file
    from daecore.storage.index.pointer import generation_path, read_pointer

    pointer = read_pointer(config.index_path)
    if pointer is None:
        raise OperationRecoveryError(
            "offline refresh recovery has no served index generation"
        )
    path = generation_path(config.index_path, pointer.generation)
    # The served generation: the daemon may still be up, so its WAL is live.
    try:
        verify_index_file(path, allow_wal=True)
        conn = connections.open_db_readonly(path, allow_wal=True)
        try:
            profiles.verify_schema(
                conn,
                embed_dim=model_policy.infer_embed_dim(config.embedder_model),
                embedder_model=config.embedder_model,
            )
            from daecore.storage.index.lexical import require_coverage

            require_coverage(conn)
        finally:
            conn.close()
    except Exception as exc:
        raise OperationRecoveryError(
            f"served index generation is not verifiable: {exc}"
        ) from exc
    return int(pointer.generation)


class _ResourceEscalatedRefreshRecoveryAdapter:
    """Roll back before the flip or finish publication after the flip."""

    @staticmethod
    def inspect(config: Any, request):
        import hashlib

        from daecore.daemon.maintenance.identity import (
            capture_installation_identity,
        )
        from daecore.daemon.maintenance.verification import (
            installation_identity_sha256,
        )
        from daecore.operations.recovery_contracts import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        if (
            request.operation_type != "daecore.cli.refresh.offline"
            or request.journal_kind != RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND
        ):
            raise OperationRecoveryError(
                "resource-escalated refresh recovery lineage is invalid"
            )
        try:
            identity = capture_installation_identity(config)
        except Exception as exc:
            raise OperationRecoveryError(
                "resource-escalated refresh recovery could not capture the "
                f"installation identity: {exc}"
            ) from exc
        current_identity = installation_identity_sha256(identity)
        rolled_back = current_identity == request.frozen_identity_sha256
        generation = None if rolled_back else _verified_served_generation(config)
        lineage = {
            "schema_version": 1,
            "operation_type": request.operation_type,
            "journal_kind": request.journal_kind,
            "journal_id": request.journal_id,
            "continuation": "frozen-rollback" if rolled_back else "published-generation",
            "generation": generation,
        }
        artifact_sha256 = hashlib.sha256(
            json.dumps(
                lineage,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
        ).hexdigest()
        return OperationRecoveryPlan(
            request=request,
            disposition="roll_back" if rolled_back else "roll_forward",
            resume_phase="rollback" if rolled_back else "cutover",
            expected_identity_sha256=(
                request.frozen_identity_sha256 if rolled_back else None
            ),
            artifact_sha256=artifact_sha256,
            reason=(
                "the serving identity still matches the sealed predecessor; "
                "the uncommitted build can be rolled back"
                if rolled_back
                else "the atomic pointer selects one verified generation; "
                "recovery finishes its publication and re-observes it"
            ),
            verification_mode=(
                "preselected" if rolled_back else "post_commit_reobservation"
            ),
        )

    @staticmethod
    def apply(
        config: Any,
        plan,
        *,
        operation_context,
        recovery_fence,
    ) -> None:
        from daecore.operations.recovery_contracts import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                "resource-escalated refresh recovery context belongs to "
                "another operation"
            )
        del recovery_fence
        if plan.disposition == "roll_back":
            return
        from daecore.retrieval.rebuild import complete_interrupted_publication
        from daecore.workspace.registry import load_registry

        try:
            outcome = complete_interrupted_publication(config, load_registry())
        except Exception as exc:
            raise OperationRecoveryError(
                f"offline refresh publication recovery failed: {exc}"
            ) from exc
        if outcome is not None and not outcome.complete:
            raise OperationRecoveryError(
                "offline refresh publication still has unsettled source changes"
            )

    @staticmethod
    def verify(config: Any, plan):
        from daecore.daemon.maintenance.identity import capture_installation_identity
        from daecore.daemon.maintenance.verification import (
            installation_identity_sha256,
            operation_evidence_sha256,
        )
        from daecore.operations.recovery_contracts import (
            OperationRecoveryError,
            OperationRecoveryVerification,
        )

        current = _ResourceEscalatedRefreshRecoveryAdapter.inspect(
            config,
            plan.request,
        )
        if (
            current.disposition != plan.disposition
            or current.artifact_sha256 != plan.artifact_sha256
            or current.verification_mode != plan.verification_mode
        ):
            raise OperationRecoveryError(
                "served index generation changed during recovery"
            )
        generation = _verified_served_generation(config)
        identity_sha256 = installation_identity_sha256(
            capture_installation_identity(config)
        )
        evidence = operation_evidence_sha256({
            "schema_version": 1,
            "journal_id": plan.request.journal_id,
            "plan_sha256": plan.evidence_sha256,
            "outcome": "offline-refresh-publication-converged",
            "generation": generation,
            "identity_sha256": identity_sha256,
        })
        return OperationRecoveryVerification(identity_sha256, evidence)

    @staticmethod
    def finalize(config: Any, plan, *, operation_context) -> None:
        # Refresh writes no operation-owned store journal, so there is nothing
        # to destroy at finalize.
        return None


RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER = _ResourceEscalatedRefreshRecoveryAdapter()


__all__ = [
    "RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND",
    "RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER",
]
