"""Automatic offline escalation for resource-heavy index refreshes.

A full or cold index rebuild loads the embedder and the comprehension
classifier. On a memory-constrained host the pure residency decision
(:mod:`daecore.inference.residency`) can rule that neither a coresident nor a
sequential live build fits — the build then *must* run under the exclusive
offline maintenance fence instead of the live daemon lane.

This module is the seam that turns that decision into an operation-type
rewrite. It classifies a refresh invocation, runs the (never-raising) memory
probe, evaluates the pure decision, and — when the verdict is
``offline-required`` — hands the CLI dispatch the minted offline refresh
operation type so the operation is admitted under the maintenance fence rather
than the shared live lease. The daemon's automatic build path uses the same
decision to DEFER (never self-fence): it records a durable skip and waits for
an operator refresh.

The probe and the pure decision are imported as module names so a consuming
seam's tests can fake them without touching hardware.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import envconf
from daecore.inference.accelerator import probe_memory_snapshot
from daecore.inference.providers import _embedder_providers
from daecore.inference.residency import (
    BuildClass,
    ResidencyDecision,
    ResidencyMode,
    decide,
    embedder_target_for_providers,
    load_residency_profile,
    profile_for_embedder,
    resolve_reserves,
)
from daecore.operations.registry import (
    REFRESH_OFFLINE_OPERATION_TYPE,
    REFRESH_OPERATION_TYPE,
)
from daecore.paths import home

# The maintenance journal kind for an offline resource-escalated refresh. The
# recovery adapter is keyed on ``(REFRESH_OFFLINE_OPERATION_TYPE, this)``.
RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND = "resource-escalated-refresh-v1"

# Durable per-condition record written when the daemon defers an automatic
# build to an operator refresh. Lives in the same ``<home>/state`` family the
# host-align marker uses.
RESIDENCY_SKIP_FILENAME = "residency-skip.json"


def _residency_state_dir() -> Path:
    """The durable per-condition record directory under the resolved home."""
    return home() / "state"


def _residency_profile_path(config: Any) -> Path:
    """The measured residency profile beside the served index.

    Deliberately the SAME path the build kernel's residency gate reads and its
    post-build writer updates (``<index>.parent/residency-profile.json``), so a
    CLI pre-admission decision and the kernel's in-build decision consult one
    profile and cannot disagree. Absent → conservative default.
    """
    return Path(config.index_path).parent / "residency-profile.json"


def _residency_skip_path() -> Path:
    return _residency_state_dir() / RESIDENCY_SKIP_FILENAME


def _serving_index_resolves(config: Any) -> bool:
    """Whether a servable index generation resolves for the root config.

    A COLD build is one with nothing yet to serve (fresh install, or a
    broken/absent activation pointer); a FULL build rebuilds an existing
    serving index. A broken pointer raises from the resolver, which is
    'nothing servable' for the residency decision, so it reads as COLD.
    """
    from daecore.storage.index_generations import index_exists

    try:
        return bool(index_exists(config.index_path))
    except Exception:  # noqa: BLE001 - a broken/absent pointer means nothing serves
        return False


def classify_refresh_build(
    args: Any, config: Any, *, scoped_requires_global: bool = False,
) -> BuildClass | None:
    """Classify a refresh invocation as an escalation-eligible build, or None.

    Whole-index rebuilds are escalation-eligible: an explicit global rebuild,
    an embedder re-vector, and a plain refresh that must implicitly become a
    global cold rebuild to apply hard authority geometry. A scoped request that
    the build planner resolves to a full rebuild is priced the same way as
    ``--all``. A genuinely scoped refresh never escalates. Explicit ``--all --cold`` is
    always COLD; an ordinary explicit global build turns on whether a serving
    index already resolves for the root config.
    """
    if bool(getattr(args, "reembed_only", False)):
        return BuildClass.REEMBED
    if bool(getattr(args, "rebuild_global", False)):
        if bool(getattr(args, "cold", False)):
            return BuildClass.COLD
        return BuildClass.FULL if _serving_index_resolves(config) else BuildClass.COLD
    from daecore.config.application import hard_refresh_required

    if hard_refresh_required(config):
        return BuildClass.COLD
    if scoped_requires_global:
        return BuildClass.FULL if _serving_index_resolves(config) else BuildClass.COLD
    return None


def _decide_for_build_class(build_class: BuildClass, config: Any) -> ResidencyDecision:
    """Probe memory, resolve reserves + stored profile, and decide. Never raises.

    ``probe_memory_snapshot`` and ``decide`` are module names so a consuming
    seam's tests fake them without hardware; the env override is read here so
    the pure decision stays deterministic.
    """
    snapshot = probe_memory_snapshot()
    vram_reserve_mb, ram_reserve_mb = resolve_reserves(snapshot)
    profile = load_residency_profile(_residency_profile_path(config))
    profile = profile_for_embedder(
        profile,
        getattr(config, "embedder_model", None),
    )
    override = envconf.get("DAECORE_RESIDENCY")
    # Registry-filtered: a provider the registered graph excludes must not
    # plan VRAM residency for an embedder that will actually run on CPU.
    from daecore import storage
    from daecore.inference.model.registry import filter_embed_providers

    embed_providers = filter_embed_providers(
        getattr(config, "embedder_model", None) or storage.EMBED_MODEL,
        _embedder_providers(),
    )
    return decide(
        build_class,
        snapshot,
        vram_reserve_mb=vram_reserve_mb,
        ram_reserve_mb=ram_reserve_mb,
        profile=profile,
        override=override,
        embedder_target=embedder_target_for_providers(embed_providers),
    )


def resolve_cli_residency(
    operation_type: str,
    args: Any,
    config: Any,
    *,
    scoped_requires_global: bool = False,
) -> tuple[str, ResidencyDecision | None]:
    """Resolve the operation type a CLI refresh should be admitted under.

    For a build-shaped refresh (FULL/COLD/REEMBED/CLASSIFIER_HEAVY) whose
    residency decision is ``offline-required``, return the minted offline
    operation type plus the decision so the dispatch seam admits it under the
    maintenance fence and ``cmd_refresh`` can bind the SAME decision it was
    admitted under. Every non-refresh operation, and every refresh whose args
    are not build-shaped, passes through untouched with a ``None`` decision.
    """
    if operation_type != REFRESH_OPERATION_TYPE:
        return operation_type, None
    build_class = classify_refresh_build(
        args, config, scoped_requires_global=scoped_requires_global,
    )
    if build_class is None:
        return operation_type, None
    decision = _decide_for_build_class(build_class, config)
    if decision.mode is ResidencyMode.OFFLINE_REQUIRED:
        return REFRESH_OFFLINE_OPERATION_TYPE, decision
    return operation_type, decision


def decide_daemon_build_residency(config: Any) -> ResidencyDecision:
    """Residency decision for the daemon's automatic full/cold rebuild.

    The automatic build is always a whole-index rebuild: FULL when a serving
    index resolves, COLD otherwise. Never raises.
    """
    build_class = (
        BuildClass.FULL if _serving_index_resolves(config) else BuildClass.COLD
    )
    return _decide_for_build_class(build_class, config)


# --- Durable daemon skip record ---------------------------------------------
#
# A daemon never self-fences. When an automatic build resolves
# `offline-required`, the daemon records this durable per-condition marker and
# waits for an operator `daecore refresh` (which re-resolves and enters the
# offline fence). The record is best-effort: a write failure must never crash
# the daemon, and a missing/corrupt record reads as 'no skip'.


def record_daemon_residency_skip(config: Any, decision: ResidencyDecision) -> bool:
    """Persist the automatic-build residency skip as a durable JSON record.

    Atomic temp-file + :func:`os.replace` so a concurrent reader never observes
    a half-written file. ``config`` is accepted for signature stability; the
    record is home-scoped (``<home>/state``) like the other daemon
    per-condition markers, honoring ``DAECORE_HOME``.
    """
    path = _residency_skip_path()
    payload = {
        **decision.to_payload(),
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": (
            "automatic index build deferred: this rebuild requires the "
            "exclusive offline maintenance path; run `daecore refresh --all` "
            "to perform it"
        ),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    from daecore._atomic_file import atomic_write_bytes

    return atomic_write_bytes(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )


def read_daemon_residency_skip(config: Any) -> dict | None:
    """Read the daemon residency-skip record, tolerant of absence/corruption."""
    try:
        data = json.loads(_residency_skip_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def clear_daemon_residency_skip(config: Any) -> None:
    """Remove the daemon residency-skip record (a no-op when already absent)."""
    try:
        _residency_skip_path().unlink()
    except OSError:
        pass


# --- Recovery adapter -------------------------------------------------------


def _verified_served_generation(config: Any) -> int:
    """Return one schema-current, quick-checked served generation."""
    from daecore import storage
    from daecore.operations.recovery import OperationRecoveryError
    from daecore.storage.index_generations import (
        generation_path,
        read_pointer,
        verify_index_file,
    )

    pointer = read_pointer(config.index_path)
    if pointer is None:
        raise OperationRecoveryError(
            "offline refresh recovery has no served index generation"
        )
    path = generation_path(config.index_path, pointer.generation)
    # The served generation: the daemon may still be up, so its WAL is live.
    try:
        verify_index_file(path, allow_wal=True)
        conn = storage.open_db_readonly(path, allow_wal=True)
        try:
            storage.verify_schema(
                conn,
                embed_dim=storage.infer_embed_dim(config.embedder_model),
                embedder_model=config.embedder_model,
            )
            from daecore.storage.lexical import require_coverage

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
        from daecore.operations.recovery import (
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
        from daecore.operations.recovery import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                "resource-escalated refresh recovery context belongs to "
                "another operation"
            )
        del recovery_fence
        if plan.disposition == "roll_back":
            return
        from daecore.retrieval.indexer import complete_interrupted_publication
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
        from daecore.operations.recovery import (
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
    "RESIDENCY_SKIP_FILENAME",
    "RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND",
    "RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER",
    "classify_refresh_build",
    "clear_daemon_residency_skip",
    "decide_daemon_build_residency",
    "read_daemon_residency_skip",
    "record_daemon_residency_skip",
    "resolve_cli_residency",
]
