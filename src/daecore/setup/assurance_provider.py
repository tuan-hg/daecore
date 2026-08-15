"""Feature-owned assurance provider for managed host integrations."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from daecore.assurance.contracts import HealthContract
from daecore.assurance.deep import DeepEstimate, digest_identity
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class HostInspection:
    managed_hosts: int
    targets: int
    drifted_targets: int
    customized_targets: int
    planning_failures: int
    identity_digest: str


def inspect_host_integrations(roots: Iterable[Path]) -> HostInspection:
    """Plan every managed host target without applying any merge."""
    from daecore import _version
    from daecore.setup.cli import HOST_NAMES
    from daecore.setup.config import load_setup_config
    from daecore.setup.detection import detect_all
    from daecore.setup.merge import MergeAction
    from daecore.setup.plan import build_plan
    from daecore.setup.render import build_render_params

    setup_config = load_setup_config()
    params = build_render_params(
        daecore_version=_version.__version__,
        daemon_port=setup_config.daemon_port,
        daemon_bind_host=setup_config.daemon_bind_host,
        codex_approval_mode=setup_config.codex_approval_mode,
    )
    ownership_actions = {
        MergeAction.NOOP,
        MergeAction.STALE_REFRESH,
        MergeAction.CUSTOMIZED,
    }
    drift_actions = {
        MergeAction.CREATE,
        MergeAction.MERGE_KEYS,
        MergeAction.MERGE_SECTION,
        MergeAction.ORPHAN_FILE_NO_MARKER,
        MergeAction.STALE_REFRESH,
    }
    managed: set[str] = set()
    target_facts: dict[str, dict[str, object]] = {}
    failures = 0
    for root in sorted({Path(value).resolve(strict=False) for value in roots}, key=str):
        plans = build_plan(
            signals=detect_all(root),
            enabled_hosts=dict.fromkeys(HOST_NAMES, True),
            setup_config=setup_config,
            render_params=params,
            project_root=root,
            agents_md_strategy="prefer-plural",
        )
        owned = {
            plan.host
            for plan in plans
            if any(item.merge_plan.action in ownership_actions for item in plan.items)
        }
        managed.update(owned)
        for plan in plans:
            if plan.planning_error is not None:
                failures += 1
            if plan.host not in owned:
                continue
            for item in plan.items:
                key = digest_identity(
                    {
                        "host": plan.host,
                        "scope": item.scope,
                        "target": str(item.target_path.resolve(strict=False)).casefold(),
                    }
                )
                target_facts[key] = {
                    "host": plan.host,
                    "scope": item.scope,
                    "action": item.merge_plan.action.value,
                    "exists": item.expected_exists,
                    "content_hash": item.expected_content_hash,
                    "template_hash": item.template_hash,
                    "preimage_error": bool(item.preimage_error),
                }
    facts = tuple(target_facts[key] for key in sorted(target_facts))
    return HostInspection(
        managed_hosts=len(managed),
        targets=len(facts),
        drifted_targets=sum(
            fact["action"] in {action.value for action in drift_actions}
            for fact in facts
        ),
        customized_targets=sum(
            fact["action"] == MergeAction.CUSTOMIZED.value for fact in facts
        ),
        planning_failures=failures,
        identity_digest=digest_identity(
            {
                "schema": "daecore.host-assurance.v1",
                "managed_hosts": sorted(managed),
                "targets": facts,
                "planning_failures": failures,
            }
        ),
    )


class HostIntegrationsProvider:
    provider_id = "host.integrations.provider"
    provider_version = "1"

    def __init__(
        self,
        roots: Iterable[Path],
        *,
        inspector: Callable[[], HostInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._roots = tuple(Path(root) for root in roots)
        self._inspector = inspector or (
            lambda: inspect_host_integrations(self._roots)
        )
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        inspection = self._inspector()
        counts = {
            "customized_targets": inspection.customized_targets,
            "drifted_targets": inspection.drifted_targets,
            "managed_hosts": inspection.managed_hosts,
            "planning_failures": inspection.planning_failures,
            "targets": inspection.targets,
        }
        if inspection.planning_failures:
            return self._result(
                ObservationVerdict.FAIL,
                "host_plan_failed",
                counts,
            )
        if not inspection.managed_hosts:
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "host_integration_not_installed",
                counts,
            )
        if inspection.drifted_targets or inspection.customized_targets:
            return self._result(
                ObservationVerdict.WARN,
                "host_integration_drift",
                counts,
            )
        return self._result(
            ObservationVerdict.PASS,
            "host_integrations_verified",
            counts,
        )

    def deep_estimate(self, health: HealthContract) -> DeepEstimate:
        self._require_health(health)
        inspection = self._inspector()
        return DeepEstimate(
            identity_digest=inspection.identity_digest,
            work_units=max(1, inspection.targets),
            work_unit="targets",
        )

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("host provider received the wrong health contract")

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: dict[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


__all__ = [
    "HostInspection",
    "HostIntegrationsProvider",
    "inspect_host_integrations",
]
