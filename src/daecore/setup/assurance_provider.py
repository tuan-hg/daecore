"""Feature-owned assurance provider for managed host integrations."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore.assurance.campaign import CampaignEstimate, digest_identity
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.observability.event_log import recent_model_evidence
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class HostInspection:
    managed_hosts: int
    targets: int
    drifted_targets: int
    customized_targets: int
    planning_failures: int
    identity_digest: str


def _plan_host_inventory():
    """Plan every host in the inventory without applying any merge.

    All supported integration is user-scoped, so one plan over the host
    inventory covers the complete managed surface and takes no project
    roots.
    """
    from daecore import __version__
    from daecore.setup.config import load_setup_config
    from daecore.setup.hosts import HOST_KEYS
    from daecore.setup.plan import build_plan
    from daecore.setup.render import build_render_params

    setup_config = load_setup_config()
    params = build_render_params(
        daecore_version=__version__,
        daemon_port=setup_config.daemon_port,
        codex_approval_mode=setup_config.codex_approval_mode,
    )
    return build_plan(
        enabled_hosts=dict.fromkeys(HOST_KEYS, True),
        render_params=params,
    )


def owned_hosts(plans) -> frozenset[str]:
    """The hosts whose artifacts carry Daecore's own marker: the managed hosts.

    Ownership is a plan fact — an installed marker that is current, stale,
    or customized — never detection of the host's root, so a host that
    merely exists on the machine is not managed. Removing what an earlier
    version left in a file no current row declares is cleanup, not
    ownership. Setup's managed refresh reads this same fact.
    """
    from daecore.setup.merge.types import MergeAction

    ownership_actions = {
        MergeAction.NOOP,
        MergeAction.STALE_REFRESH,
        MergeAction.CUSTOMIZED,
    }
    return frozenset(
        plan.host
        for plan in plans
        if plan.host != 'shared'
        and any(item.retires is None and item.merge_plan.action in ownership_actions for item in plan.items)
    )


def managed_host_sandboxes():
    """Sandbox principals of the hosts Daecore manages on this platform.

    The daemon reports a read grant held by one of these as that host's
    sandbox. The same ownership fact drives the host-integration provider
    below, so health and Doctor cannot disagree about which hosts are
    managed.
    """
    from daecore.setup.hosts import host_sandboxes

    return host_sandboxes(owned_hosts(_plan_host_inventory()))


def inspect_host_integrations() -> HostInspection:
    """Plan every managed host target without applying any merge."""
    from daecore.setup.merge.types import MergeAction

    drift_actions = {
        MergeAction.CREATE,
        MergeAction.MERGE_KEYS,
        MergeAction.MERGE_SECTION,
        MergeAction.ORPHAN_FILE_NO_MARKER,
        MergeAction.AWAITS_HOST_FILE,
        MergeAction.STALE_REFRESH,
    }
    target_facts: dict[str, dict[str, object]] = {}
    failures = 0
    plans = _plan_host_inventory()
    owned = owned_hosts(plans)
    managed = set(owned)
    for plan in plans:
        if plan.planning_error is not None and (
            not plan.evaluated or plan.host == 'shared' or plan.host in owned
        ):
            failures += 1
        for item in plan.items:
            # A host Daecore does not manage still reports what an earlier
            # version left behind there.
            if plan.host != 'shared' and plan.host not in owned and item.retires is None:
                continue
            key = digest_identity(
                {
                    "host": plan.host,
                    "target": str(item.target_path.resolve(strict=False)).casefold(),
                }
            )
            target_facts[key] = {
                "host": plan.host,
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


@dataclass(frozen=True, slots=True)
class ModelEvidenceInspection:
    """Recent memory writes from hosts that send the model with each call."""

    writes: int
    without_evidence: int
    latest_without_evidence: bool


def inspect_model_evidence(home: Path | None = None) -> ModelEvidenceInspection:
    """Recent writes from hosts with a per-call model adapter, from the audit log.

    Such a host's write that arrived without host evidence means the host
    stopped sending the model, or something between it and Daecore dropped
    it; the write then fell back to the agent's declaration.
    """
    from daecore.paths import home as daecore_home

    reported = recent_model_evidence(home or daecore_home())
    return ModelEvidenceInspection(
        writes=len(reported),
        without_evidence=reported.count(False),
        latest_without_evidence=bool(reported) and not reported[-1],
    )


class HostIntegrationsProvider:
    provider_id = "host.integrations.provider"
    # 5: the recent writes counted are a measure, not an observation fact.
    provider_version = "5"

    def __init__(
        self,
        *,
        inspector: Callable[[], HostInspection] | None = None,
        evidence_inspector: Callable[[], ModelEvidenceInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._inspector = inspector or inspect_host_integrations
        self._evidence_inspector = evidence_inspector or inspect_model_evidence
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        inspection = self._inspector()
        evidence = self._evidence_inspector()
        counts = {
            "customized_targets": inspection.customized_targets,
            "drifted_targets": inspection.drifted_targets,
            "managed_hosts": inspection.managed_hosts,
            "planning_failures": inspection.planning_failures,
            "targets": inspection.targets,
            "writes_without_model_evidence": evidence.without_evidence,
        }
        # The window of recent writes moves with every call, so how many it
        # holds is a measure; the writes that lacked their model stay a fact.
        measures = {"model_evidence_writes": evidence.writes}
        if inspection.planning_failures:
            verdict, reason = ObservationVerdict.FAIL, "host_plan_failed"
        elif not inspection.managed_hosts and not inspection.targets:
            verdict, reason = ObservationVerdict.NOT_APPLICABLE, "host_integration_not_installed"
        elif inspection.drifted_targets or inspection.customized_targets:
            verdict, reason = ObservationVerdict.WARN, "host_integration_drift"
        elif evidence.latest_without_evidence:
            verdict, reason = ObservationVerdict.WARN, "host_model_evidence_missing"
        else:
            verdict, reason = ObservationVerdict.PASS, "host_integrations_verified"
        return self._result(verdict, reason, counts, measures)

    def campaign_estimate(self, health: HealthContract) -> CampaignEstimate:
        self._require_health(health)
        inspection = self._inspector()
        return CampaignEstimate(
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
        measures: dict[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
            measures=measures,
        )


__all__ = [
    "HostInspection",
    "HostIntegrationsProvider",
    "ModelEvidenceInspection",
    "inspect_host_integrations",
    "inspect_model_evidence",
]
