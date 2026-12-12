"""Feature-owned assurance provider for managed host integrations."""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore.assurance.campaign import CampaignEstimate, SubjectWatch, digest_identity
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
    # Host configuration files a person edited to launch from a Daecore home, or to name the
    # folder the last move left: only the person can fix them, so they are named.
    entries_inside_home: tuple[Path, ...] = ()
    entries_naming_old_home: tuple[Path, ...] = ()
    # Every managed file, so a change to one can be noticed without planning again.
    target_paths: tuple[Path, ...] = ()


_LAUNCH_KEYS = frozenset({'command', 'args', 'cwd', 'env'})


def _launch_values(document):
    """Every string a host starts a program with: what sits under command, args, cwd or env, at any depth."""
    pending = [(document, False)]
    while pending:
        value, launching = pending.pop()
        if isinstance(value, dict):
            pending.extend((item, launching or str(key).lower() in _LAUNCH_KEYS) for key, item in value.items())
        elif isinstance(value, list):
            pending.extend((item, launching) for item in value)
        elif launching and isinstance(value, str):
            yield value


def _names_folder(text: str, folder: Path) -> bool:
    """Whether a launch value names ``folder`` or a path inside it, however its slashes are written."""
    text = text.replace('\\', '/')
    prefix = str(folder).replace('\\', '/').rstrip('/')
    if os.name == 'nt':
        text, prefix = text.casefold(), prefix.casefold()
    # The whole value, a descendant, or a quoted path inside a command line; never a sibling
    # whose name merely starts the same way.
    return re.search(re.escape(prefix) + r'''(?=$|[/\s"'])''', text) is not None


def _old_home() -> Path | None:
    """The folder the last move left, for as long as that move is remembered."""
    from daecore.daemon.relocation.last_move import last_move_record

    try:
        record = last_move_record()
    except (OSError, ValueError):
        return None
    return None if record is None else Path(record['source'])


def _launch_names(target: Path, folder: Path) -> bool:
    """Whether a host's configuration file starts a program from ``folder``, or points Daecore at it.

    Nothing Daecore renders lives inside the home, so such a path is a hand edit: it stops
    working when the home moves, and one that names the folder a move left never works again.
    Only launch settings count: these files also keep lists of folders a person worked in,
    which may name the home.
    """
    import tomllib

    from daecore.file_read import read_bounded_regular
    from daecore.setup.merge.syntax import syntax_for_suffix

    syntax = syntax_for_suffix(target.suffix)
    if syntax is None and target.suffix != '.toml':
        return False
    try:
        text = read_bounded_regular(target, max_bytes=1024 * 1024).decode('utf-8')
        document = tomllib.loads(text) if syntax is None else syntax.loads(text)
    except (OSError, ValueError, RuntimeError):
        # Planning reports a file it cannot read; an unreadable file launches nothing known.
        return False
    return any(_names_folder(value, folder) for value in _launch_values(document))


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


def managed_sandbox_grants() -> tuple[tuple[str, str], ...]:
    """Each managed host's sandbox principal with the label its grant is reported under.

    Only Windows has host sandboxes to recognise. An inventory that cannot be
    planned trusts no sandbox, so such a grant reads as exposure rather than
    as silently private.
    """
    import os

    if os.name != 'nt':
        return ()
    try:
        return tuple((sandbox.principal, sandbox.label) for sandbox in managed_host_sandboxes())
    except Exception:  # noqa: BLE001 - an unplannable inventory trusts no sandbox
        return ()


def inspect_host_integrations() -> HostInspection:
    """Plan every managed host target without applying any merge."""
    from daecore.paths import home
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
    paths: dict[str, Path] = {}
    failures = 0
    daecore_home, old_home = home(), _old_home()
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
            paths[key] = item.target_path
            # Only what the check judges. An agent app rewrites the rest of its own file
            # during ordinary use, and a whole-file hash would void every scan it overlaps.
            target_facts[key] = {
                "host": plan.host,
                "action": item.merge_plan.action.value,
                "exists": item.expected_exists,
                "template_hash": item.template_hash,
                "preimage_error": bool(item.preimage_error),
                "inside_home": _launch_names(item.target_path, daecore_home),
                "old_home": old_home is not None and _launch_names(item.target_path, old_home),
            }
    facts = tuple(target_facts[key] for key in sorted(target_facts))

    def named(fact: str) -> tuple[Path, ...]:
        return tuple(sorted(paths[key] for key, value in target_facts.items() if value[fact]))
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
        entries_inside_home=named("inside_home"),
        entries_naming_old_home=named("old_home"),
        target_paths=tuple(paths[key] for key in sorted(paths)),
        identity_digest=digest_identity(
            {
                "schema": "daecore.host-assurance.v4",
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
    # 8: whether agent apps still send their model is the Model reporting check.
    provider_version = "8"

    def __init__(
        self,
        *,
        inspector: Callable[[], HostInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._inspector = inspector or inspect_host_integrations
        self._clock = clock
        # An agent app file that setup or a person rewrites is re-checked on the next pass.
        self._watch = SubjectWatch(clock)
        self.evidence_changed_at = self._watch.evidence_changed_at

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        inspection = self._inspector()
        self._watch.look(inspection.target_paths)
        counts = {
            "customized_targets": inspection.customized_targets,
            "drifted_targets": inspection.drifted_targets,
            "managed_hosts": inspection.managed_hosts,
            "planning_failures": inspection.planning_failures,
            "targets": inspection.targets,
            "targets_inside_home": len(inspection.entries_inside_home),
            "targets_naming_old_home": len(inspection.entries_naming_old_home),
        }
        if inspection.planning_failures:
            verdict, reason = ObservationVerdict.FAIL, "host_plan_failed"
        elif not inspection.managed_hosts and not inspection.targets:
            verdict, reason = ObservationVerdict.NOT_APPLICABLE, "host_integration_not_installed"
        elif inspection.entries_naming_old_home:
            # First: that tool cannot reach Daecore at all until its entry changes.
            verdict, reason = ObservationVerdict.WARN, "host_entry_names_old_home"
        elif inspection.entries_inside_home:
            # Named before drift: setup fixes its own entry, but only the person can fix their edit.
            verdict, reason = ObservationVerdict.WARN, "host_entry_inside_home"
        elif inspection.drifted_targets or inspection.customized_targets:
            verdict, reason = ObservationVerdict.WARN, "host_integration_drift"
        else:
            verdict, reason = ObservationVerdict.PASS, "host_integrations_verified"
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )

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


class ModelReportingProvider:
    """Whether the agent apps that send their model with each call still do.

    A write that arrived without it kept only the model the agent declared.
    The latest write decides, so a fixed app clears the warning with its next
    write; with no recent write from such an app there is nothing to judge.
    """

    provider_id = "host.model-reporting.provider"
    provider_version = "1"

    def __init__(
        self,
        *,
        inspector: Callable[[], ModelEvidenceInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._inspector = inspector or inspect_model_evidence
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("model reporting provider received the wrong health contract")
        try:
            evidence = self._inspector()
        except OSError:
            verdict, reason = ObservationVerdict.WARN, "host_model_evidence_unavailable"
            counts, measures = {"unavailable_sources": 1}, {}
        else:
            counts = {"writes_without_model_evidence": evidence.without_evidence}
            # The window of recent writes moves with every call, so how many it
            # holds is a measure; the writes that lacked their model stay a fact.
            measures = {"model_evidence_writes": evidence.writes}
            if not evidence.writes:
                verdict, reason = ObservationVerdict.NOT_APPLICABLE, "host_model_evidence_unused"
            elif evidence.latest_without_evidence:
                verdict, reason = ObservationVerdict.WARN, "host_model_evidence_missing"
            else:
                verdict, reason = ObservationVerdict.PASS, "host_model_evidence_current"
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
    "ModelReportingProvider",
    "inspect_host_integrations",
    "inspect_model_evidence",
]
