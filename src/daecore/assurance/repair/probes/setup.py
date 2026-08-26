"""Static host-template probes used by assurance repair verification."""

from __future__ import annotations

from dataclasses import dataclass, field

from daecore.assurance.repair.probes.contracts import (
    manual_actions_from_payload,
    probe_status_rank,
)
from daecore.assurance.repair.probes.findings import ProbeFinding

# === Setup-layer drift checks (read-only) ===
#
# `host-templates` composes the static drift probes below (plan-engine
# template currency, static Codex transport, sentinel integrity) into one
# user-scope row. All supported host integration is user-scoped, so the whole
# managed surface is one bucket regardless of how many workspaces are
# registered. Each leaf probe returns a :class:`ProbeFinding` only when it
# has drift to report — ``None`` is the absent-or-healthy case.
#
# Status semantics:
#   OK   — no drift
#   WARN — drift detected, manual intervention suggested
#   FAIL — drift detected AND state is operationally broken (e.g. a Codex
#          config the Codex CLI refuses to load at all)
#   SKIP — check is not applicable (e.g. nothing installed)


@dataclass
class _TemplateDriftScan:
    """The managed surface's plan-engine drift verdict.

    CUSTOMIZED items (operator-edited daecore regions) are carried apart from
    the other stale actions: hand-edits are a legitimate operator state, so a
    row made only of them renders INFO with an acknowledgment path instead of
    a WARN that can never converge without discarding the operator's edits.
    """

    stale: tuple[str, ...] = ()
    customized: tuple[str, ...] = ()
    owned_hosts: tuple[str, ...] = ()
    error: str | None = None        # plan build failed
    unavailable: str | None = None  # setup layer unimportable (global SKIP)


def _template_drift_scan() -> _TemplateDriftScan:
    """Mirror ``setup --check``: plan every adapter without mutating.

    Ownership derives from frozen merge actions: only a current, stale, or
    customized Daecore-managed region marks a host as installed. Mere host
    detection does not imply selection or ownership. The same stale-action
    set (CREATE, STALE_REFRESH, MERGE_SECTION, MERGE_KEYS, CUSTOMIZED) then
    determines drift within an owned host.
    """
    # Keep host-adapter imports lazy so unrelated repair recipes do not load
    # the setup planning stack.
    try:
        from pathlib import Path

        from daecore import _version
        from daecore.setup.cli import _owned_hosts_from_plans
        from daecore.setup.config import load_setup_config
        from daecore.setup.hosts import HOST_KEYS
        from daecore.setup.merge import MergeAction
        from daecore.setup.plan import build_plan
        from daecore.setup.render import build_render_params
    except Exception as exc:  # noqa: BLE001 -- import failure -> SKIP, not crash
        return _TemplateDriftScan(unavailable=f'{type(exc).__name__}: {exc}')

    _STALE_ACTIONS = frozenset({
        MergeAction.CREATE,
        MergeAction.STALE_REFRESH,
        MergeAction.MERGE_SECTION,
        MergeAction.MERGE_KEYS,
        MergeAction.CUSTOMIZED,
    })

    try:
        setup_config = load_setup_config()
        render_params = build_render_params(
            daecore_version=_version.__version__,
            daemon_port=setup_config.daemon_port,
            codex_approval_mode=setup_config.codex_approval_mode,
        )
        plans = build_plan(
            enabled_hosts=dict.fromkeys(HOST_KEYS, True),
            render_params=render_params,
        )
        owned_hosts = _owned_hosts_from_plans(plans)
        for host_plan in plans:
            if host_plan.host not in owned_hosts:
                host_plan.enabled = False
                host_plan.skip_reason = 'no Daecore-owned host artifact found'
    except Exception as exc:  # noqa: BLE001 -- plan error -> WARN, not crash
        return _TemplateDriftScan(error=f'{type(exc).__name__}: {exc}')

    home_dir = Path.home()
    stale: list[str] = []
    customized: list[str] = []
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action not in _STALE_ACTIONS:
                continue
            # Claude Code owns and continuously rewrites its user registry (it holds the
            # user-scope MCP entry). Its re-serialization re-drifts the daecore region's
            # content hash even when the entry is present and correct, so a CUSTOMIZED
            # (hash-only) drift there is cosmetic and never clears — skip it. A missing
            # or template-version-stale entry (CREATE / MERGE_KEYS / STALE_REFRESH) is
            # still real and surfaces normally.
            if (
                host_plan.host == 'claude'
                and item.target_path.name == '.claude.json'
                and action == MergeAction.CUSTOMIZED
            ):
                continue
            # Record the host + a short path so the operator knows
            # which file needs attention without a wall of text.
            try:
                rel = item.target_path.relative_to(home_dir)
                label = f'[{host_plan.host}] ~/{rel}'
            except ValueError:
                label = f'[{host_plan.host}] {item.target_path}'
            if action == MergeAction.CUSTOMIZED:
                customized.append(label)
            else:
                stale.append(label)

    return _TemplateDriftScan(
        stale=tuple(stale),
        customized=tuple(customized),
        owned_hosts=tuple(sorted(owned_hosts)),
    )


@dataclass
class _HostTemplateBucket:
    """Drift accumulated for the user-scoped managed surface."""

    stale_labels: list[str] = field(default_factory=list)
    customized_labels: list[str] = field(default_factory=list)
    orphan_details: list[str] = field(default_factory=list)
    frags: list[str] = field(default_factory=list)
    critical_frags: list[str] = field(default_factory=list)
    arms: set[str] = field(default_factory=set)
    manual: list[str] = field(default_factory=list)
    worst: int = 0

    def add(self, status: str, arm: str, finding: ProbeFinding | None = None) -> None:
        self.arms.add(arm)
        self.worst = max(self.worst, probe_status_rank(status))
        # An arm may declare that ITS state needs a human. The row carries the
        # declaration up so `--fix` refuses without prompting; nothing here
        # knows which arm or which host that might be.
        if finding is not None:
            self.manual.extend(manual_actions_from_payload(finding.payload))
            if probe_status_rank(status) >= probe_status_rank('FAIL'):
                self.critical_frags.append(finding.message)

    def row_payload(self) -> dict:
        payload: dict = {'arms': sorted(self.arms)}
        if self.manual:
            payload['manual_actions'] = list(dict.fromkeys(self.manual))
        return payload

    def empty(self) -> bool:
        return not (
            self.stale_labels or self.customized_labels
            or self.orphan_details or self.frags
        )

    def render(self) -> tuple[str, str, str | None]:
        """(status, message, detail) for this bucket's row."""
        if self.customized_labels and not (
            self.stale_labels or self.orphan_details or self.frags
        ):
            # Hand-edited daecore regions with nothing else wrong: a
            # legitimate operator state, reported as INFO rather than as a
            # WARN only discarding the edits could clear.
            labels = sorted(self.customized_labels)
            sample = ', '.join(labels[:5])
            suffix = f' (+{len(labels) - 5} more)' if len(labels) > 5 else ''
            message = (
                f'{len(labels)} operator-customized host file(s) differ from '
                f'the template: {sample}{suffix} — review with `daecore setup '
                f'--check`'
            )
            return 'INFO', message, None
        parts: list[str] = []
        stale = self.stale_labels + [
            f'{label} (customized)' for label in self.customized_labels
        ]
        if stale:
            sample = ', '.join(stale[:5])
            suffix = f' (+{len(stale) - 5} more)' if len(stale) > 5 else ''
            parts.append(
                f'{len(stale)} host file(s) differ from the current '
                f'templates: {sample}{suffix} — run `daecore setup '
                f'--refresh-templates` to update'
            )
        if self.orphan_details:
            sample = ', '.join(self.orphan_details[:3])
            suffix = f' (+{len(self.orphan_details) - 3} more)' if len(self.orphan_details) > 3 else ''
            parts.append(
                f'{len(self.orphan_details)} owned file(s) have invalid Daecore '
                f'sentinel state: {sample}{suffix} — back up + repair via '
                f'`daecore setup` (`--fix` automates this)'
            )
        parts.extend(self.frags)
        parts = list(dict.fromkeys([
            *self.critical_frags,
            *(part for part in parts if part not in self.critical_frags),
        ]))
        status = 'FAIL' if self.worst >= probe_status_rank('FAIL') else 'WARN'
        if len(parts) > 2:
            message = '; '.join(parts[:2]) + f' (+{len(parts) - 2} more finding(s))'
            return status, message, '; '.join(parts)
        return status, '; '.join(parts), None


def _check_host_templates() -> list[ProbeFinding]:
    """Is every installed host file current, intact, and coherently owned?

    One pass composes the static host-wiring probes: plan-engine template
    currency, static Codex config transport safety, and owned-script
    sentinel integrity. The managed surface is user-scoped, so drift is
    reported ONCE in an unlabeled row no matter how many workspaces are
    registered. Absent optional files contribute nothing, so a healthy
    install renders a single OK row for the whole surface.

    Each drift row carries a bounded ``{'arms': [...]}`` payload so the
    assurance repair adapters can distinguish sentinel recovery from a
    template refresh without parsing the human message.
    """
    from daecore.assurance.repair.probes.mcp import (
        _codex_config_transport_finding,
    )
    from daecore.paths import codex_config_home
    from daecore.setup.sentinel_drift import collect_setup_sentinel_issues

    user = _HostTemplateBucket()

    # The user-scope Codex config is one file. Resolved through the shared
    # helper, not `Path.home()`: Codex reads `$CODEX_HOME` when set, and
    # scanning `~/.codex` regardless meant a custom-home install never had
    # its config read here at all.
    codex_user = _codex_config_transport_finding(
        codex_config_home() / 'config.toml',
    )
    if codex_user is not None:
        user.frags.append(codex_user.message)
        user.add(codex_user.status, 'codex-config', codex_user)

    scan = _template_drift_scan()
    if scan.unavailable is not None:
        rows: list[ProbeFinding] = []
        if not user.empty():
            status, message, detail = user.render()
            rows.append(ProbeFinding(
                'host-templates', status, message,
                payload=user.row_payload(),
                detail=detail,
            ))
        rows.append(ProbeFinding(
            'host-templates', 'SKIP',
            f'setup layer not importable ({scan.unavailable}); '
            'template drift not checked',
        ))
        return rows
    if scan.error is not None:
        user.frags.append(
            f'could not compute setup plan ({scan.error}); run '
            f'`daecore setup --check` manually to verify template state'
        )
        user.add('WARN', 'template-drift')
    for label in scan.stale:
        user.stale_labels.append(label)
        user.add('WARN', 'template-drift')
    for label in scan.customized:
        user.customized_labels.append(label)
        user.add('INFO', 'template-customized')

    for issue in collect_setup_sentinel_issues():
        user.orphan_details.append(issue.detail)
        user.add('WARN', 'sentinel-orphans')

    if not user.empty():
        status, message, detail = user.render()
        return [ProbeFinding(
            'host-templates', status, message,
            payload=user.row_payload(),
            detail=detail,
        )]
    if scan.owned_hosts:
        return [ProbeFinding(
            'host-templates', 'OK',
            f'{", ".join(sorted(scan.owned_hosts))} — all installed host files current',
        )]
    return [ProbeFinding(
        'host-templates', 'SKIP',
        'no Daecore-owned host files installed',
    )]
