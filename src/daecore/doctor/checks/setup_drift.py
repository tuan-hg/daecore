"""Setup-layer template and schema drift doctor checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from daecore.doctor.checks._common import (
    DoctorFinding,
    WorkspaceTarget,
    _store_presence,
    doctor_status_rank,
)
from daecore.doctor.setup_drift import HOOK_TARGETS, collect_setup_sentinel_issues
from daecore.doctor.signals import EncStoreFailure
from daecore.paths import home

# === Setup-layer drift checks (read-only) ===
#
# `host-templates` composes the static drift probes below (plan-engine
# template currency, .mcp.json paths + hashes, static Codex transport,
# sentinel integrity, dispatcher scope coherence) into scope-partitioned
# rows; `host-runtime` composes the behavioral probes (conversation
# receipts, live Codex wiring) into one install-global row. Each probe
# returns a :class:`DoctorFinding` only when it has drift to report —
# ``None`` is the absent-or-healthy case — so healthy installs render one
# row per merged check instead of a ✓ per file.
#
# Status semantics:
#   OK   — no drift
#   WARN — drift detected, manual intervention suggested
#   FAIL — drift detected AND state is operationally broken (e.g. a Codex
#          config the Codex CLI refuses to load at all)
#   SKIP — check is not applicable (e.g. nothing installed)


def _split_scope_finding(project_root: Path) -> DoctorFinding | None:
    """WARN when a chain dispatcher references daecore hooks that live user-scope.

    A project's ``.claude/hooks/chains/*`` dispatcher references hook
    files by name. If the user installed daecore user-scope (default)
    AND a dispatcher entry still names a project-scope daecore hook,
    the dispatcher won't find it — "everything says installed, nothing
    fires." Detect that exact mismatch (not merely the directory layout)
    so the WARN clears once the operator scrubs stale dispatcher refs.
    """
    user_hooks_dir = Path.home() / '.claude' / 'hooks'
    user_hooks_present = any(
        (user_hooks_dir / target.subdir / target.filename).exists()
        for target in HOOK_TARGETS
    )
    project_chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if not (user_hooks_present and project_chains_dir.is_dir()):
        return None

    # Hook stems without `.js` so the search matches both `'../sub/name'`
    # and `'../sub/name.js'` dispatcher import patterns.  Map stem → sub so
    # the predicate can verify the dispatcher reference would actually fail
    # to resolve (project-scope hook file absent) before flagging — a
    # dispatcher reference with a working project-scope file in place is a
    # dual-install, not a split-scope mismatch.
    hook_stem_to_sub = {
        target.filename.removesuffix('.js'): target.subdir for target in HOOK_TARGETS
    }
    stale_targets: list[str] = []
    try:
        dispatcher_files = sorted(project_chains_dir.glob('*.js'))
    except OSError:
        dispatcher_files = []
    for dispatcher in dispatcher_files:
        try:
            text = dispatcher.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        for stem, sub in hook_stem_to_sub.items():
            if stem not in text:
                continue
            project_hook = project_root / '.claude' / 'hooks' / sub / f'{stem}.js'
            if project_hook.exists():
                continue  # dispatcher reference resolves at project-scope
            stale_targets.append(f'{dispatcher.name} -> {stem}')
            break  # one stale reference per dispatcher is enough to flag

    if stale_targets:
        sample = ', '.join(stale_targets[:3])
        return DoctorFinding(
            'host-templates', 'WARN',
            f'user-scope daecore hooks at {user_hooks_dir} but project chain '
            f'dispatcher still references project-scope paths ({sample}). '
            f'Remove stale dispatcher refs before relying on user-scope hooks, '
            f'or `daecore setup --scope project` to keep hooks project-scope '
            f'so the dispatcher reaches them.',
        )
    return None


@dataclass(frozen=True)
class _TemplateDriftScan:
    """One root's plan-engine drift verdict, partitioned by target scope.

    CUSTOMIZED items (operator-edited daecore regions) are carried apart from
    the other stale actions: hand-edits are a legitimate operator state, so a
    row made only of them renders INFO with an acknowledgment path instead of
    a WARN that can never converge without discarding the operator's edits.
    """

    user_stale: tuple[str, ...] = ()
    project_stale: tuple[str, ...] = ()
    user_customized: tuple[str, ...] = ()
    project_customized: tuple[str, ...] = ()
    owned_hosts: tuple[str, ...] = ()
    error: str | None = None        # plan build failed for this root
    unavailable: str | None = None  # setup layer unimportable (global SKIP)


def _template_drift_scan(project_root: Path) -> _TemplateDriftScan:
    """Plan-engine template currency for one root, split user/project scope.

    Uses the same plan engine and host-resolution logic as
    ``daecore setup --check`` so the two surfaces agree: every adapter is
    planned read-only, then only hosts with Daecore-owned artifacts remain in
    scope. Mere host detection does not imply selection or ownership. The same
    stale-action set (CREATE, STALE_REFRESH, MERGE_SECTION, MERGE_KEYS,
    CUSTOMIZED) then determines drift within an owned host.
    """
    # Lazy imports avoid a circular dependency at module load time
    # (doctor -> setup is a layering inversion that is safe when deferred).
    try:
        from daecore import _version
        from daecore.setup.cli import HOST_NAMES, _owned_hosts_from_plans
        from daecore.setup.config import load_setup_config
        from daecore.setup.detection import detect_all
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
        setup_config = load_setup_config(None)
        signals = detect_all(project_root)
        # Mirror ``setup --check`` exactly: inspect every adapter without
        # mutating, then derive host scope from frozen merge actions. Detection
        # proves only that a host is available; it is not consent or ownership.
        enabled: dict[str, bool] = dict.fromkeys(HOST_NAMES, True)
        # Mirror the bake rule: only a real, existing daecore.toml is baked
        # into the rendered config; a convention-only workspace has none, and an
        # empty value is tolerated by templates + loader. This keeps the drift
        # render consistent with what `setup` actually writes.
        _toml = (project_root / 'daecore.toml').resolve()
        render_params = build_render_params(
            daecore_version=_version.__version__,
            daemon_port=setup_config.daemon_port,
            daemon_bind_host=setup_config.daemon_bind_host,
            config_path=str(_toml) if _toml.exists() else '',
            codex_approval_mode=setup_config.codex_approval_mode,
        )
        plans = build_plan(
            signals=signals,
            enabled_hosts=enabled,
            setup_config=setup_config,
            render_params=render_params,
            project_root=project_root,
            agents_md_strategy='prefer-plural',
        )
        owned_hosts = _owned_hosts_from_plans(plans)
        for host_plan in plans:
            if host_plan.host not in owned_hosts:
                host_plan.enabled = False
                host_plan.skip_reason = 'no Daecore-owned host artifact found'
    except Exception as exc:  # noqa: BLE001 -- plan error -> WARN, not crash
        return _TemplateDriftScan(error=f'{type(exc).__name__}: {exc}')

    home_dir = Path.home()
    user_stale: list[str] = []
    project_stale: list[str] = []
    user_customized: list[str] = []
    project_customized: list[str] = []
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action not in _STALE_ACTIONS:
                continue
            # Claude Code owns and continuously rewrites ~/.claude.json (it holds the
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
            customized = action == MergeAction.CUSTOMIZED
            # Record the host + a short path so the operator knows
            # which file needs attention without a wall of text.
            try:
                rel = item.target_path.relative_to(home_dir)
                label = f'[{host_plan.host}] ~/{rel}'
                (user_customized if customized else user_stale).append(label)
                continue
            except ValueError:
                pass
            try:
                label = str(item.target_path.relative_to(project_root))
            except ValueError:
                label = str(item.target_path)
            label = f'[{host_plan.host}] {label}'
            (project_customized if customized else project_stale).append(label)

    return _TemplateDriftScan(
        user_stale=tuple(user_stale),
        project_stale=tuple(project_stale),
        user_customized=tuple(user_customized),
        project_customized=tuple(project_customized),
        owned_hosts=tuple(sorted(owned_hosts)),
    )


# Arms whose repair is the idempotent sentinel-scoped engine pass (orphan
# backup + re-render of broken/orphaned files). Rows made ONLY of these keep
# the approval-free AUTO tier their standalone checks had; any other arm in
# the row means the repair may rewrite a working-but-stale file → PROMPT.
HOST_TEMPLATE_AUTO_ARMS: frozenset[str] = frozenset({
    'sentinel-orphans', 'split-scope',
})

@dataclass
class _HostTemplateBucket:
    """Drift accumulated for one scope (user-global or one workspace)."""

    stale_labels: list[str] = field(default_factory=list)
    customized_labels: list[str] = field(default_factory=list)
    orphan_details: list[str] = field(default_factory=list)
    frags: list[str] = field(default_factory=list)
    critical_frags: list[str] = field(default_factory=list)
    arms: set[str] = field(default_factory=set)
    manual: list[str] = field(default_factory=list)
    worst: int = 0

    def add(self, status: str, arm: str, finding: DoctorFinding | None = None) -> None:
        self.arms.add(arm)
        self.worst = max(self.worst, doctor_status_rank(status))
        # An arm may declare that ITS state needs a human. The row carries the
        # declaration up so `--fix` refuses without prompting; nothing here
        # knows which arm or which host that might be.
        if finding is not None:
            from daecore.doctor.remediation import manual_actions_from_payload

            self.manual.extend(manual_actions_from_payload(finding.payload))
            if doctor_status_rank(status) >= doctor_status_rank('FAIL'):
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
                f'{len(self.orphan_details)} hook file(s) have invalid Daecore '
                f'sentinel state: {sample}{suffix} — back up + repair via '
                f'`daecore setup` (`--fix` automates this)'
            )
        parts.extend(self.frags)
        parts = list(dict.fromkeys([
            *self.critical_frags,
            *(part for part in parts if part not in self.critical_frags),
        ]))
        status = 'FAIL' if self.worst >= doctor_status_rank('FAIL') else 'WARN'
        if len(parts) > 2:
            message = '; '.join(parts[:2]) + f' (+{len(parts) - 2} more finding(s))'
            return status, message, '; '.join(parts)
        return status, '; '.join(parts), None


def _check_host_templates(targets: list[WorkspaceTarget]) -> list[DoctorFinding]:
    """Is every installed host file current, intact, and coherently scoped?

    One pass over the workspace targets composes the static host-wiring
    probes: plan-engine template currency, project ``.mcp.json`` path
    resolution and template/content-hash currency, static Codex config
    transport safety, hook sentinel integrity, and chain-dispatcher scope
    coherence.

    Findings are partitioned by target scope: drift in user-scope files
    (``~/.claude/*``, ``~/.codex/*``, ``~/.claude.json``) is reported ONCE
    in an unlabeled row no matter how many workspaces are registered; drift
    in project files surfaces as one labeled row per affected workspace.
    Absent optional files contribute nothing, so a healthy install renders
    a single OK row for the whole surface.

    Each drift row carries a ``{'arms': [...]}`` payload so ``--fix`` can
    keep sentinel-scoped repairs on the AUTO tier (see
    :data:`HOST_TEMPLATE_AUTO_ARMS`) while template re-renders stay PROMPT.
    """
    from daecore.doctor.checks.mcp_surface import (
        _codex_config_transport_finding,
        _mcp_json_paths_finding,
        _mcp_json_template_hash_finding,
    )

    home_dir = Path.home()

    def _user_scope(path: Path) -> bool:
        try:
            path.relative_to(home_dir)
        except ValueError:
            return False
        return True

    user = _HostTemplateBucket()
    user_seen: set[str] = set()
    owned_hosts: set[str] = set()
    any_scan_ran = False
    setup_unavailable: str | None = None
    rows: list[DoctorFinding] = []

    # The user-scope Codex config is one file — probe it once, not per root.
    # Resolved through the shared helper, not `home_dir`: Codex reads
    # `$CODEX_HOME` when set, and scanning `~/.codex` regardless meant a
    # custom-home install never had its config read here at all, while the
    # live-wiring check deferred its own finding to this scan.
    from daecore.paths import codex_config_home

    codex_user = _codex_config_transport_finding(
        codex_config_home() / 'config.toml',
    )
    if codex_user is not None:
        user.frags.append(codex_user.message)
        user.add(codex_user.status, 'codex-config', codex_user)

    for target in targets:
        root = target.root
        ws = _HostTemplateBucket()

        scan = _template_drift_scan(root)
        if scan.unavailable is not None:
            # Recorded and skipped, never returned from inside the loop: the
            # user-scope bucket is filled BEFORE this loop, so an early return
            # here dropped a statically-broken Codex config — a FAIL the Codex
            # CLI refuses to launch on — and reported only the SKIP. A broken
            # setup layer and a broken host config are exactly the compound
            # failure this check exists to surface; the quiet half must not
            # swallow the loud one.
            setup_unavailable = setup_unavailable or scan.unavailable
            continue
        any_scan_ran = True
        if scan.error is not None:
            ws.frags.append(
                f'could not compute setup plan ({scan.error}); run '
                f'`daecore setup --check` manually to verify template state'
            )
            ws.add('WARN', 'template-drift')
        owned_hosts.update(scan.owned_hosts)
        for label in scan.user_stale:
            if label not in user_seen:
                user_seen.add(label)
                user.stale_labels.append(label)
                user.add('WARN', 'template-drift')
        for label in scan.project_stale:
            ws.stale_labels.append(label)
            ws.add('WARN', 'template-drift')
        for label in scan.user_customized:
            if label not in user_seen:
                user_seen.add(label)
                user.customized_labels.append(label)
                user.add('INFO', 'template-customized')
        for label in scan.project_customized:
            ws.customized_labels.append(label)
            ws.add('INFO', 'template-customized')

        for probe in (
            _mcp_json_paths_finding,
            _mcp_json_template_hash_finding,
        ):
            found = probe(root)
            if found is not None:
                ws.frags.append(found.message)
                ws.add(found.status, 'mcp-json', found)

        codex_project = _codex_config_transport_finding(root / '.codex' / 'config.toml')
        if codex_project is not None:
            ws.frags.append(codex_project.message)
            ws.add(codex_project.status, 'codex-config', codex_project)

        split = _split_scope_finding(root)
        if split is not None:
            ws.frags.append(split.message)
            ws.add(split.status, 'split-scope', split)

        for issue in collect_setup_sentinel_issues(root):
            if _user_scope(issue.path):
                if str(issue.path) not in user_seen:
                    user_seen.add(str(issue.path))
                    user.orphan_details.append(issue.detail)
                    user.add('WARN', 'sentinel-orphans')
            else:
                ws.orphan_details.append(issue.detail)
                ws.add('WARN', 'sentinel-orphans')

        if not ws.empty():
            status, message, detail = ws.render()
            rows.append(DoctorFinding(
                'host-templates', status, message,
                payload=ws.row_payload(),
                detail=detail,
                workspace=target.label,
                workspace_id=target.workspace_id,
            ))

    if not user.empty():
        status, message, detail = user.render()
        # The unlabeled row leads: user-scope facts apply to the whole install.
        rows.insert(0, DoctorFinding(
            'host-templates', status, message,
            payload=user.row_payload(),
            detail=detail,
        ))

    if setup_unavailable is not None:
        # Alongside whatever the non-plan probes DID establish, not instead of
        # it: the drift scan is only one arm of this row.
        rows.append(DoctorFinding(
            'host-templates', 'SKIP',
            f'setup layer not importable ({setup_unavailable}); '
            'template drift not checked',
        ))
    if rows:
        return rows
    if not any_scan_ran:
        return [DoctorFinding('host-templates', 'SKIP', 'no workspace targets to scan')]
    if owned_hosts:
        return [DoctorFinding(
            'host-templates', 'OK',
            f'{", ".join(sorted(owned_hosts))} — all installed host files current',
        )]
    return [DoctorFinding(
        'host-templates', 'SKIP',
        'no Daecore-owned host files installed',
    )]


def _registry_project_roots() -> list[Path]:
    """Enabled workspace roots from the registry; empty when unreadable."""
    try:
        from daecore.workspace.registry import load_registry_cached

        registry = load_registry_cached()
        if registry is not None:
            return [
                Path(entry.root_path)
                for entry in registry.enabled_workspaces()
            ]
    except Exception:  # noqa: BLE001 - the workspace-registry check owns that surface
        pass
    return []


_RECEIPT_ATTENTION_DAYS = 7
"""A host whose latest receipt is older than this is dormant, not actionable.

Only a NEW session in a host can supersede its latest receipt, so without a
bound one stale degraded receipt from a rarely-used host keeps the whole
install amber indefinitely for an operator who lives in another host."""


def _receipt_age_days(receipt) -> float | None:
    """Days since the receipt was last seen, or None when unparseable."""
    from datetime import UTC, datetime

    try:
        seen = datetime.fromisoformat(
            str(receipt.last_seen_at).replace('Z', '+00:00'),
        )
    except ValueError:
        return None
    if seen.tzinfo is None:
        seen = seen.replace(tzinfo=UTC)
    return max(0.0, (datetime.now(UTC) - seen).total_seconds() / 86400.0)


def _context_binding_finding(
    project_roots: Sequence[Path] | None = None,
) -> DoctorFinding:
    """Verify installed V3 SessionStart hooks reach validated receipts.

    Install-global and judged per HOST, never per workspace: receipts live
    in one home-scoped file, and hook installs are user-scope plus the
    registered workspace roots. Only a host actively producing degraded or
    unhanded sessions inside the attention window is actionable; a dormant
    host (stale receipts, or none at all — the operator simply does not use
    it) is reported without warning, because nothing short of using that
    host can clear it.
    """
    from daecore.agent_use.binding import read_receipts

    if project_roots is None:
        project_roots = _registry_project_roots()

    hook_candidates = {
        'claude-code': (
            Path.home() / '.claude' / 'hooks' / 'session'
            / 'session-daecore-first-banner.js',
            *(
                root / '.claude' / 'hooks' / 'session'
                / 'session-daecore-first-banner.js'
                for root in project_roots
            ),
        ),
        'codex-cli': (
            Path.home() / '.codex' / 'hooks' / 'daecore-context-bind.js',
        ),
        'cursor-agent': (
            Path.home() / '.cursor' / 'hooks' / 'daecore-context-bind.js',
            *(
                root / '.cursor' / 'hooks' / 'daecore-context-bind.js'
                for root in project_roots
            ),
        ),
    }
    installed: dict[str, Path] = {}
    for adapter, candidates in hook_candidates.items():
        target = next((path for path in candidates if path.is_file()), None)
        if target is not None:
            installed[adapter] = target
    if not installed:
        return DoctorFinding(
            'host-runtime',
            'SKIP',
            'no AgentUse V3 context-binding hook is installed',
        )

    stale: list[str] = []
    for adapter, path in installed.items():
        try:
            text = path.read_text(encoding='utf-8')
        except OSError as exc:
            return DoctorFinding(
                'host-runtime',
                'WARN',
                f'could not inspect {adapter} context-binding hook: {exc}',
            )
        if "['_context-bind']" not in text:
            stale.append(adapter)
    if stale:
        return DoctorFinding(
            'host-runtime',
            'WARN',
            'installed SessionStart hook does not invoke the AgentUse V3 '
            f'context-binding bridge for: {", ".join(sorted(stale))}. '
            'Run `daecore setup --refresh-templates`.',
        )

    receipts_path = home() / 'conversation-receipts.jsonl'
    try:
        receipts = read_receipts(receipts_path)
    except Exception as exc:  # noqa: BLE001 - malformed state must become a finding
        return DoctorFinding(
            'host-runtime',
            'WARN',
            f'conversation receipt state is not valid: {type(exc).__name__}: {exc}',
        )
    if not receipts:
        return DoctorFinding(
            'host-runtime',
            'WARN',
            f'V3 hooks are installed but {receipts_path} has no validated receipts. '
            'Start a fresh host session after running `daecore setup`.',
        )

    by_host: dict[str, list] = {}
    for receipt in receipts:
        by_host.setdefault(receipt.host_adapter_id, []).append(receipt)

    actionable: list[str] = []
    healthy: list[str] = []
    dormant: list[str] = []
    unused = sorted(set(installed) - set(by_host))
    for adapter in sorted(set(installed) & set(by_host)):
        latest = by_host[adapter][-1]
        age = _receipt_age_days(latest)
        recent = age is not None and age <= _RECEIPT_ATTENTION_DAYS
        degraded = latest.status == 'degraded' or latest.degradation_codes
        unhanded = latest.last_handoff_status != 'handed_off'
        if recent and (degraded or unhanded):
            causes: list[str] = []
            if unhanded:
                causes.append('handoff failed')
            if degraded:
                causes.append(
                    'degraded: '
                    + (', '.join(latest.degradation_codes) or latest.status)
                )
            actionable.append(f'{adapter} ({"; ".join(causes)})')
        elif recent:
            healthy.append(
                f'{adapter} (today)'
                if age < 1
                else f'{adapter} ({age:.0f}d ago)'
            )
        else:
            dormant.append(adapter)

    if actionable:
        return DoctorFinding(
            'host-runtime',
            'WARN',
            f'latest session: {"; ".join(actionable)} — start a fresh '
            'session in that host once `daecore status` reports the daemon '
            'healthy; degraded receipts describe the daemon/corpus at bind '
            'time, not the templates.',
        )
    parts: list[str] = []
    if healthy:
        parts.append('validated: ' + ', '.join(healthy))
    if dormant:
        parts.append('dormant: ' + ', '.join(dormant))
    if unused:
        parts.append('unused: ' + ', '.join(unused))
    return DoctorFinding(
        'host-runtime',
        'OK',
        '; '.join(parts) or f'{len(receipts)} conversation receipt(s) recorded',
    )


def _check_host_runtime(
    targets: Sequence[WorkspaceTarget] | None = None,
) -> DoctorFinding:
    """Behavioral host-integration evidence, once per install, judged per host.

    Two arms compose into one row:

      - conversation receipts — installed V3 SessionStart hooks reaching
        validated receipts, with dormant/unused hosts non-actionable;
      - live Codex wiring — CODEX_HOME coherence and ``codex mcp list``,
        which only Codex needs because it resolves its config outside the
        workspace.

    An absent arm (Codex not wired for Daecore) contributes nothing; the
    worst present arm decides the row's status.
    """
    from daecore.doctor.checks.mcp_surface import _codex_runtime_finding

    project_roots = (
        list(dict.fromkeys(target.root for target in targets))
        if targets is not None
        else _registry_project_roots()
    )
    binding = (
        _context_binding_finding(project_roots)
        if targets is not None
        else _context_binding_finding()
    )
    codex = _codex_runtime_finding(project_roots)
    if codex is None:
        return binding
    if binding.status == 'SKIP':
        # No V3 hooks anywhere, but Codex is wired — the codex arm is the row.
        return codex
    status = (
        binding.status
        if doctor_status_rank(binding.status) >= doctor_status_rank(codex.status)
        else codex.status
    )
    return DoctorFinding('host-runtime', status, f'{binding.message}; {codex.message}')


def _ecs_schema_version_probe(home_root: Path) -> DoctorFinding | None:
    """Probe ``encrypted_schema_version`` on every ``<home>/projects/*/store.enc``.

    Returns:
      - ``None`` when ECS is active but no encrypted stores exist yet
        (the caller falls through to the JSONL probe).
      - A ``SKIP`` finding when the keystore returns a weaker tier than
        needed to derive per-project keys (conservative: never let an
        unreachable keystore manifest as a drift WARN).
      - A ``WARN`` finding when one or more stores carry a version that
        differs from the runtime constant.
      - An ``OK`` finding when every encrypted store matches.
    """
    projects_dir = home_root / 'projects'
    if not projects_dir.exists():
        return None
    enc_stores = sorted(
        p / 'store.enc'
        for p in projects_dir.iterdir()
        if p.is_dir() and (p / 'store.enc').exists()
    )
    if not enc_stores:
        return None
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.keys import derive_project_key
        from daecore.storage.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
        )
        from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
        from daecore.storage.fs_safety import StoreFsUnsafeError
    except ImportError as exc:
        return DoctorFinding(
            'store-schema', 'SKIP',
            f'encrypted-store dependency unavailable: {exc}',
        )
    try:
        verdict = _keystore.resolve_key(
            config=None,
            encryption_required=False,
            create=False,
            existing_store=True,
        )
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'store-schema', 'SKIP',
            f'cannot resolve master key for ECS schema probe: {exc}',
        )
    # Conservative: same rule as page-checksum-mismatch — weaker tier or
    # missing key means the right per-project key cannot be derived, so
    # the probe is skipped rather than spuriously WARN'd.
    if (
        verdict.key is None
        or verdict.backend is _keystore.KeystoreBackend.MACHINE_DERIVED
        or verdict.backend is _keystore.KeystoreBackend.UNAVAILABLE
    ):
        return DoctorFinding(
            'store-schema', 'SKIP',
            'ECS schema-version probe skipped: keystore returned weaker '
            'tier than required to derive per-project key',
        )
    master_key = verdict.key
    drift: list[tuple[str, str]] = []  # (project_id, found_version)
    probe_errors: list[str] = []
    for store_path in enc_stores:
        project_id = store_path.parent.name
        try:
            project_key = derive_project_key(master_key, project_id)
            conn = open_encrypted_db(
                store_path,
                project_key,
                mode='recovery-ro',
            )
        except (
            EncryptedDbUnavailable,
            StoreFsUnsafeError,
            ValueError,
            TypeError,
        ) as exc:
            probe_errors.append(f'{project_id} ({type(exc).__name__})')
            continue
        try:
            row = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'",
            ).fetchone()
        except Exception as exc:  # noqa: BLE001 — table might be missing
            probe_errors.append(f'{project_id} (meta read raised {type(exc).__name__})')
            row = None
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        if row is None:
            # Pre-meta-table store; treat as drift only when there is no
            # row, since the runtime always stamps the row on open.
            drift.append((project_id, 'missing'))
            continue
        # sqlcipher3 rows index either by name or by position; normalize.
        found_raw = row[0] if not hasattr(row, 'keys') else row['value']
        if str(found_raw) != str(ENCRYPTED_SCHEMA_VERSION):
            drift.append((project_id, str(found_raw)))
    if drift:
        affected_ids = tuple(pid for pid, _v in drift)
        first = '; '.join(f'{p}={v}' for p, v in drift[:3])
        return DoctorFinding(
            'store-schema', 'WARN',
            f'{len(drift)} encrypted store(s) report encrypted_schema_version '
            f'!= {ENCRYPTED_SCHEMA_VERSION}: {first}'
            f'{" (+more)" if len(drift) > 3 else ""}. Setup will not convert '
            'a non-current store; restore a current-schema backup or run the '
            'runtime that owns the stored schema.',
            payload=EncStoreFailure(
                failure_mode='ecs_schema_version_drift',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=affected_ids,
                detail=(
                    f'runtime ENCRYPTED_SCHEMA_VERSION={ENCRYPTED_SCHEMA_VERSION}; '
                    f'drifting: {first}'
                ),
            ),
        )
    if probe_errors:
        return DoctorFinding(
            'store-schema', 'WARN',
            f'{len(probe_errors)} encrypted store(s) could not be probed for '
            f'encrypted_schema_version: {", ".join(probe_errors[:5])}',
        )
    return DoctorFinding(
        'store-schema', 'OK',
        f'{len(enc_stores)} encrypted store(s) at '
        f'encrypted_schema_version={ENCRYPTED_SCHEMA_VERSION}',
    )


def _check_store_schema(config) -> DoctorFinding:
    """Report encrypted-store schema drift from the current runtime.

    This is the read-only counterpart to install's encrypted-store probe.
    Ordinary runtime and install paths never convert a non-current store.

    The canonical store is ``<home>/projects/default/store.enc``. Enumerate it and
    compare its ``daecore_meta.encrypted_schema_version`` row against the
    runtime's ``ENCRYPTED_SCHEMA_VERSION`` constant. Drift is surfaced as
    WARN (either direction — newer-than-runtime or stale-on-disk) with
    the affected store identity in the payload so remediation can scope its action.
    """
    home_root = home()
    finding = _ecs_schema_version_probe(home_root)
    if finding is not None:
        return finding
    return DoctorFinding('store-schema', 'SKIP', 'no memory store on disk')


def _check_bi_temporal_skew(config) -> DoctorFinding:
    """Surface ``bi_temporal_skew_detected`` when a restored record predates observation.

    Engine.remember() flags the CREATED-event metadata with
    ``bi_temporal_skew_detected = True`` whenever a caller-supplied
    ``valid_at`` is earlier than the locally resolved ``observed_at``
    (the multi-axis schema clock-skew rule). Cross-machine snapshot restores are the common
    cause: the source's wall clock differs from the local clock, so the
    durable source-truth ``valid_at`` predates this machine's
    ``observed_at`` ledger. The condition is operator-review-only — the
    paired ``REMEDIATION_REGISTRY`` entry classifies it as UNFIXABLE
    because only a human can decide whether the imported timestamps are
    correct.

    The check key uses snake_case (``bi_temporal_skew_detected``) to
    mirror the schema signal identifier rather than the doctor-side
    kebab-case naming convention; the matching ``REMEDIATION_REGISTRY``
    key already follows the same convention.
    """
    # Pure path probe BEFORE construction — MemoryStore lazily provisions a
    # missing store, and doctor must diagnose, not provision. A probe error
    # skips naming the failure (memory-store owns the FAIL for it).
    presence, presence_err = _store_presence(config)
    if presence == 'error':
        return DoctorFinding(
            'bi_temporal_skew_detected', 'SKIP',
            f'store presence could not be determined ({presence_err}); '
            'see the memory-store finding',
        )
    if presence == 'absent':
        return DoctorFinding(
            'bi_temporal_skew_detected', 'SKIP',
            'no memory store on disk -- nothing to check',
        )
    try:
        from daecore.memory.store import MemoryStore
        store = MemoryStore(config)
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'bi_temporal_skew_detected', 'SKIP',
            f'memory store unavailable: {type(exc).__name__}: {exc}',
        )

    from daecore.doctor.remediation import bi_temporal_skew_evidence

    flagged = bi_temporal_skew_evidence(store)
    if flagged:
        # The flag lives in append-only event history, so no operator action
        # can clear it. WARN is reserved for states an action can change, so
        # this reports the fact and names what it means for the record set.
        return DoctorFinding(
            'bi_temporal_skew_detected', 'INFO',
            f'Source-provided valid_at predates local observed_at on '
            f'{len(flagged)} record event(s); cross-machine restore likely. '
            'The imported timestamps are worth reviewing; the history itself '
            'is append-only and stays as recorded.',
        )
    return DoctorFinding(
        'bi_temporal_skew_detected', 'OK',
        'no bi-temporal skew detected on restored records',
    )


def _windows_path_remediation(bin_dir: str) -> str:
    """Registry-direct PATH persistence — deliberately NOT `pipx ensurepath`,
    which no-ops whenever the directory is already on the SESSION path."""
    return (
        f"Run in any current PowerShell, then open a NEW terminal: "
        f"$add = '{bin_dir}'; "
        f"$entries = ([Environment]::GetEnvironmentVariable('Path','User') "
        f"-split ';') | Where-Object {{ $_ }}; "
        f"if ($add -notin $entries) {{ "
        f"[Environment]::SetEnvironmentVariable('Path', "
        f"(($entries + $add) -join ';'), 'User') }}"
    )


def _persisted_windows_path_entries() -> set[str] | None:
    """User+machine PATH as PERSISTED in the registry (lowercased,
    %var%-expanded). None off-Windows or when the registry is unreadable.

    `shutil.which` consults only the SESSION PATH, which lies in exactly
    the failing case: an install script that prepends the bin dir
    in-session makes `pipx ensurepath` no-op ("already in PATH") without
    persisting anything — the running session works, and every FRESH
    shell reports "daecore is not recognized".
    """
    import os
    import sys

    if sys.platform != 'win32':
        return None
    try:
        import winreg
    except ImportError:
        return None
    entries: set[str] = set()
    for root, subkey in (
        (winreg.HKEY_CURRENT_USER, 'Environment'),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment',
        ),
    ):
        try:
            with winreg.OpenKey(root, subkey) as key:
                value, _kind = winreg.QueryValueEx(key, 'Path')
        except OSError:
            continue
        for part in str(value).split(';'):
            part = os.path.expandvars(part).strip().rstrip('\\').lower()
            if part:
                entries.add(part)
    return entries or None


def _shim_predates_redirect_entry(shim: Path) -> bool | None:
    """Best-effort: does the on-PATH ``daecore`` still embed the pre-redirect entry?

    Console-script launchers carry their entry import as readable text — POSIX
    scripts are plain text and the pip Windows launcher appends its generated
    shim uncompressed — so a byte scan distinguishes the redirect stub
    (``_daecore_entry``) from the legacy direct entry (``daecore.cli``). On
    Windows the pipx bin dir holds COPIES refreshed only by pipx-level
    operations: a raw ``pip install`` into the venv regenerates
    ``Scripts/daecore.exe`` but leaves the PATH copy embedding the old entry,
    which then bypasses ``runtime/current`` forever. POSIX pipx typically
    symlinks the bin entry, so the scan reads the current script there and
    simply never fires. Returns True for a confirmed legacy shim,
    False for the stub, None when unreadable or neither marker is visible
    (an opaque launcher — stay silent rather than guess).
    """
    try:
        data = shim.read_bytes()[:4_000_000]
    except OSError:
        return None
    if b'_daecore_entry' in data:
        return False
    if b'daecore.cli' in data:
        return True
    return None


def _check_daecore_on_path() -> DoctorFinding:
    """Verify the `daecore` shim is invokable from a FRESH shell — and, when it
    is, that it still carries the runtime-redirect entry point (a stale pipx
    bin copy resolves and runs fine but silently pins the CLI to its install
    venv; see ``_shim_predates_redirect_entry``).

    Two distinct PATH failure shapes both end in "term 'daecore' is not
    recognized" for the operator:

    - Shim on disk but absent from the session PATH: the classic pipx
      ensurepath degradation (e.g. a space in the Windows profile path
      makes pipx warn and skip the PATH step).
    - Shim resolvable in THIS session but its directory never persisted
      to the user/machine PATH: an installer that prepends the dir
      in-session makes ``pipx ensurepath`` no-op as "already in PATH",
      so the current session works and only fresh shells break.

    Custom ``PIPX_BIN_DIR`` locations are honored when probing the disk.
    """
    import os
    import shutil
    import sys

    found = shutil.which('daecore')
    if found:
        bin_dir = str(Path(found).parent)
        persisted = _persisted_windows_path_entries()
        if persisted is not None and bin_dir.rstrip('\\').lower() not in persisted:
            # The exact registry-persisting PowerShell one-liner is a wall of
            # text on the default screen; it renders under --verbose/--json.
            return DoctorFinding(
                'daecore-on-path',
                'WARN',
                f'daecore resolves at {found} in THIS session, but {bin_dir} '
                f'is not on the persisted user/machine PATH — a fresh shell '
                f'will report "daecore is not recognized". Persist it to the '
                f'user PATH (`daecore doctor --verbose` shows the exact '
                f'PowerShell command).',
                detail=_windows_path_remediation(bin_dir),
            )
        if _shim_predates_redirect_entry(Path(found)):
            return DoctorFinding(
                'daecore-on-path',
                'WARN',
                f'daecore at {found} predates the runtime-redirect entry — it always '
                f'runs its original install venv and never follows runtime/current, '
                f'so updates flip the pointer while this command keeps executing the '
                f'old code. Run `pipx install --force daecore` (or your original '
                f'install spec) once to refresh it.',
            )
        return DoctorFinding('daecore-on-path', 'OK', f'daecore shim on PATH at {found}')

    # Shim absent from session PATH. Where should it be?
    home = Path.home()
    exe_name = 'daecore.exe' if sys.platform == 'win32' else 'daecore'
    candidates = []
    pipx_bin = os.environ.get('PIPX_BIN_DIR')
    if pipx_bin:
        candidates.append(Path(pipx_bin) / exe_name)
    if sys.platform == 'win32':
        candidates += [
            home / '.local' / 'bin' / 'daecore.exe',
            home / 'AppData' / 'Roaming' / 'Python' / 'Scripts' / 'daecore.exe',
        ]
    else:
        candidates.append(home / '.local' / 'bin' / 'daecore')

    on_disk = next((p for p in candidates if p.exists()), None)
    if on_disk is None:
        return DoctorFinding(
            'daecore-on-path',
            'SKIP',
            'daecore shim not found in any expected pipx bin location; '
            'CLI may not have been installed via pipx.',
        )

    bin_dir = str(on_disk.parent)
    persisted = _persisted_windows_path_entries()
    if persisted is not None and bin_dir.rstrip('\\').lower() in persisted:
        return DoctorFinding(
            'daecore-on-path',
            'OK',
            f'daecore shim at {on_disk} is on the persisted PATH; this '
            f'session predates the PATH change — fresh shells resolve it.',
        )
    if sys.platform == 'win32':
        remediation = (
            'Persist it to the user PATH (`daecore doctor --verbose` shows '
            'the exact PowerShell command).'
        )
        remediation_detail = _windows_path_remediation(bin_dir)
    else:
        remediation = (
            f'Add {bin_dir} to your shell PATH (or run `pipx ensurepath` '
            f'and reopen the shell).'
        )
        remediation_detail = None

    return DoctorFinding(
        'daecore-on-path',
        'WARN',
        f'daecore shim exists at {on_disk} but is not on PATH for the '
        f'current process. A fresh shell would not find `daecore <verb>` — '
        f'invoke via `python -m daecore <verb>` until the PATH is fixed. '
        f'{remediation}',
        detail=remediation_detail,
    )
