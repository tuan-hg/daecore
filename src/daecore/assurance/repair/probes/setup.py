"""Static host-template probes used by assurance repair verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from daecore.assurance.repair.probes.contracts import (
    WorkspaceTarget,
    manual_actions_from_payload,
    probe_status_rank,
)
from daecore.assurance.repair.probes.findings import ProbeFinding

# === Setup-layer drift checks (read-only) ===
#
# `host-templates` composes the static drift probes below (plan-engine
# template currency, .mcp.json paths + hashes, static Codex transport,
# sentinel integrity, dispatcher scope coherence) into scope-partitioned
# rows. Each leaf probe returns a :class:`ProbeFinding` only when it has
# drift to report —
# ``None`` is the absent-or-healthy case — so healthy installs render one
# row per merged check instead of a ✓ per file.
#
# Status semantics:
#   OK   — no drift
#   WARN — drift detected, manual intervention suggested
#   FAIL — drift detected AND state is operationally broken (e.g. a Codex
#          config the Codex CLI refuses to load at all)
#   SKIP — check is not applicable (e.g. nothing installed)


def _split_scope_finding(project_root: Path) -> ProbeFinding | None:
    """WARN when a chain dispatcher references daecore hooks that live user-scope.

    A project's ``.claude/hooks/chains/*`` dispatcher references hook
    files by name. If the user installed daecore user-scope (default)
    AND a dispatcher entry still names a project-scope daecore hook,
    the dispatcher won't find it — "everything says installed, nothing
    fires." Detect that exact mismatch (not merely the directory layout)
    so the WARN clears once the operator scrubs stale dispatcher refs.
    """
    from daecore.setup.hook_manifest import hook_path, managed_hooks

    # Retired tombstones count here: a leftover hook file IS present at user
    # scope, and a chain dispatcher still naming one is exactly the stale
    # reference this warns about.
    claude_hooks = managed_hooks('claude')
    user_hooks_present = any(
        hook_path(target, scope='user').exists()
        for target in claude_hooks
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
        target.filename.removesuffix('.js'): target.subdir for target in claude_hooks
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
        return ProbeFinding(
            'host-templates', 'WARN',
            'user-scope daecore hooks are present but the project chain '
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
    # Keep host-adapter imports lazy so unrelated repair recipes do not load
    # the setup planning stack.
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
        setup_config = load_setup_config()
        signals = detect_all(project_root)
        # Mirror ``setup --check`` exactly: inspect every adapter without
        # mutating, then derive host scope from frozen merge actions. Detection
        # proves only that a host is available; it is not consent or ownership.
        enabled: dict[str, bool] = dict.fromkeys(HOST_NAMES, True)
        render_params = build_render_params(
            daecore_version=_version.__version__,
            daemon_port=setup_config.daemon_port,
            daemon_bind_host=setup_config.daemon_bind_host,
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
                f'{len(self.orphan_details)} hook file(s) have invalid Daecore '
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


def _check_host_templates(targets: list[WorkspaceTarget]) -> list[ProbeFinding]:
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

    Each drift row carries a bounded ``{'arms': [...]}`` payload so the
    assurance repair adapters can distinguish sentinel recovery from a
    template refresh without parsing the human message.
    """
    from daecore.assurance.repair.probes.mcp import (
        _codex_config_transport_finding,
        _mcp_json_paths_finding,
        _mcp_json_template_hash_finding,
    )
    from daecore.setup.sentinel_drift import collect_setup_sentinel_issues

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
    rows: list[ProbeFinding] = []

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
            rows.append(ProbeFinding(
                'host-templates', status, message,
                payload=ws.row_payload(),
                detail=detail,
                workspace=target.label,
                workspace_id=target.workspace_id,
            ))

    if not user.empty():
        status, message, detail = user.render()
        # The unlabeled row leads: user-scope facts apply to the whole install.
        rows.insert(0, ProbeFinding(
            'host-templates', status, message,
            payload=user.row_payload(),
            detail=detail,
        ))

    if setup_unavailable is not None:
        # Alongside whatever the non-plan probes DID establish, not instead of
        # it: the drift scan is only one arm of this row.
        rows.append(ProbeFinding(
            'host-templates', 'SKIP',
            f'setup layer not importable ({setup_unavailable}); '
            'template drift not checked',
        ))
    if rows:
        return rows
    if not any_scan_ran:
        return [ProbeFinding('host-templates', 'SKIP', 'no workspace targets to scan')]
    if owned_hosts:
        return [ProbeFinding(
            'host-templates', 'OK',
            f'{", ".join(sorted(owned_hosts))} — all installed host files current',
        )]
    return [ProbeFinding(
        'host-templates', 'SKIP',
        'no Daecore-owned host files installed',
    )]
