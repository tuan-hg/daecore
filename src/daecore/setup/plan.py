"""Build host-by-host setup plans from detection + templates + engines.

The planner is the single place that maps a host name to its
(template asset, target path, engine) triple. The CLI calls into
this module to produce a fully-resolved plan; nothing in here writes
to disk.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash as hash_content
from daecore.sentinel.hashing import normalise_newlines

from . import template_root
from .config import SetupConfig
from .detection import HostSignal
from .merge import (
    JsonPatchEngine,
    MarkdownSectionEngine,
    MdcEngine,
    MergeAction,
    MergeEngine,
    MergePlan,
    SetupError,
    TomlBlockEngine,
    WholeFileSentinelEngine,
)
from .render import RenderParams, render

DEFAULT_HOST_SCOPE: dict[str, str] = {
    'claude': 'user',
    'cursor': 'user',
    'codex': 'user',
    'agents_md': 'project',
    'claude_md': 'project',
    'copilot': 'project',
}
"""Scope chosen when the CLI / plan-file doesn't override.

Universal-discipline files (hooks, MDC rules, Codex MCP wiring) default
to user-scope so a fresh workspace inherits agent framing without
re-running setup; per-project content (AGENTS.md, copilot
instructions, risk-domains JSON) stays project-scope.
"""


@dataclass
class HostPlan:
    """All planned actions for a single host."""

    host: str
    enabled: bool
    items: list[PlanItem] = field(default_factory=list)
    skip_reason: str | None = None


@dataclass
class PlanItem:
    """One target file: engine + path + computed `MergePlan`."""

    target_path: Path
    engine: MergeEngine
    template_text: str
    template_hash: str
    merge_plan: MergePlan
    scope: str = 'project'
    """`project` or `user` — drives where the file lands and what scope it advertises."""


def build_plan(
    *,
    signals: dict[str, HostSignal],
    enabled_hosts: dict[str, bool],
    setup_config: SetupConfig,
    render_params: RenderParams,
    project_root: Path,
    agents_md_strategy: str = 'prefer-plural',
    host_scopes: dict[str, str] | None = None,
) -> list[HostPlan]:
    """Compute a per-host plan list ready for confirm + apply.

    `enabled_hosts` is the post-detection user choice (or `--host` flag);
    a host that is `enabled=False` still appears in the return list so
    the CLI can render "skipping host=cursor (not enabled)" lines.
    """
    plans: list[HostPlan] = []
    scopes = dict(DEFAULT_HOST_SCOPE)
    if host_scopes:
        scopes.update({k: v for k, v in host_scopes.items() if v in ('user', 'project')})

    def safely(host: str, fn):
        # A single host's parser/permission error must
        # not abort sibling hosts — record the failure and continue.
        try:
            return fn()
        except (SetupError, OSError, ValueError) as exc:
            return HostPlan(host=host, enabled=False, skip_reason=f'planning error: {exc}')

    if enabled_hosts.get('agents_md', True):
        plans.append(safely('agents_md', lambda: _plan_agents_md(
            signals['agents_md'], render_params, project_root, strategy=agents_md_strategy,
        )))

    if enabled_hosts.get('claude_md', False):
        plans.append(safely('claude_md', lambda: _plan_claude_md(
            signals['claude_md'], render_params, project_root,
        )))
    else:
        plans.append(HostPlan(host='claude_md', enabled=False, skip_reason='not selected'))

    if enabled_hosts.get('claude', False):
        plans.append(safely('claude', lambda: _plan_claude(
            signals['claude'], render_params, setup_config, project_root,
            scope=scopes.get('claude', 'user'),
        )))
    else:
        plans.append(HostPlan(host='claude', enabled=False, skip_reason='not selected'))

    if enabled_hosts.get('codex', False):
        plans.append(safely('codex', lambda: _plan_codex(
            signals['codex'], render_params, scope=scopes.get('codex', 'user'),
        )))
    else:
        plans.append(HostPlan(host='codex', enabled=False, skip_reason='not selected'))

    if enabled_hosts.get('cursor', False):
        plans.append(safely('cursor', lambda: _plan_cursor(
            signals['cursor'], render_params, project_root,
            scope=scopes.get('cursor', 'user'),
        )))
    else:
        plans.append(HostPlan(host='cursor', enabled=False, skip_reason='not selected'))

    if enabled_hosts.get('copilot', False):
        plans.append(safely('copilot', lambda: _plan_copilot(
            signals['copilot'], render_params, project_root,
        )))
    else:
        plans.append(HostPlan(host='copilot', enabled=False, skip_reason='not selected'))

    return plans


def _plan_agents_md(
    signal: HostSignal,
    params: RenderParams,
    project_root: Path,
    *,
    strategy: str,
) -> HostPlan:
    template_path = template_root() / 'AGENTS.md.tmpl'
    template_text = render(template_path.read_text(encoding='utf-8'), params)
    template_hash = hash_content(normalise_newlines(template_path.read_text(encoding='utf-8')))

    target = _resolve_agents_md_target(signal, project_root, strategy=strategy)
    existing = target.read_text(encoding='utf-8') if target.exists() else None
    engine = MarkdownSectionEngine()
    merge_plan = engine.plan(existing, template_text, params.daecore_version, template_hash=template_hash)
    merge_plan.target_path = target
    return HostPlan(
        host='agents_md',
        enabled=True,
        items=[
            PlanItem(
                target_path=target,
                engine=engine,
                template_text=template_text,
                template_hash=template_hash,
                merge_plan=merge_plan,
                scope='project',
            )
        ],
    )


def _resolve_agents_md_target(
    signal: HostSignal,
    project_root: Path,
    *,
    strategy: str,
) -> Path:
    """Pick the AGENT(s).md target per `agents_md_strategy` (§5.1).

    `prefer-plural`: AGENTS.md if present; else AGENT.md if present; else create AGENTS.md.
    `mtime`: most recently modified existing file; else create AGENTS.md.
    """
    existing = [p for p in signal.project_paths if p.exists()]
    if not existing:
        return project_root / 'AGENTS.md'

    if strategy == 'mtime':
        existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return existing[0]

    plural = [p for p in existing if p.name.lower() == 'agents.md']
    if plural:
        return plural[0]
    singular = [p for p in existing if p.name.lower() == 'agent.md']
    if singular:
        return singular[0]
    return existing[0]


def _plan_claude_md(
    signal: HostSignal,
    params: RenderParams,
    project_root: Path,
) -> HostPlan:
    """Install the Daecore-managed section into every detected CLAUDE.md.

    Each detected path (root + scoped) receives an idempotent marker-bounded
    block via the markdown-section engine. The section name reuses
    `daecore-memory-layer` (same as AGENTS.md); the engine is per-file, so
    there is no collision — only the AGENTS.md template body is longer.
    Empty detection → empty plan (host stays enabled but does nothing).
    """
    if not signal.project_paths:
        return HostPlan(host='claude_md', enabled=True, items=[])

    template_path = template_root() / 'CLAUDE.md.tmpl'
    raw_template = template_path.read_text(encoding='utf-8')
    template_text = render(raw_template, params)
    template_hash = hash_content(normalise_newlines(raw_template))

    items: list[PlanItem] = []
    for target in signal.project_paths:
        engine = MarkdownSectionEngine()
        existing = target.read_text(encoding='utf-8') if target.exists() else None
        merge_plan = engine.plan(
            existing,
            template_text,
            params.daecore_version,
            template_hash=template_hash,
        )
        merge_plan.target_path = target
        items.append(
            PlanItem(
                target_path=target,
                engine=engine,
                template_text=template_text,
                template_hash=template_hash,
                merge_plan=merge_plan,
                scope='project',
            )
        )
    return HostPlan(host='claude_md', enabled=True, items=items)


def _plan_claude(
    signal: HostSignal,
    params: RenderParams,
    setup_config: SetupConfig,
    project_root: Path,
    *,
    scope: str = 'user',
) -> HostPlan:
    """Hooks + settings honor `scope`; risk-domains JSON stays per-project.

    Universal-discipline files (hook scripts, settings patches) default
    to `~/.claude/` so a fresh workspace inherits Daecore framing without
    re-running setup. `--scope project` reverts to the legacy in-repo
    install. The risk-domains JSON is ALWAYS project-scoped because it
    is derived from the per-project `daecore.toml`.
    """
    items: list[PlanItem] = []
    base = template_root() / 'claude-code'
    project_claude = project_root / '.claude'
    user_claude = Path.home() / '.claude'
    discipline_root = user_claude if scope == 'user' else project_claude

    hook_files = [
        ('hooks/session/session-daecore-first-banner.js',
         'hooks/session/session-daecore-first-banner.js'),
        ('hooks/session/session-start-daecore-daemon.js',
         'hooks/session/session-start-daecore-daemon.js'),
        ('hooks/prompt/prompt-lessons-injector.js',
         'hooks/prompt/prompt-lessons-injector.js'),
        ('hooks/prompt/prompt-daecore-intent-hint.js',
         'hooks/prompt/prompt-daecore-intent-hint.js'),
        ('hooks/stop/stop-daecore-write-nudge.js',
         'hooks/stop/stop-daecore-write-nudge.js'),
        ('hooks/pre/pre-daecore-subagent-reminder.js',
         'hooks/pre/pre-daecore-subagent-reminder.js'),
        ('hooks/precompact/precompact-salience-budget-reset.js',
         'hooks/precompact/precompact-salience-budget-reset.js'),
        ('hooks/lib/daecore-client.js',
         'hooks/lib/daecore-client.js'),
        ('hooks/lib/daecore-write-outbox.js',
         'hooks/lib/daecore-write-outbox.js'),
        ('hooks/lib/daecore-dedup.js',
         'hooks/lib/daecore-dedup.js'),
        ('hooks/lib/daecore-telemetry.js',
         'hooks/lib/daecore-telemetry.js'),
    ]
    js_engine = WholeFileSentinelEngine('.js')
    hook_params = replace(params, config_path='') if scope == 'user' else params
    for tmpl_rel, target_rel in hook_files:
        items.append(
            _plain_file_item(
                base / tmpl_rel,
                discipline_root / target_rel,
                hook_params,
                engine=js_engine,
                scope=scope,
                strip_render=True,
            )
        )

    risk_domains_target = project_claude / 'hooks' / 'lib' / 'daecore-risk-domains.json'
    risk_payload = _render_risk_domains_json(setup_config, params)
    items.append(_raw_file_item(risk_payload, risk_domains_target, params, scope='project'))

    settings_target = discipline_root / 'settings.json'
    settings_patch_tmpl = base / 'settings.json.patch'
    raw_settings = settings_patch_tmpl.read_text(encoding='utf-8')
    # Settings command paths follow the SAME scope as the hook files:
    # user-scope -> absolute Path.home() reference (Claude can't reliably
    # expand ${HOME} or ~ inside command strings); project-scope ->
    # ${CLAUDE_PROJECT_DIR} for portable in-repo install.
    if scope == 'user':
        # JSON-escape backslashes so Windows paths survive json.loads.
        claude_hooks_root = str(discipline_root / 'hooks').replace('\\', '\\\\')
    else:
        claude_hooks_root = '${CLAUDE_PROJECT_DIR}/.claude/hooks'
    settings_text = render(raw_settings, params).replace(
        '{{claude_hooks_root}}', claude_hooks_root,
    )
    # Hash the template AS SHIPPED (post-{{render}}-resolution but
    # before scope-specific path substitution) so re-runs with the same
    # scope round-trip cleanly under --check.
    settings_hash = hash_content(normalise_newlines(raw_settings))
    json_engine = JsonPatchEngine()
    existing_settings = (
        settings_target.read_text(encoding='utf-8') if settings_target.exists() else None
    )
    settings_plan = json_engine.plan(
        existing_settings,
        settings_text,
        params.daecore_version,
        template_hash=settings_hash,
    )
    settings_plan.target_path = settings_target
    items.append(
        PlanItem(
            target_path=settings_target,
            engine=json_engine,
            template_text=settings_text,
            template_hash=settings_hash,
            merge_plan=settings_plan,
            scope=scope,
        )
    )

    if scope == 'user':
        instructions_tmpl = template_root() / 'CLAUDE.md.tmpl'
        raw_instructions = instructions_tmpl.read_text(encoding='utf-8')
        instructions_text = render(raw_instructions, params)
        instructions_hash = hash_content(normalise_newlines(raw_instructions))
        instructions_target = user_claude / 'CLAUDE.md'
        instructions_engine = MarkdownSectionEngine()
        existing_instructions = (
            instructions_target.read_text(encoding='utf-8')
            if instructions_target.exists()
            else None
        )
        instructions_plan = instructions_engine.plan(
            existing_instructions,
            instructions_text,
            params.daecore_version,
            template_hash=instructions_hash,
        )
        instructions_plan.target_path = instructions_target
        items.append(
            PlanItem(
                target_path=instructions_target,
                engine=instructions_engine,
                template_text=instructions_text,
                template_hash=instructions_hash,
                merge_plan=instructions_plan,
                scope='user',
            )
        )

    # `.mcp.json` MCP server registration. Always project-scoped because
    # Claude Code reads `.mcp.json` from the project root for per-project
    # MCP wiring (mirrors how `daecore-risk-domains.json` stays project-
    # scoped regardless of `--scope`). Closes the MCP registration packaging gap that
    # left fresh installs missing an operational Claude→Daecore MCP path.
    mcp_target = project_root / '.mcp.json'
    mcp_patch_tmpl = base / 'mcp.json.patch'
    raw_mcp = mcp_patch_tmpl.read_text(encoding='utf-8')
    mcp_text = render(raw_mcp, params)
    mcp_hash = hash_content(normalise_newlines(raw_mcp))
    mcp_engine = JsonPatchEngine()
    existing_mcp = (
        mcp_target.read_text(encoding='utf-8') if mcp_target.exists() else None
    )
    mcp_plan = mcp_engine.plan(
        existing_mcp,
        mcp_text,
        params.daecore_version,
        template_hash=mcp_hash,
    )
    mcp_plan.target_path = mcp_target
    items.append(
        PlanItem(
            target_path=mcp_target,
            engine=mcp_engine,
            template_text=mcp_text,
            template_hash=mcp_hash,
            merge_plan=mcp_plan,
            scope='project',
        )
    )

    return HostPlan(host='claude', enabled=True, items=items)


def _render_risk_domains_json(setup_config: SetupConfig, params: RenderParams) -> str:
    """Derived JSON the Claude hook reads — single source of truth is `daecore.toml`.

    Payload is deterministic per (setup_config, version) so apply→check
    round-trips cleanly under `--check` idempotency.
    """
    payload = {
        '_daecore_owned': 'claude.hooks.lib.risk-domains@1',
        'generated_from': 'daecore.toml [setup.risk_domains]',
        'daecore_version': params.daecore_version,
        'domains': dict(setup_config.risk_domains),
        'injector': {
            'fire_on_planning': setup_config.injector.fire_on_planning,
            'fire_on_actionable': setup_config.injector.fire_on_actionable,
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True) + '\n'


def _plan_codex(
    signal: HostSignal,
    params: RenderParams,
    *,
    scope: str = 'user',
) -> HostPlan:
    """Codex MCP config upsert.

    The normal install target is user-scope by Codex CLI convention
    (`~/.codex/config.toml`). If a project-local `.codex/config.toml`
    already exists and already mentions Daecore, repair that entry too:
    otherwise the project-local server block can shadow the good
    user-scope install. Setup never creates project-local Codex config
    from scratch.
    """
    tmpl_path = template_root() / 'codex' / 'config.toml.patch'
    tmpl = render(tmpl_path.read_text(encoding='utf-8'), params)
    tmpl_hash = hash_content(normalise_newlines(tmpl_path.read_text(encoding='utf-8')))
    engine = TomlBlockEngine()

    targets: list[tuple[Path, str]] = [(signal.user_paths[0], 'user')]
    for project_path in signal.project_paths:
        if (
            project_path.exists()
            and _codex_config_mentions_daecore(
                project_path.read_text(encoding='utf-8')
            )
        ):
            targets.append((project_path, 'project'))

    items: list[PlanItem] = []
    for target, item_scope in targets:
        existing = target.read_text(encoding='utf-8') if target.exists() else None
        plan = engine.plan(existing, tmpl, params.daecore_version, template_hash=tmpl_hash)
        plan.target_path = target
        items.append(
            PlanItem(
                target_path=target,
                engine=engine,
                template_text=tmpl,
                template_hash=tmpl_hash,
                merge_plan=plan,
                scope=item_scope,
            )
        )
    return HostPlan(
        host='codex',
        enabled=True,
        items=items,
    )


def _codex_config_mentions_daecore(text: str) -> bool:
    return (
        '[mcp_servers.daecore' in text
        or '_daecore_owned: codex.mcp_servers.daecore' in text
    )


def _plan_cursor(
    signal: HostSignal,
    params: RenderParams,
    project_root: Path,
    *,
    scope: str = 'user',
) -> HostPlan:
    """Cursor rules + MCP config.

    `scope='user'` writes the rule to `~/.cursor/rules/` and the MCP
    server entry to `~/.cursor/mcp.json` so every workspace can reach
    Daecore. If a project-local `.cursor/mcp.json` already contains a
    Daecore server block, repair that shadow copy too; otherwise Cursor
    may keep loading the stale project server before the good user entry.

    `scope='project'` writes both artifacts under the repository's
    `.cursor/` directory for adopters who intentionally keep all editor
    config in-project.
    """
    if scope == 'user':
        target = Path.home() / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc'
    else:
        target = signal.project_paths[0]
    tmpl_path = template_root() / 'cursor' / 'rules' / '00-daecore-memory-layer.mdc'
    tmpl = render(tmpl_path.read_text(encoding='utf-8'), params)
    tmpl_hash = hash_content(normalise_newlines(tmpl_path.read_text(encoding='utf-8')))
    engine = MdcEngine()
    existing = target.read_text(encoding='utf-8') if target.exists() else None
    plan = engine.plan(existing, tmpl, params.daecore_version, template_hash=tmpl_hash)
    plan.target_path = target

    items = [
        PlanItem(
            target_path=target,
            engine=engine,
            template_text=tmpl,
            template_hash=tmpl_hash,
            merge_plan=plan,
            scope=scope,
        )
    ]

    mcp_targets: list[tuple[Path, str]] = []
    user_mcp = Path.home() / '.cursor' / 'mcp.json'
    project_mcp = project_root / '.cursor' / 'mcp.json'
    if scope == 'user':
        mcp_targets.append((user_mcp, 'user'))
        if (
            project_mcp.exists()
            and _cursor_mcp_mentions_daecore(project_mcp.read_text(encoding='utf-8'))
        ):
            mcp_targets.append((project_mcp, 'project'))
    else:
        mcp_targets.append((project_mcp, 'project'))

    mcp_tmpl_path = template_root() / 'cursor' / 'mcp.json.patch'
    mcp_tmpl_raw = mcp_tmpl_path.read_text(encoding='utf-8')
    mcp_tmpl = render(mcp_tmpl_raw, params)
    mcp_tmpl_hash = hash_content(normalise_newlines(mcp_tmpl_raw))
    mcp_engine = JsonPatchEngine()
    for mcp_target, item_scope in mcp_targets:
        existing_mcp = (
            mcp_target.read_text(encoding='utf-8') if mcp_target.exists() else None
        )
        mcp_plan = mcp_engine.plan(
            existing_mcp,
            mcp_tmpl,
            params.daecore_version,
            template_hash=mcp_tmpl_hash,
        )
        mcp_plan.target_path = mcp_target
        items.append(
            PlanItem(
                target_path=mcp_target,
                engine=mcp_engine,
                template_text=mcp_tmpl,
                template_hash=mcp_tmpl_hash,
                merge_plan=mcp_plan,
                scope=item_scope,
            )
        )

    return HostPlan(
        host='cursor',
        enabled=True,
        items=items,
    )


def _cursor_mcp_mentions_daecore(text: str) -> bool:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return 'daecore' in text
    if not isinstance(data, dict):
        return False
    mcp_servers = data.get('mcpServers')
    if isinstance(mcp_servers, dict) and 'daecore' in mcp_servers:
        return True
    return 'cursor.mcp.daecore@1' in text


def _plan_copilot(signal: HostSignal, params: RenderParams, project_root: Path) -> HostPlan:
    """Section-merge into `.github/copilot-instructions.md`."""
    target = signal.project_paths[0]
    tmpl_path = template_root() / 'copilot' / 'instructions-section.md'
    tmpl = render(tmpl_path.read_text(encoding='utf-8'), params)
    tmpl_hash = hash_content(normalise_newlines(tmpl_path.read_text(encoding='utf-8')))
    engine = MarkdownSectionEngine()
    existing = target.read_text(encoding='utf-8') if target.exists() else None
    plan = engine.plan(existing, tmpl, params.daecore_version, template_hash=tmpl_hash)
    plan.target_path = target
    return HostPlan(
        host='copilot',
        enabled=True,
        items=[
            PlanItem(
                target_path=target,
                engine=engine,
                template_text=tmpl,
                template_hash=tmpl_hash,
                merge_plan=plan,
                scope='project',
            )
        ],
    )


def _plain_file_item(
    template_path: Path,
    target: Path,
    params: RenderParams,
    *,
    engine: MergeEngine,
    scope: str,
    strip_render: bool = False,
) -> PlanItem:
    """Build a `PlanItem` for a wholly-Daecore-owned file delivered verbatim.

    The caller picks the engine — `WholeFileSentinelEngine(suffix)` for
    code/config files (refuses to overwrite sentinel-missing targets via
    `ORPHAN_FILE_NO_MARKER`), `MarkdownSectionEngine` for docs files. The
    helper just renders the template, hashes it for drift detection, and
    delegates plan/apply to the engine.
    """
    raw = template_path.read_text(encoding='utf-8')
    rendered = render(raw, params) if strip_render else raw
    tmpl_hash = hash_content(normalise_newlines(raw))
    existing = target.read_text(encoding='utf-8') if target.exists() else None
    plan = engine.plan(existing, rendered, params.daecore_version, template_hash=tmpl_hash)
    plan.target_path = target
    return PlanItem(
        target_path=target,
        engine=engine,
        template_text=rendered,
        template_hash=tmpl_hash,
        merge_plan=plan,
        scope=scope,
    )


def _raw_file_item(
    payload: str,
    target: Path,
    params: RenderParams,
    *,
    scope: str,
) -> PlanItem:
    """Build a `PlanItem` for a derived JSON file with no merge engine.

    The risk-domain JSON is regenerated wholesale from `daecore.toml` on
    every `setup` / `--refresh-config` run; merging would mask drift
    between the JSON cache and the TOML source-of-truth.
    """
    existing = target.read_text(encoding='utf-8') if target.exists() else None
    action = MergeAction.NOOP if existing == payload else (
        MergeAction.CREATE if existing is None else MergeAction.STALE_UPGRADE
    )
    plan = MergePlan(
        action=action,
        target_path=target,
        payload=payload if action != MergeAction.NOOP else None,
        rationale='Derived JSON; regenerated from daecore.toml.',
    )
    return PlanItem(
        target_path=target,
        engine=_RawFileEngine(),
        template_text=payload,
        template_hash=hash_content(payload),
        merge_plan=plan,
        scope=scope,
    )


class _RawFileEngine:
    """Trivial engine for whole-file derived payloads (e.g. the risk-domains JSON).

    The plan is computed upstream; this engine just writes the payload.
    """

    name = 'raw-file'

    def detect(self, path: Path):  # pragma: no cover — not used by raw path
        raise NotImplementedError

    def plan(self, *args, **kwargs):  # pragma: no cover — not used by raw path
        raise NotImplementedError

    def apply(self, path: Path, plan: MergePlan) -> None:
        if plan.action == MergeAction.NOOP or plan.payload is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.daecore-tmp')
        tmp.write_text(plan.payload, encoding='utf-8', newline='\n')
        tmp.replace(path)
