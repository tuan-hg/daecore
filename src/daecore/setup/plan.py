"""Build host-by-host setup plans from detection + templates + engines.

The planner is the single place that maps a host name to its
(template asset, target path, engine) triple. The CLI calls into
this module to produce a fully-resolved plan; nothing in here writes
to disk.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines

from . import template_root
from .config import SetupConfig
from .detection import HostSignal
from .merge import (
    JsonPatchEngine,
    MarkdownSectionEngine,
    MdcEngine,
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
re-running setup; per-project content (AGENTS.md, copilot instructions) stays project-scope.
"""


@dataclass
class HostPlan:
    """All planned actions for a single host."""

    host: str
    enabled: bool
    items: list[PlanItem] = field(default_factory=list)
    skip_reason: str | None = None
    planning_error: str | None = None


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
    expected_exists: bool | None = None
    expected_content_hash: str | None = None
    preimage_error: str | None = None


@dataclass(frozen=True)
class _TargetSnapshot:
    """Exact target bytes used to compute one merge payload and its CAS."""

    text: str | None
    exists: bool
    content_hash: str | None


def _read_target_snapshot(path: Path) -> _TargetSnapshot:
    """Read a target once so planning and compare-and-swap share a preimage."""
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return _TargetSnapshot(text=None, exists=False, content_hash=None)
    return _TargetSnapshot(
        text=payload.decode('utf-8'),
        exists=True,
        content_hash=hashlib.sha256(payload).hexdigest(),
    )


def _plan_item(
    *,
    target_path: Path,
    engine: MergeEngine,
    template_text: str,
    template_hash: str,
    merge_plan: MergePlan,
    scope: str,
    snapshot: _TargetSnapshot,
) -> PlanItem:
    """Bind a merge plan to the exact target snapshot that produced it."""
    return PlanItem(
        target_path=target_path,
        engine=engine,
        template_text=template_text,
        template_hash=template_hash,
        merge_plan=merge_plan,
        scope=scope,
        expected_exists=snapshot.exists,
        expected_content_hash=snapshot.content_hash,
    )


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
            detail = f'planning error: {exc}'
            return HostPlan(
                host=host,
                enabled=False,
                skip_reason=detail,
                planning_error=detail,
            )

    if enabled_hosts.get('agents_md', False):
        plans.append(safely('agents_md', lambda: _plan_agents_md(
            signals['agents_md'], render_params, project_root, strategy=agents_md_strategy,
        )))
    else:
        plans.append(HostPlan(host='agents_md', enabled=False, skip_reason='not selected'))

    if enabled_hosts.get('claude_md', False):
        plans.append(safely('claude_md', lambda: _plan_claude_md(
            signals['claude_md'], render_params, project_root,
        )))
    else:
        plans.append(HostPlan(host='claude_md', enabled=False, skip_reason='not selected'))

    if enabled_hosts.get('claude', False):
        plans.append(safely('claude', lambda: _plan_claude(
            signals['claude'], render_params, project_root,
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
    raw_template = template_path.read_text(encoding='utf-8')
    template_text = render(raw_template, params)
    template_hash = compute_content_hash(normalise_newlines(raw_template))

    items: list[PlanItem] = []
    for target in _resolve_agents_md_targets(signal, project_root, strategy=strategy):
        snapshot = _read_target_snapshot(target)
        engine = MarkdownSectionEngine()
        merge_plan = engine.plan(
            snapshot.text,
            template_text,
            params.daecore_version,
            template_hash=template_hash,
        )
        merge_plan.target_path = target
        items.append(
            _plan_item(
                target_path=target,
                engine=engine,
                template_text=template_text,
                template_hash=template_hash,
                merge_plan=merge_plan,
                scope='project',
                snapshot=snapshot,
            )
        )
    return HostPlan(host='agents_md', enabled=True, items=items)


def _resolve_agents_md_targets(
    signal: HostSignal,
    project_root: Path,
    *,
    strategy: str,
) -> list[Path]:
    """Target file(s) to receive the managed AGENTS.md section, per strategy.

    `all`: every existing AGENT(s).md file (create `AGENTS.md` when none exist),
    so a repo carrying both spellings gets the section in both. Every other
    strategy resolves to a single target (see `_resolve_agents_md_target`).
    """
    if strategy == 'all':
        existing = [p for p in signal.project_paths if p.exists()]
        return existing or [project_root / 'AGENTS.md']
    return [_resolve_agents_md_target(signal, project_root, strategy=strategy)]


def _resolve_agents_md_target(
    signal: HostSignal,
    project_root: Path,
    *,
    strategy: str,
) -> Path:
    """Pick the AGENT(s).md target per `agents_md_strategy`.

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
    template_hash = compute_content_hash(normalise_newlines(raw_template))

    items: list[PlanItem] = []
    for target in signal.project_paths:
        engine = MarkdownSectionEngine()
        snapshot = _read_target_snapshot(target)
        merge_plan = engine.plan(
            snapshot.text,
            template_text,
            params.daecore_version,
            template_hash=template_hash,
        )
        merge_plan.target_path = target
        items.append(
            _plan_item(
                target_path=target,
                engine=engine,
                template_text=template_text,
                template_hash=template_hash,
                merge_plan=merge_plan,
                scope='project',
                snapshot=snapshot,
            )
        )
    return HostPlan(host='claude_md', enabled=True, items=items)


def _plan_claude(
    signal: HostSignal,
    params: RenderParams,
    project_root: Path,
    *,
    scope: str = 'user',
) -> HostPlan:
    """Hooks + settings honor `scope`.

    Universal-discipline files (hook scripts, settings patches) default
    to `~/.claude/` so a fresh workspace inherits Daecore framing without
    re-running setup. `--scope project` reverts to the legacy in-repo
    install.
    """
    items: list[PlanItem] = []
    base = template_root() / 'claude-code'
    project_claude = project_root / '.claude'
    user_claude = Path.home() / '.claude'
    discipline_root = user_claude if scope == 'user' else project_claude

    hook_files = [
        (template_root() / 'shared' / 'host-context-bind.js',
         'hooks/session/session-daecore-first-banner.js'),
        (base / 'hooks/session/session-start-daecore-daemon.js',
         'hooks/session/session-start-daecore-daemon.js'),
        (base / 'hooks/prompt/prompt-salience-relay.js',
         'hooks/prompt/prompt-salience-relay.js'),
        (base / 'hooks/post/post-tooluse-salience-relay.js',
         'hooks/post/post-tooluse-salience-relay.js'),
        (base / 'hooks/pre/pre-daecore-subagent-reminder.js',
         'hooks/pre/pre-daecore-subagent-reminder.js'),
        (base / 'hooks/precompact/precompact-salience-budget-reset.js',
         'hooks/precompact/precompact-salience-budget-reset.js'),
        (base / 'hooks/lib/daecore-client.js',
         'hooks/lib/daecore-client.js'),
        (base / 'hooks/lib/daecore-write-outbox.js',
         'hooks/lib/daecore-write-outbox.js'),
        (base / 'hooks/lib/daecore-dedup.js',
         'hooks/lib/daecore-dedup.js'),
        (base / 'hooks/lib/daecore-telemetry.js',
         'hooks/lib/daecore-telemetry.js'),
    ]
    js_engine = WholeFileSentinelEngine('.js')
    hook_params = replace(
        params,
        config_path='' if scope == 'user' else params.config_path,
        host_adapter_id='claude-code',
        host_hook_sentinel='claude.hooks.session-start-banner@1',
    )
    for tmpl_path, target_rel in hook_files:
        items.append(
            _plain_file_item(
                tmpl_path,
                discipline_root / target_rel,
                hook_params,
                engine=js_engine,
                scope=scope,
                strip_render=True,
            )
        )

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
    settings_hash = compute_content_hash(normalise_newlines(raw_settings))
    json_engine = JsonPatchEngine()
    settings_snapshot = _read_target_snapshot(settings_target)
    settings_plan = json_engine.plan(
        settings_snapshot.text,
        settings_text,
        params.daecore_version,
        template_hash=settings_hash,
    )
    settings_plan.target_path = settings_target
    items.append(
        _plan_item(
            target_path=settings_target,
            engine=json_engine,
            template_text=settings_text,
            template_hash=settings_hash,
            merge_plan=settings_plan,
            scope=scope,
            snapshot=settings_snapshot,
        )
    )

    if scope == 'user':
        instructions_tmpl = template_root() / 'CLAUDE.md.tmpl'
        raw_instructions = instructions_tmpl.read_text(encoding='utf-8')
        instructions_text = render(raw_instructions, params)
        instructions_hash = compute_content_hash(normalise_newlines(raw_instructions))
        instructions_target = user_claude / 'CLAUDE.md'
        instructions_engine = MarkdownSectionEngine()
        instructions_snapshot = _read_target_snapshot(instructions_target)
        instructions_plan = instructions_engine.plan(
            instructions_snapshot.text,
            instructions_text,
            params.daecore_version,
            template_hash=instructions_hash,
        )
        instructions_plan.target_path = instructions_target
        items.append(
            _plan_item(
                target_path=instructions_target,
                engine=instructions_engine,
                template_text=instructions_text,
                template_hash=instructions_hash,
                merge_plan=instructions_plan,
                scope='user',
                snapshot=instructions_snapshot,
            )
        )

    # MCP server registration. User-scope (the default) upserts into the
    # top-level `mcpServers` of ``~/.claude.json`` so one install reaches every
    # workspace — Claude Code reads user-scope MCP from there (precedence:
    # local > project `.mcp.json` > user, so a leftover project `.mcp.json`
    # shadows this until removed). `--scope project` instead writes the
    # repo's `.mcp.json` for team-shared installs. The JSON-patch path
    # (`/mcpServers/daecore`) is identical for both targets.
    if scope == 'user':
        mcp_target = Path.home() / '.claude.json'
        # A user-scope server is not bound to one project's daecore.toml, so it
        # must not bake a project-specific DAECORE_CONFIG (mirrors the user-scope
        # hook blanking above); the relay falls back to cwd-based discovery.
        mcp_params = replace(params, config_path='')
    else:
        mcp_target = project_root / '.mcp.json'
        mcp_params = params
    mcp_patch_tmpl = base / 'mcp.json.patch'
    raw_mcp = mcp_patch_tmpl.read_text(encoding='utf-8')
    mcp_text = render(raw_mcp, mcp_params)
    mcp_hash = compute_content_hash(normalise_newlines(raw_mcp))
    mcp_engine = JsonPatchEngine()
    mcp_snapshot = _read_target_snapshot(mcp_target)
    mcp_plan = mcp_engine.plan(
        mcp_snapshot.text,
        mcp_text,
        params.daecore_version,
        template_hash=mcp_hash,
    )
    mcp_plan.target_path = mcp_target
    items.append(
        _plan_item(
            target_path=mcp_target,
            engine=mcp_engine,
            template_text=mcp_text,
            template_hash=mcp_hash,
            merge_plan=mcp_plan,
            scope=scope,
            snapshot=mcp_snapshot,
        )
    )

    return HostPlan(host='claude', enabled=True, items=items)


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
    hook_target = signal.user_paths[0].parent / 'hooks' / 'daecore-context-bind.js'
    codex_params = replace(
        params,
        host_adapter_id='codex-cli',
        host_hook_sentinel='codex.hooks.session-context-bind@1',
        host_context_hook_command=f'node "{str(hook_target).replace(chr(92), "/")}"',
    )
    hook_source = template_root() / 'shared' / 'host-context-bind.js'
    items: list[PlanItem] = [
        _plain_file_item(
            hook_source,
            hook_target,
            codex_params,
            engine=WholeFileSentinelEngine('.js'),
            scope='user',
            strip_render=True,
        ),
    ]
    tmpl_path = template_root() / 'codex' / 'config.toml.patch'
    tmpl = render(tmpl_path.read_text(encoding='utf-8'), codex_params)
    tmpl_hash = compute_content_hash(normalise_newlines(tmpl_path.read_text(encoding='utf-8')))
    engine = TomlBlockEngine()

    targets: list[tuple[Path, str, _TargetSnapshot | None]] = [
        (signal.user_paths[0], 'user', None)
    ]
    for project_path in signal.project_paths:
        project_snapshot = _read_target_snapshot(project_path)
        if (
            project_snapshot.text is not None
            and _codex_config_mentions_daecore(project_snapshot.text)
        ):
            targets.append((project_path, 'project', project_snapshot))

    for target, item_scope, existing_snapshot in targets:
        snapshot = existing_snapshot or _read_target_snapshot(target)
        plan = engine.plan(
            snapshot.text,
            tmpl,
            params.daecore_version,
            template_hash=tmpl_hash,
        )
        plan.target_path = target
        items.append(
            _plan_item(
                target_path=target,
                engine=engine,
                template_text=tmpl,
                template_hash=tmpl_hash,
                merge_plan=plan,
                scope=item_scope,
                snapshot=snapshot,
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
    cursor_root = Path.home() / '.cursor' if scope == 'user' else project_root / '.cursor'
    if scope == 'user':
        target = cursor_root / 'rules' / '00-daecore-memory-layer.mdc'
    else:
        target = signal.project_paths[0]
    tmpl_path = template_root() / 'cursor' / 'rules' / '00-daecore-memory-layer.mdc'
    tmpl = render(tmpl_path.read_text(encoding='utf-8'), params)
    tmpl_hash = compute_content_hash(normalise_newlines(tmpl_path.read_text(encoding='utf-8')))
    engine = MdcEngine()
    snapshot = _read_target_snapshot(target)
    plan = engine.plan(
        snapshot.text,
        tmpl,
        params.daecore_version,
        template_hash=tmpl_hash,
    )
    plan.target_path = target

    items = [
        _plan_item(
            target_path=target,
            engine=engine,
            template_text=tmpl,
            template_hash=tmpl_hash,
            merge_plan=plan,
            scope=scope,
            snapshot=snapshot,
        )
    ]

    hook_target = cursor_root / 'hooks' / 'daecore-context-bind.js'
    hook_params = replace(
        params,
        config_path='' if scope == 'user' else params.config_path,
        host_adapter_id='cursor-agent',
        host_hook_sentinel='cursor.hooks.session-context-bind@1',
    )
    items.append(
        _plain_file_item(
            template_root() / 'shared' / 'host-context-bind.js',
            hook_target,
            hook_params,
            engine=WholeFileSentinelEngine('.js'),
            scope=scope,
            strip_render=True,
        )
    )

    hooks_target = cursor_root / 'hooks.json'
    hooks_tmpl_path = template_root() / 'cursor' / 'hooks.json.patch'
    hooks_tmpl_raw = hooks_tmpl_path.read_text(encoding='utf-8')
    cursor_hooks_root = (
        str(cursor_root / 'hooks').replace('\\', '\\\\')
        if scope == 'user'
        else '.cursor/hooks'
    )
    hooks_tmpl = render(hooks_tmpl_raw, params).replace(
        '{{cursor_hooks_root}}', cursor_hooks_root,
    )
    hooks_tmpl_hash = compute_content_hash(normalise_newlines(hooks_tmpl_raw))
    hooks_engine = JsonPatchEngine()
    hooks_snapshot = _read_target_snapshot(hooks_target)
    hooks_plan = hooks_engine.plan(
        hooks_snapshot.text,
        hooks_tmpl,
        params.daecore_version,
        template_hash=hooks_tmpl_hash,
    )
    hooks_plan.target_path = hooks_target
    items.append(
        _plan_item(
            target_path=hooks_target,
            engine=hooks_engine,
            template_text=hooks_tmpl,
            template_hash=hooks_tmpl_hash,
            merge_plan=hooks_plan,
            scope=scope,
            snapshot=hooks_snapshot,
        )
    )

    mcp_targets: list[tuple[Path, str, _TargetSnapshot | None]] = []
    user_mcp = Path.home() / '.cursor' / 'mcp.json'
    project_mcp = project_root / '.cursor' / 'mcp.json'
    if scope == 'user':
        mcp_targets.append((user_mcp, 'user', None))
        project_mcp_snapshot = _read_target_snapshot(project_mcp)
        if (
            project_mcp_snapshot.text is not None
            and _cursor_mcp_mentions_daecore(project_mcp_snapshot.text)
        ):
            mcp_targets.append((project_mcp, 'project', project_mcp_snapshot))
    else:
        mcp_targets.append((project_mcp, 'project', None))

    mcp_tmpl_path = template_root() / 'cursor' / 'mcp.json.patch'
    mcp_tmpl_raw = mcp_tmpl_path.read_text(encoding='utf-8')
    mcp_tmpl = render(mcp_tmpl_raw, params)
    mcp_tmpl_hash = compute_content_hash(normalise_newlines(mcp_tmpl_raw))
    mcp_engine = JsonPatchEngine()
    for mcp_target, item_scope, existing_snapshot in mcp_targets:
        mcp_snapshot = existing_snapshot or _read_target_snapshot(mcp_target)
        mcp_plan = mcp_engine.plan(
            mcp_snapshot.text,
            mcp_tmpl,
            params.daecore_version,
            template_hash=mcp_tmpl_hash,
        )
        mcp_plan.target_path = mcp_target
        items.append(
            _plan_item(
                target_path=mcp_target,
                engine=mcp_engine,
                template_text=mcp_tmpl,
                template_hash=mcp_tmpl_hash,
                merge_plan=mcp_plan,
                scope=item_scope,
                snapshot=mcp_snapshot,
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
    tmpl_hash = compute_content_hash(normalise_newlines(tmpl_path.read_text(encoding='utf-8')))
    engine = MarkdownSectionEngine()
    snapshot = _read_target_snapshot(target)
    plan = engine.plan(
        snapshot.text,
        tmpl,
        params.daecore_version,
        template_hash=tmpl_hash,
    )
    plan.target_path = target
    return HostPlan(
        host='copilot',
        enabled=True,
        items=[
            _plan_item(
                target_path=target,
                engine=engine,
                template_text=tmpl,
                template_hash=tmpl_hash,
                merge_plan=plan,
                scope='project',
                snapshot=snapshot,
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
    tmpl_hash = compute_content_hash(normalise_newlines(raw))
    snapshot = _read_target_snapshot(target)
    plan = engine.plan(
        snapshot.text,
        rendered,
        params.daecore_version,
        template_hash=tmpl_hash,
    )
    plan.target_path = target
    return _plan_item(
        target_path=target,
        engine=engine,
        template_text=rendered,
        template_hash=tmpl_hash,
        merge_plan=plan,
        scope=scope,
        snapshot=snapshot,
    )
