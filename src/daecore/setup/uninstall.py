"""`daecore uninstall` — remove sentinel-marked Daecore artifacts; preserve memory.

Sentinel-preserving uninstall contract:

- Daecore owns its sentinel-marked surface only. The uninstall logic
  walks the same install targets as `daecore setup` and removes the
  sentinel-bearing payload from each.
- Memory store stays untouched by default. `~/.daecore/memory/`,
  `~/.daecore/queries.jsonl`, `~/.daecore/eval_candidates.jsonl`,
  `~/.daecore/adoption-ledger.jsonl` survive uninstall so a later
  `daecore install` resumes seamlessly. `--purge-memory` opt-in flag
  removes the entire `~/.daecore/` runtime dir.
- The user's `daecore.toml` is never touched. `daecore init` is the
  symmetric undo for that file.
- Consumer chain dispatchers (`.claude/hooks/chains/*`) are NEVER
  touched. Dangling references are surfaced via `daecore doctor`, not
  cleaned up by uninstall — that's a consumer-policy file.
- Idempotent. Re-running on a partially-uninstalled state is a
  no-op for what's missing, completes for what remains.

Action shape: each removal target is encoded as an `UninstallItem`
with `target_path`, an `engine`-shaped remover (`'delete-file'`,
`'json-remove-keys'`, `'json-remove-sentinels'`, `'markdown-remove-
section'`, `'toml-remove-blocks'`), and the sentinels/keys involved.
The CLI iterates the plan and applies each item.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from daecore.paths import home
from daecore.setup.merge import (
    JsonPatchEngine,
    MarkdownSectionEngine,
    MergeAction,
    TomlBlockEngine,
)


@dataclass
class UninstallItem:
    """One target-file removal action.

    `kind` selects the removal strategy:
        delete-file               — unlink the whole file (sentinel-verified)
        json-remove-by-sentinel   — JSON array entries identified by sentinel
        json-remove-by-key        — JSON object keys identified by sentinel
        markdown-remove-section   — `<!-- daecore-setup:begin/end -->` section
        toml-remove-blocks        — `# _daecore_owned: <s>` blocks
    """

    target_path: Path
    kind: str
    sentinels: list[str] = field(default_factory=list)
    # For JSON ops: pointer path(s) the sentinel lives at.
    json_paths: list[str] = field(default_factory=list)
    # For markdown: the section name in `MarkdownSectionEngine(section=...)`.
    md_section: str | None = None
    # For delete-file: the expected sentinel substring (verify before unlink).
    sentinel_substring: str | None = None
    # Human-readable rationale shown in --dry-run output.
    rationale: str = ''


@dataclass
class UninstallReport:
    """Result of running an `UninstallItem`."""

    item: UninstallItem
    status: str  # 'removed' | 'noop' | 'skip' | 'error'
    detail: str = ''


def build_uninstall_plan(
    project_root: Path,
    *,
    scope: str = 'all',
) -> list[UninstallItem]:
    """Enumerate every Daecore-owned removal target across both scopes.

    `scope` selects which install scope(s) to target:
        'user'    — only `~/.claude/`, `~/.cursor/`, `~/.codex/` artifacts
        'project' — only `<project>/...` artifacts (AGENTS.md, copilot,
                    .mcp.json, project-scope hooks if present)
        'all'     — both (default for `daecore uninstall` without --scope)
    """
    if scope not in ('user', 'project', 'all'):
        raise ValueError(f'unknown scope {scope!r}; expected user/project/all')
    project_root = Path(project_root).resolve()
    items: list[UninstallItem] = []

    if scope in ('user', 'all'):
        items.extend(_user_scope_targets())
    if scope in ('project', 'all'):
        items.extend(_project_scope_targets(project_root))

    return items


# Canonical Daecore-owned Claude-hook filenames. The full list lives
# here because uninstall already enumerates every installed target;
# install.py's drift audit consumes :func:`daecore_hook_prefixes` so the
# two surfaces cannot drift apart.
_DAECORE_HOOK_FILES: tuple[tuple[str, str], ...] = (
    ('session', 'session-daecore-first-banner.js'),
    ('session', 'session-start-daecore-daemon.js'),
    ('prompt', 'prompt-lessons-injector.js'),
    ('prompt', 'prompt-daecore-intent-hint.js'),
    ('stop', 'stop-daecore-write-nudge.js'),
    ('pre', 'pre-daecore-subagent-reminder.js'),
    ('precompact', 'precompact-salience-budget-reset.js'),
)


def daecore_hook_prefixes() -> tuple[str, ...]:
    """Return the filename prefixes that identify Daecore-owned hooks.

    Derived from the canonical install/uninstall target list so adding
    a new hook in one place automatically updates the drift-audit
    surface in :mod:`daecore.setup.install`.
    """
    return tuple(name.split('.', 1)[0] for _sub, name in _DAECORE_HOOK_FILES)


def is_daecore_owned_hook(name: str) -> bool:
    """True if ``name`` matches the canonical Daecore hook-filename prefixes."""
    return name.startswith(daecore_hook_prefixes())


def _user_scope_targets() -> list[UninstallItem]:
    user_claude = Path.home() / '.claude'
    user_cursor = Path.home() / '.cursor'
    user_codex = Path.home() / '.codex'
    out: list[UninstallItem] = []

    hook_targets = [
        ('session', 'session-daecore-first-banner.js', 'claude.hooks.session-start-banner@1'),
        ('session', 'session-start-daecore-daemon.js', 'claude.hooks.session-daemon-autostart@1'),
        ('prompt', 'prompt-lessons-injector.js', 'claude.hooks.user-prompt-intent-hint@1'),
        ('prompt', 'prompt-daecore-intent-hint.js', 'claude.hooks.user-prompt-intent-hint@1'),
        ('stop', 'stop-daecore-write-nudge.js', 'claude.hooks.stop-write-nudge@1'),
        ('pre', 'pre-daecore-subagent-reminder.js', 'claude.hooks.pre-agent-daecore-reminder@1'),
        ('precompact', 'precompact-salience-budget-reset.js', 'claude.hooks.salience-budget-reset@1'),
        ('lib', 'daecore-client.js', 'claude.hooks.lib-daecore-client@1'),
        ('lib', 'daecore-write-outbox.js', 'claude.hooks.lib-daecore-write-outbox@1'),
        ('lib', 'daecore-dedup.js', 'claude.hooks.lib-daecore-dedup@1'),
        ('lib', 'daecore-telemetry.js', 'claude.hooks.lib-daecore-telemetry@1'),
    ]
    for subdir, name, _sentinel in hook_targets:
        out.append(UninstallItem(
            target_path=user_claude / 'hooks' / subdir / name,
            kind='delete-file',
            sentinel_substring='_daecore_owned:',
            rationale=f'Claude hook ({subdir})',
        ))

    # Claude settings.json — unwind the hook entries (sentinel-based)
    # plus the MCP server (key-based).
    out.append(UninstallItem(
        target_path=user_claude / 'settings.json',
        kind='json-remove-by-sentinel',
        sentinels=[
            'claude.hooks.session-start-banner@1',
            'claude.hooks.session-daemon-autostart@1',
            'claude.hooks.user-prompt-intent-hint@1',
            'claude.hooks.pre-agent-daecore-reminder@1',
            'claude.hooks.stop-write-nudge@1',
            'claude.hooks.salience-budget-reset@1',
        ],
        # Positionally zipped with `sentinels` (one path per sentinel) — both
        # SessionStart hooks map to /hooks/SessionStart, so this list repeats it.
        json_paths=[
            '/hooks/SessionStart',   # session-start-banner
            '/hooks/SessionStart',   # session-daemon-autostart
            '/hooks/UserPromptSubmit',
            '/hooks/PreToolUse',
            '/hooks/Stop',
            '/hooks/PreCompact',
        ],
        rationale='Daecore hook entries in Claude settings.json',
    ))
    out.append(UninstallItem(
        target_path=user_claude / 'CLAUDE.md',
        kind='markdown-remove-section',
        md_section='daecore-memory-layer',
        rationale='Daecore framing section in user Claude instructions',
    ))

    # Cursor MDC — wholly-owned file.
    out.append(UninstallItem(
        target_path=user_cursor / 'rules' / '00-daecore-memory-layer.mdc',
        kind='delete-file',
        sentinel_substring='_daecore_owned: cursor.rules.memory-layer',
        rationale='Daecore Cursor MDC rule',
    ))
    out.append(UninstallItem(
        target_path=user_cursor / 'mcp.json',
        kind='json-remove-by-key',
        sentinels=['cursor.mcp.daecore@1'],
        json_paths=['/mcpServers/daecore'],
        rationale='Daecore Cursor MCP server entry in mcp.json',
    ))

    # Codex config.toml — TOML block by sentinel.
    out.append(UninstallItem(
        target_path=user_codex / 'config.toml',
        kind='toml-remove-blocks',
        sentinels=['codex.mcp_servers.daecore@1'],
        rationale='Daecore Codex MCP block in config.toml',
    ))
    return out


def _project_scope_targets(project_root: Path) -> list[UninstallItem]:
    out: list[UninstallItem] = []
    # Project hook surface (if a project-scope install was used).
    hook_targets = [
        ('session', 'session-daecore-first-banner.js'),
        ('session', 'session-start-daecore-daemon.js'),
        ('prompt', 'prompt-lessons-injector.js'),
        ('prompt', 'prompt-daecore-intent-hint.js'),
        ('stop', 'stop-daecore-write-nudge.js'),
        ('pre', 'pre-daecore-subagent-reminder.js'),
        ('precompact', 'precompact-salience-budget-reset.js'),
        ('lib', 'daecore-client.js'),
        ('lib', 'daecore-write-outbox.js'),
        ('lib', 'daecore-dedup.js'),
        ('lib', 'daecore-telemetry.js'),
    ]
    for subdir, name in hook_targets:
        out.append(UninstallItem(
            target_path=project_root / '.claude' / 'hooks' / subdir / name,
            kind='delete-file',
            sentinel_substring='_daecore_owned:',
            rationale=f'Claude hook ({subdir}) at project scope',
        ))

    # Project settings.json (same shape as user-scope).
    out.append(UninstallItem(
        target_path=project_root / '.claude' / 'settings.json',
        kind='json-remove-by-sentinel',
        sentinels=[
            'claude.hooks.session-start-banner@1',
            'claude.hooks.session-daemon-autostart@1',
            'claude.hooks.user-prompt-intent-hint@1',
            'claude.hooks.pre-agent-daecore-reminder@1',
            'claude.hooks.stop-write-nudge@1',
            'claude.hooks.salience-budget-reset@1',
        ],
        # Positionally zipped with `sentinels` (one path per sentinel) — both
        # SessionStart hooks map to /hooks/SessionStart, so this list repeats it.
        json_paths=[
            '/hooks/SessionStart',   # session-start-banner
            '/hooks/SessionStart',   # session-daemon-autostart
            '/hooks/UserPromptSubmit',
            '/hooks/PreToolUse',
            '/hooks/Stop',
            '/hooks/PreCompact',
        ],
        rationale='Daecore hook entries in project Claude settings.json',
    ))

    # Derived risk-domains JSON.
    out.append(UninstallItem(
        target_path=project_root / '.claude' / 'hooks' / 'lib' / 'daecore-risk-domains.json',
        kind='delete-file',
        sentinel_substring='claude.hooks.lib.risk-domains@1',
        rationale='Daecore risk-domains JSON (derived from daecore.toml)',
    ))

    # `.mcp.json` — remove only the daecore key.
    out.append(UninstallItem(
        target_path=project_root / '.mcp.json',
        kind='json-remove-by-key',
        sentinels=['claude.mcp.daecore@1'],
        json_paths=['/mcpServers/daecore'],
        rationale='Daecore MCP server entry in .mcp.json',
    ))
    out.append(UninstallItem(
        target_path=project_root / '.cursor' / 'mcp.json',
        kind='json-remove-by-key',
        sentinels=['cursor.mcp.daecore@1'],
        json_paths=['/mcpServers/daecore'],
        rationale='Daecore Cursor MCP server entry in project .cursor/mcp.json',
    ))

    # AGENTS.md daecore framing section.
    out.append(UninstallItem(
        target_path=project_root / 'AGENTS.md',
        kind='markdown-remove-section',
        md_section='daecore-memory-layer',
        rationale='Daecore framing section in AGENTS.md',
    ))

    # CLAUDE.md instruction files — root + every scoped CLAUDE.md under the
    # project (matches the install walk so uninstall is symmetric). The
    # engine's `remove()` is idempotent, so listing paths that never had
    # the section installed degrades to noop without error.
    from daecore.setup.detection import (
        iter_claude_md_paths,  # local import: avoids cycle at module load
    )
    for claude_md in iter_claude_md_paths(project_root):
        out.append(UninstallItem(
            target_path=claude_md,
            kind='markdown-remove-section',
            md_section='daecore-memory-layer',
            rationale=f'Daecore framing section in {claude_md.relative_to(project_root) if claude_md.is_relative_to(project_root) else claude_md}',
        ))

    # Copilot instructions daecore section.
    out.append(UninstallItem(
        target_path=project_root / '.github' / 'copilot-instructions.md',
        kind='markdown-remove-section',
        md_section='daecore-memory-layer',
        rationale='Daecore framing section in copilot-instructions.md',
    ))
    return out


def apply_uninstall(
    items: list[UninstallItem],
    *,
    dry_run: bool = False,
) -> list[UninstallReport]:
    """Apply each `UninstallItem`. Returns one report per item.

    `dry_run=True` evaluates the action's effect (would-remove? noop?
    error?) without touching disk.
    """
    reports: list[UninstallReport] = []
    for item in items:
        reports.append(_apply_one(item, dry_run=dry_run))
    return reports


def _apply_one(item: UninstallItem, *, dry_run: bool) -> UninstallReport:
    if not item.target_path.exists():
        return UninstallReport(item=item, status='noop', detail='file absent')

    try:
        if item.kind == 'delete-file':
            return _apply_delete_file(item, dry_run=dry_run)
        if item.kind == 'json-remove-by-sentinel':
            return _apply_json_remove(item, dry_run=dry_run, op='upsert-by-sentinel')
        if item.kind == 'json-remove-by-key':
            return _apply_json_remove(item, dry_run=dry_run, op='upsert-by-key')
        if item.kind == 'markdown-remove-section':
            return _apply_markdown_remove(item, dry_run=dry_run)
        if item.kind == 'toml-remove-blocks':
            return _apply_toml_remove(item, dry_run=dry_run)
        return UninstallReport(item=item, status='error', detail=f'unknown kind {item.kind!r}')
    except Exception as exc:  # noqa: BLE001
        return UninstallReport(item=item, status='error', detail=f'{type(exc).__name__}: {exc}')


def _apply_delete_file(item: UninstallItem, *, dry_run: bool) -> UninstallReport:
    try:
        text = item.target_path.read_text(encoding='utf-8')
    except OSError as exc:
        return UninstallReport(item=item, status='error', detail=str(exc))
    expected = item.sentinel_substring or '_daecore_owned:'
    if expected not in text:
        # Sentinel-missing file — refuse to delete blindly. The sentinel-
        # orphan path is handled by `daecore doctor --fix`, which can
        # offer a backup + delete flow. Uninstall stays conservative.
        return UninstallReport(
            item=item, status='skip',
            detail=f'lacks expected sentinel substring {expected!r}; refusing to delete',
        )
    if dry_run:
        return UninstallReport(item=item, status='removed', detail='dry-run: would unlink')
    item.target_path.unlink()
    return UninstallReport(item=item, status='removed', detail='unlinked')


def _apply_json_remove(
    item: UninstallItem,
    *,
    dry_run: bool,
    op: str,
) -> UninstallReport:
    """Use JsonPatchEngine.plan with synthetic remove patches to unwind."""
    eng = JsonPatchEngine()
    existing = item.target_path.read_text(encoding='utf-8')
    remove_op = (
        'remove-by-sentinel' if op == 'upsert-by-sentinel' else 'remove-by-key'
    )
    patches = [
        {'op': remove_op, 'path': path, 'sentinel': sentinel}
        for path, sentinel in zip(item.json_paths, item.sentinels, strict=False)
    ]
    patch_doc = json.dumps({
        '_daecore_setup_version': '0',
        'patches': patches,
    })
    plan = eng.plan(existing, patch_doc, '0', template_hash='uninstall')
    # If the plan produced no-op (already unwound), the payload matches
    # the existing text. Detect that and emit noop.
    if plan.action == MergeAction.NOOP or plan.payload is None:
        return UninstallReport(item=item, status='noop', detail='already unwound')
    if dry_run:
        return UninstallReport(
            item=item, status='removed',
            detail=f'dry-run: would strip {len(patches)} sentinel(s)',
        )
    eng.apply(item.target_path, plan)
    return UninstallReport(
        item=item, status='removed',
        detail=f'stripped {len(patches)} sentinel(s)',
    )


def _apply_markdown_remove(item: UninstallItem, *, dry_run: bool) -> UninstallReport:
    eng = MarkdownSectionEngine(section=item.md_section or 'daecore-memory-layer')
    existing = item.target_path.read_text(encoding='utf-8')
    new_text, removed = eng.remove(existing)
    if not removed:
        return UninstallReport(item=item, status='noop', detail='section absent')
    if dry_run:
        return UninstallReport(
            item=item, status='removed', detail='dry-run: would strip section',
        )
    item.target_path.write_text(new_text, encoding='utf-8', newline='\n')
    return UninstallReport(item=item, status='removed', detail='section stripped')


def _apply_toml_remove(item: UninstallItem, *, dry_run: bool) -> UninstallReport:
    eng = TomlBlockEngine()
    existing = item.target_path.read_text(encoding='utf-8')
    new_text, removed = eng.remove(existing, sentinels=item.sentinels)
    if not removed:
        return UninstallReport(item=item, status='noop', detail='block(s) absent')
    if dry_run:
        return UninstallReport(
            item=item, status='removed', detail='dry-run: would strip block(s)',
        )
    item.target_path.write_text(new_text, encoding='utf-8', newline='\n')
    return UninstallReport(
        item=item, status='removed',
        detail=f'stripped {len(item.sentinels)} block sentinel(s)',
    )


def purge_memory_dir(daecore_home: Path | None = None, *, dry_run: bool = False) -> tuple[str, str]:
    """Opt-in `--purge-memory` action: remove the entire `~/.daecore/` runtime dir.

    Returns `(status, detail)` to surface in the CLI report. Caller
    must explicitly request this — the default uninstall preserves the
    memory store so re-installing resumes from prior state.
    """
    target = daecore_home if daecore_home is not None else (home())
    if not target.exists():
        return ('noop', f'{target} absent')
    if dry_run:
        return ('removed', f'dry-run: would remove {target}')
    import shutil as _shutil
    _shutil.rmtree(target)
    return ('removed', f'removed {target}')
