"""`daecore uninstall` — remove the Daecore system; preserve the memory bundle.

`daecore uninstall` removes the ENTIRE Daecore system by default — the
sentinel-marked host wiring, the side-by-side runtime, the index, model
caches, config/registry, and backups — leaving only the *orphaned memory
bundle* under `~/.daecore/`: the encrypted store(s), the sealed-key material
(`.keystore/`, whose on-disk key is the only copy of the SQLCipher key on the
TPM/DPAPI branch), and an `orphaned.json` manifest. The OS keychain is left
intact so the bundle stays decryptable, and a later `daecore install`
auto-adopts it. `--purge` additionally removes the bundle and this home's
keychain entries — nothing of this home survives; a legacy shared keychain
entry, if present, is retained and reported.

Two removal surfaces live here:

- Host-wiring removal (`build_uninstall_plan` / `apply_uninstall`): Daecore
  owns its sentinel-marked payload only and unwires the same install targets
  as `daecore setup`. The user's `daecore.toml` and consumer chain dispatchers
  (`.claude/hooks/chains/*`) are NEVER touched.
- Home reduction (`reduce_home_to_bundle` / `remove_bundle` /
  `remove_home_root`): preserve-by-allowlist over the home, keyed on the shared
  store-recognition set (`daecore.paths.memory_store_dirs`) so the reducer can
  never delete a layout the presence probe calls a store.

Host-wiring removal encodes each target as an `UninstallItem` with an
`engine`-shaped remover (`'delete-file'`, `'json-remove-by-sentinel'`,
`'json-remove-by-key'`, `'markdown-remove-section'`, `'toml-remove-blocks'`);
the CLI iterates the plan and applies each item.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from daecore.paths import home
from daecore.setup.merge import (
    JsonPatchEngine,
    MarkdownSectionEngine,
    MergeAction,
    SetupError,
    TomlBlockEngine,
)

# === Orphaned memory bundle ===
# `daecore uninstall` removes the entire system EXCEPT the orphaned memory
# bundle, which `daecore install` later auto-adopts. The bundle is exactly:
# the recognised memory store(s), the sealed-key material, and this manifest.
BUNDLE_MANIFEST_FILENAME = 'orphaned.json'
MANIFEST_SCHEMA = 1
# `.keystore/` holds the on-disk sealed master key (TPM/DPAPI branch). On that
# branch it is the ONLY copy of the SQLCipher key, so deleting it would orphan
# `store.enc` permanently — it MUST be preserved alongside the store.
_KEYSTORE_DIRNAME = '.keystore'
_PROJECTS_DIRNAME = 'projects'
_RUNTIME_DIRNAME = 'runtime'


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
    # Exact current entries for hosts that strip the in-band sentinel.
    json_values: list[dict[str, Any] | None] = field(default_factory=list)
    # For markdown: the section name in `MarkdownSectionEngine(section=...)`.
    md_section: str | None = None
    # For delete-file: the expected sentinel substring (verify before unlink).
    sentinel_substring: str | None = None
    # Human-readable rationale shown in --dry-run output.
    rationale: str = ''
    # Concrete action resolved before approval. ``unresolved`` is accepted only
    # as a construction state; :func:`resolve_uninstall_plan` replaces it.
    planned_status: str = 'unresolved'
    planned_detail: str = ''
    preimage_exists: bool | None = None
    preimage_hash: str | None = None
    # Exact replacement bytes. ``None`` means either no write or an approved
    # whole-file unlink, distinguished by ``kind`` + ``planned_status``.
    payload: bytes | None = None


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
    if scope == 'project' and project_root == Path.home().resolve():
        # `<home>/.claude`, `<home>/.codex`, ... ARE the user-scope install.
        # A project-scoped plan rooted there would dismantle the user-scope
        # integration while claiming to leave it untouched.
        raise SetupError(
            'the user home directory is not a project root; a project-scoped '
            'plan there would remove the user-scope install while reporting it '
            'as project cleanup. Run from the project root, or use '
            '--scope user to remove the home-directory integration'
        )
    items: list[UninstallItem] = []

    if scope in ('user', 'all'):
        items.extend(_user_scope_targets())
    # At the user home, the would-be project targets are the same paths as the
    # user targets. A full uninstall therefore omits that duplicate half and
    # still performs the requested user/system removal. Only an explicitly
    # requested project-only scope is refused above.
    if scope in ('project', 'all') and project_root != Path.home().resolve():
        items.extend(_project_scope_targets(project_root))

    return resolve_uninstall_plan(items)


def resolve_uninstall_plan(items: list[UninstallItem]) -> list[UninstallItem]:
    """Resolve every host target into an exact, immutable removal payload."""
    return [
        item if item.planned_status != 'unresolved' else _resolve_uninstall_item(item)
        for item in items
    ]


def _resolve_uninstall_item(item: UninstallItem) -> UninstallItem:
    """Read one target once and freeze its removal result and preimage."""
    try:
        existing_bytes = item.target_path.read_bytes()
    except FileNotFoundError:
        return replace(
            item,
            planned_status='noop',
            planned_detail='file absent',
            preimage_exists=False,
            preimage_hash=None,
        )
    except OSError as exc:
        return replace(
            item,
            planned_status='error',
            planned_detail=f'{type(exc).__name__}: {exc}',
            preimage_exists=True,
        )

    preimage_hash = hashlib.sha256(existing_bytes).hexdigest()
    try:
        existing = existing_bytes.decode('utf-8')
        if item.kind == 'delete-file':
            expected = item.sentinel_substring or '_daecore_owned:'
            if expected not in existing:
                return replace(
                    item,
                    planned_status='skip',
                    planned_detail=(
                        f'lacks expected sentinel substring {expected!r}; '
                        'refusing to delete'
                    ),
                    preimage_exists=True,
                    preimage_hash=preimage_hash,
                )
            return replace(
                item,
                planned_status='removed',
                planned_detail='unlinked',
                preimage_exists=True,
                preimage_hash=preimage_hash,
            )
        if item.kind == 'json-remove-by-sentinel':
            payload, removed, detail = _plan_json_remove(
                item, existing, op='upsert-by-sentinel',
            )
        elif item.kind == 'json-remove-by-key':
            payload, removed, detail = _plan_json_remove(
                item, existing, op='upsert-by-key',
            )
        elif item.kind == 'markdown-remove-section':
            eng = MarkdownSectionEngine(
                section=item.md_section or 'daecore-memory-layer',
            )
            new_text, removed = eng.remove(existing)
            payload = new_text.encode('utf-8') if removed else None
            detail = 'section stripped' if removed else 'section absent'
        elif item.kind == 'toml-remove-blocks':
            eng = TomlBlockEngine()
            new_text, removed = eng.remove(existing, sentinels=item.sentinels)
            payload = new_text.encode('utf-8') if removed else None
            detail = (
                f'stripped {len(item.sentinels)} block sentinel(s)'
                if removed else 'block(s) absent'
            )
        else:
            return replace(
                item,
                planned_status='error',
                planned_detail=f'unknown kind {item.kind!r}',
                preimage_exists=True,
                preimage_hash=preimage_hash,
            )
    except Exception as exc:  # noqa: BLE001 - planning fails closed per target
        return replace(
            item,
            planned_status='error',
            planned_detail=f'{type(exc).__name__}: {exc}',
            preimage_exists=True,
            preimage_hash=preimage_hash,
        )

    return replace(
        item,
        planned_status='removed' if removed else 'noop',
        planned_detail=detail,
        preimage_exists=True,
        preimage_hash=preimage_hash,
        payload=payload,
    )


def _plan_json_remove(
    item: UninstallItem,
    existing: str,
    *,
    op: str,
) -> tuple[bytes | None, bool, str]:
    """Resolve a JSON removal without retaining a live merge-engine callback."""
    eng = JsonPatchEngine()
    remove_op = (
        'remove-by-sentinel' if op == 'upsert-by-sentinel' else 'remove-by-key'
    )
    patches = []
    for index, (path, sentinel) in enumerate(zip(
        item.json_paths, item.sentinels, strict=False,
    )):
        patch: dict[str, Any] = {
            'op': remove_op,
            'path': path,
            'sentinel': sentinel,
        }
        if index < len(item.json_values) and item.json_values[index] is not None:
            patch['value'] = item.json_values[index]
        patches.append(patch)

    patch_doc = json.dumps({
        '_daecore_setup_version': '0',
        'patches': patches,
    })
    try:
        before_doc = json.loads(existing)
    except ValueError:
        return None, False, 'removal produced unreadable JSON'
    merge_plan = eng.plan(existing, patch_doc, '0', template_hash='uninstall')
    if merge_plan.action == MergeAction.NOOP or merge_plan.payload is None:
        return None, False, 'already unwound'
    payload_text = merge_plan.payload
    try:
        result = json.loads(payload_text)
    except ValueError:
        return None, False, 'removal produced unreadable JSON'
    setup_stamp_keys = {
        '_daecore_setup_version',
        '_daecore_setup_template_hash',
        '_daecore_setup_content_hash',
        '_daecore_setup_hash_basis',
    }
    before_payload = {
        key: value for key, value in before_doc.items()
        if key not in setup_stamp_keys
    }
    result_payload = {
        key: value for key, value in result.items()
        if key not in setup_stamp_keys
    }
    if before_payload == result_payload:
        return None, False, 'no daecore entries found'
    return (
        payload_text.encode('utf-8'),
        True,
        'removed Daecore-owned entries',
    )


# Canonical Daecore-owned Claude-hook filenames. The full list lives
# here because uninstall already enumerates every installed target;
# install.py's drift audit consumes :func:`daecore_hook_prefixes` so the
# two surfaces cannot drift apart.
_DAECORE_HOOK_FILES: tuple[tuple[str, str], ...] = (
    ('session', 'session-daecore-first-banner.js'),
    ('session', 'session-start-daecore-daemon.js'),
    ('prompt', 'prompt-salience-relay.js'),
    ('post', 'post-tooluse-salience-relay.js'),
    ('stop', 'stop-daecore-write-nudge.js'),
    ('pre', 'pre-daecore-subagent-reminder.js'),
    ('precompact', 'precompact-salience-budget-reset.js'),
)

_CLAUDE_SETTINGS_HOOKS: tuple[tuple[str, str, str, str], ...] = (
    ('session', 'session-daecore-first-banner.js',
     'claude.hooks.session-start-banner@1', '/hooks/SessionStart'),
    ('session', 'session-start-daecore-daemon.js',
     'claude.hooks.session-daemon-autostart@1', '/hooks/SessionStart'),
    ('prompt', 'prompt-salience-relay.js',
     'claude.hooks.user-prompt-salience@1', '/hooks/UserPromptSubmit'),
    ('post', 'post-tooluse-salience-relay.js',
     'claude.hooks.posttooluse-salience@1', '/hooks/PostToolUse'),
    ('pre', 'pre-daecore-subagent-reminder.js',
     'claude.hooks.pre-agent-daecore-reminder@1', '/hooks/PreToolUse'),
    ('stop', 'stop-daecore-write-nudge.js',
     'claude.hooks.stop-write-nudge@1', '/hooks/Stop'),
    ('precompact', 'precompact-salience-budget-reset.js',
     'claude.hooks.salience-budget-reset@1', '/hooks/PreCompact'),
)


def _claude_settings_removal(root: str | Path) -> tuple[
    list[str], list[str], list[dict[str, Any]],
]:
    """Exact current hook identities paired with their declared event arrays."""

    root_text = str(root).replace('\\', '/')
    sentinels: list[str] = []
    paths: list[str] = []
    values: list[dict[str, Any]] = []
    for subdir, name, sentinel, path in _CLAUDE_SETTINGS_HOOKS:
        sentinels.append(sentinel)
        paths.append(path)
        values.append({
            'hooks': [{
                'type': 'command',
                'command': f'node "{root_text}/{subdir}/{name}"',
            }],
        })
    return sentinels, paths, values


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
    settings_sentinels, settings_paths, settings_values = (
        _claude_settings_removal(user_claude / 'hooks')
    )

    hook_targets = [
        ('session', 'session-daecore-first-banner.js', 'claude.hooks.session-start-banner@1'),
        ('session', 'session-start-daecore-daemon.js', 'claude.hooks.session-daemon-autostart@1'),
        ('prompt', 'prompt-salience-relay.js', 'claude.hooks.user-prompt-salience@1'),
        ('post', 'post-tooluse-salience-relay.js', 'claude.hooks.posttooluse-salience@1'),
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
        sentinels=settings_sentinels,
        json_paths=settings_paths,
        json_values=settings_values,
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
        target_path=user_cursor / 'hooks' / 'daecore-context-bind.js',
        kind='delete-file',
        sentinel_substring='_daecore_owned: cursor.hooks.session-context-bind@1',
        rationale='Daecore Cursor session context hook',
    ))
    out.append(UninstallItem(
        target_path=user_cursor / 'hooks.json',
        kind='json-remove-by-sentinel',
        sentinels=['cursor.hooks.session-context-bind@1'],
        json_paths=['/hooks/sessionStart'],
        rationale='Daecore Cursor sessionStart hook entry in hooks.json',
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
        sentinels=[
            'codex.hooks.session-context-bind@1',
            'codex.mcp_servers.daecore@1',
        ],
        rationale='Daecore Codex context hook and MCP blocks in config.toml',
    ))
    out.append(UninstallItem(
        target_path=user_codex / 'hooks' / 'daecore-context-bind.js',
        kind='delete-file',
        sentinel_substring='_daecore_owned: codex.hooks.session-context-bind@1',
        rationale='Daecore Codex SessionStart context hook',
    ))
    return out


def _project_scope_targets(project_root: Path) -> list[UninstallItem]:
    out: list[UninstallItem] = []
    settings_sentinels, settings_paths, settings_values = (
        _claude_settings_removal('${CLAUDE_PROJECT_DIR}/.claude/hooks')
    )
    # Project hook surface (if a project-scope install was used).
    hook_targets = [
        ('session', 'session-daecore-first-banner.js'),
        ('session', 'session-start-daecore-daemon.js'),
        ('prompt', 'prompt-salience-relay.js'),
        ('post', 'post-tooluse-salience-relay.js'),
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
        sentinels=settings_sentinels,
        json_paths=settings_paths,
        json_values=settings_values,
        rationale='Daecore hook entries in project Claude settings.json',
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
    out.append(UninstallItem(
        target_path=project_root / '.cursor' / 'hooks' / 'daecore-context-bind.js',
        kind='delete-file',
        sentinel_substring='_daecore_owned: cursor.hooks.session-context-bind@1',
        rationale='Daecore project Cursor session context hook',
    ))
    out.append(UninstallItem(
        target_path=project_root / '.cursor' / 'hooks.json',
        kind='json-remove-by-sentinel',
        sentinels=['cursor.hooks.session-context-bind@1'],
        json_paths=['/hooks/sessionStart'],
        rationale='Daecore project Cursor sessionStart hook entry',
    ))

    # Setup repairs an existing project-local Codex Daecore shadow without
    # creating one. Uninstall must therefore unwind that same owned surface.
    out.append(UninstallItem(
        target_path=project_root / '.codex' / 'config.toml',
        kind='toml-remove-blocks',
        sentinels=[
            'codex.hooks.session-context-bind@1',
            'codex.mcp_servers.daecore@1',
        ],
        rationale='Daecore project Codex context hook and MCP blocks',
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
    resolved = resolve_uninstall_plan(items)
    stale = validate_uninstall_plan(resolved)
    if stale:
        stale_by_path = {report.item.target_path: report for report in stale}
        return [
            stale_by_path.get(item.target_path) or UninstallReport(
                item=item,
                status='skip',
                detail='approved uninstall plan was not applied because a target is stale',
            )
            for item in resolved
        ]
    return [_apply_one(item, dry_run=dry_run) for item in resolved]


def validate_uninstall_plan(items: list[UninstallItem]) -> list[UninstallReport]:
    """Validate every target preimage before any host mutation begins."""
    failures: list[UninstallReport] = []
    for item in items:
        if item.planned_status == 'unresolved':
            failures.append(UninstallReport(
                item=item,
                status='error',
                detail='uninstall target was not resolved before approval',
            ))
            continue
        if item.planned_status == 'error':
            failures.append(UninstallReport(
                item=item,
                status='error',
                detail=f'uninstall target could not be planned: {item.planned_detail}',
            ))
            continue
        try:
            current = item.target_path.read_bytes()
        except FileNotFoundError:
            current = None
        except OSError as exc:
            failures.append(UninstallReport(
                item=item,
                status='error',
                detail=f'could not validate approved target: {type(exc).__name__}: {exc}',
            ))
            continue
        exists = current is not None
        if exists != item.preimage_exists:
            failures.append(UninstallReport(
                item=item,
                status='error',
                detail='target existence changed after uninstall plan resolution',
            ))
            continue
        actual_hash = hashlib.sha256(current).hexdigest() if current is not None else None
        if actual_hash != item.preimage_hash:
            failures.append(UninstallReport(
                item=item,
                status='error',
                detail='target content changed after uninstall plan resolution',
            ))
    return failures


def _apply_one(item: UninstallItem, *, dry_run: bool) -> UninstallReport:
    if item.planned_status != 'removed':
        return UninstallReport(
            item=item,
            status=item.planned_status,
            detail=item.planned_detail,
        )
    if dry_run:
        return UninstallReport(
            item=item,
            status='removed',
            detail=f'dry-run: would {item.planned_detail}',
        )
    try:
        if item.kind == 'delete-file':
            item.target_path.unlink()
        else:
            from daecore._atomic_file import atomic_write_bytes

            if item.payload is None or not atomic_write_bytes(item.target_path, item.payload):
                return UninstallReport(
                    item=item,
                    status='error',
                    detail='could not publish the approved uninstall payload',
                )
    except OSError as exc:
        return UninstallReport(
            item=item,
            status='error',
            detail=f'{type(exc).__name__}: {exc}',
        )
    return UninstallReport(item=item, status='removed', detail=item.planned_detail)


# === Orphaned memory bundle: reduce / count / manifest / purge ===

# UNAMBIGUOUS Daecore-authored names: their mere presence proves the directory
# is a Daecore home. The reducer deletes every entry it does not recognise, so
# before it sweeps ANYTHING the directory must prove ownership — a mistyped or
# repurposed DAECORE_HOME pointing at an unrelated directory must never have its
# contents destroyed. Deliberately EXCLUDES generic names (`config.toml`,
# `runtime/`) that collide with countless unrelated projects; those are
# content-verified separately so a bare look-alike cannot authorise the sweep.
# Bare-name ownership markers: a Daecore-SPECIFIC filename whose mere existence
# is proof enough. Deliberately NARROW — generic names that collide with
# unrelated projects (a Java `.keystore` file, a foreign `orphaned.json`, an
# encrypted `meta.enc`, a `runtime/current` pointer) are content- or
# structure-verified below, never trusted by name alone.
_OWNERSHIP_MARKERS: tuple[str, ...] = (
    'daemon_events.jsonl',    # daemon event log — a Daecore-specific filename
)


def _is_daecore_registry_config(path: Path) -> bool:
    """True only when ``path`` is a Daecore registry ``config.toml``.

    A generic project ``config.toml`` must never satisfy the ownership gate.
    Daecore's registry carries ``registry_version`` and/or a ``[[workspaces]]``
    array of ``workspace_id`` entries — a signature no unrelated file shares.
    """
    import tomllib
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    if 'registry_version' in data:
        return True
    workspaces = data.get('workspaces')
    return isinstance(workspaces, list) and any(
        isinstance(w, dict) and 'workspace_id' in w for w in workspaces
    )


def _is_daecore_runtime(path: Path) -> bool:
    """True only when ``path`` is Daecore's side-by-side runtime root.

    Requires a versioned ``daecore-*`` runtime directory — the Daecore-specific
    naming. A directory merely named ``runtime`` holding a bare ``current``
    pointer must NOT satisfy the gate (``current`` is a common marker name), so a
    foreign ``runtime/current`` layout can never authorise the sweep.
    """
    try:
        if not path.is_dir():
            return False
        return any(
            child.is_dir() and child.name.startswith('daecore-')
            for child in path.iterdir()
        )
    except OSError:
        return False


def _is_daecore_keystore(path: Path) -> bool:
    """True when ``path`` is Daecore's ``.keystore`` DIRECTORY holding sealed key
    material — never a bare FILE named ``.keystore`` (the default Java/Android
    keystore filename), which must not authorise the destructive sweep."""
    try:
        if not path.is_dir():
            return False
        from daecore.security.tpm_windows import SEALED_FILENAME
        return (path / SEALED_FILENAME).exists() or any(path.glob('*.sealed'))
    except OSError:
        return False


def _is_daecore_manifest(path: Path) -> bool:
    """True when ``path`` is a Daecore ``orphaned.json`` bundle manifest — it
    parses as JSON carrying the Daecore manifest ``schema`` marker. A foreign
    file that merely shares the name never qualifies."""
    import json
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get('schema') == MANIFEST_SCHEMA


def _daecore_store_present(target: Path) -> bool:
    """True when ``target`` holds a Daecore-authored memory store.

    Authorising the destructive sweep requires Daecore-specific evidence:
    an encrypted ``store.enc`` below ``projects/``. Retired plaintext files
    never count as ownership proof.
    """
    try:
        projects_root = target / 'projects'
        return projects_root.is_dir() and any(
            child.is_dir() and (child / 'store.enc').is_file()
            for child in projects_root.iterdir()
        )
    except OSError:
        return False


def _looks_like_daecore_home(target: Path) -> bool:
    """True when ``target`` carries a Daecore-authored artifact.

    Every admission is either an UNAMBIGUOUS Daecore-specific name (existence is
    proof) or CONTENT/STRUCTURE-verified. Generic names that collide with
    unrelated projects — ``config.toml``, ``runtime/``, ``index.db``, a bare
    ``memory/*.jsonl``, a Java ``.keystore`` FILE, a foreign ``orphaned.json``,
    an encrypted ``meta.enc`` — never authorise by mere existence, so a mistyped
    DAECORE_HOME cannot authorise the destructive sweep of an unrelated
    directory.
    """
    try:
        for name in _OWNERSHIP_MARKERS:
            if (target / name).exists():
                return True
        if _daecore_store_present(target):
            return True
        if _is_daecore_registry_config(target / 'config.toml'):
            return True
        if _is_daecore_keystore(target / _KEYSTORE_DIRNAME):
            return True
        if _is_daecore_manifest(target / BUNDLE_MANIFEST_FILENAME):
            return True
        return _is_daecore_runtime(target / _RUNTIME_DIRNAME)
    except OSError:
        return False


def _dangerous_root_reason(target: Path) -> str | None:
    """Reason ``target`` is a location no uninstall may sweep, or None.

    Applies even to a directory that carries ownership markers: if Daecore
    was ever (mis)configured to use the user home or a workspace root AS its
    home, its markers land next to everything the user owns — sweeping
    "unrecognised" entries there is exactly the disaster this refuses.
    """
    try:
        resolved = target.resolve()
    except OSError as exc:
        return f'cannot resolve {target} ({type(exc).__name__}: {exc})'
    if resolved.parent == resolved:
        return 'refusing to operate on a filesystem root'
    # Refuse a target that CONTAINS the user home or the cwd, not only one equal
    # to them. An ancestor sweep is the disaster: if DAECORE_HOME was pointed at a
    # monorepo/workspace root above the cwd (or above home), reducing "target"
    # would recursively delete the live repository and its siblings. `X.is_relative_to(resolved)`
    # is True when `resolved` is `X` itself OR any ancestor of `X`, so it covers
    # both the equality and the ancestor case in one check.
    try:
        if Path.home().resolve().is_relative_to(resolved):
            return 'refusing to operate on the user home directory or an ancestor of it'
    except OSError:
        pass
    try:
        if Path.cwd().resolve().is_relative_to(resolved):
            return 'refusing to operate on the current working directory or an ancestor of it'
    except OSError:
        pass
    return None


def _refuse_home_reduction(target: Path) -> str | None:
    """Reason the reducer must NOT sweep ``target``, or None to proceed.

    Two independent blast-radius gates: dangerous roots are refused
    unconditionally, and any other directory must carry a Daecore ownership
    marker before its unrecognised entries may be deleted. A marker-less
    directory with nothing to delete passes (an empty or never-provisioned
    home reduces to a no-op, not an error).
    """
    reason = _dangerous_root_reason(target)
    if reason is not None:
        return reason
    if _looks_like_daecore_home(target):
        return None
    try:
        has_entries = any(target.iterdir())
    except OSError as exc:
        return f'cannot enumerate {target} ({type(exc).__name__}: {exc})'
    if has_entries:
        return (
            f'{target} contains no Daecore-authored artifact (config, runtime, '
            'index, store, or key material) — refusing to remove its contents'
        )
    return None


def preflight_home_reduction(target: Path) -> str | None:
    """Return a blast-radius refusal before an uninstall approval boundary.

    The destructive reducers retain their own fail-closed checks. This public
    read-only probe lets the command validate the exact same target before it
    asks for approval or stops the daemon.
    """
    if not target.exists():
        return None
    return _refuse_home_reduction(target)


@dataclass(frozen=True)
class HomeSafetyProof:
    """Frozen filesystem identity for a destructive home operation.

    The ownership predicates prove that a path is eligible at one instant;
    this proof additionally binds approval to the same directory entry and,
    for purge, the same recognised store directories. It intentionally does
    not hash mutable store contents, which the running daemon may update before
    the maintenance lease is acquired.
    """

    target: Path
    resolved_target: Path
    target_identity: tuple[int, int, int, int] | None
    includes_stores: bool
    store_identities: tuple[tuple[str, Path, tuple[int, int, int, int]], ...]


def _filesystem_identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat(follow_symlinks=False)
    return (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mode)


def freeze_home_safety(
    target: Path, *, include_stores: bool = False,
) -> HomeSafetyProof:
    """Capture the path identities that one approved destructive plan owns."""
    from daecore.paths import memory_store_dirs

    target = Path(target)
    exists = target.exists() or _is_fs_link(target)
    resolved = target.resolve(strict=False)
    target_identity = _filesystem_identity(target) if exists else None
    stores: list[tuple[str, Path, tuple[int, int, int, int]]] = []
    if exists and include_stores:
        for store in sorted(memory_store_dirs(target)):
            stores.append((
                str(store.relative_to(target)),
                store.resolve(strict=False),
                _filesystem_identity(store),
            ))
    return HomeSafetyProof(
        target=target,
        resolved_target=resolved,
        target_identity=target_identity,
        includes_stores=include_stores,
        store_identities=tuple(stores),
    )


def revalidate_home_safety(proof: HomeSafetyProof) -> str | None:
    """Return why a frozen destructive target is no longer the approved one."""
    try:
        current = freeze_home_safety(
            proof.target,
            include_stores=proof.includes_stores,
        )
    except OSError as exc:
        return (
            f'cannot revalidate {proof.target} '
            f'({type(exc).__name__}: {exc})'
        )
    if current.resolved_target != proof.resolved_target:
        return f'{proof.target} resolves to a different location after approval'
    if current.target_identity != proof.target_identity:
        return f'{proof.target} was replaced after approval'
    if current.store_identities != proof.store_identities:
        return f'{proof.target} memory-store set changed after approval'
    refusal = preflight_home_reduction(proof.target)
    if refusal is not None:
        return refusal
    return None


def _is_fs_link(path: Path) -> bool:
    """True when ``path`` is itself a filesystem link — a symlink on any
    platform or a Windows directory junction. Anything true here must be
    removed AS a link (delete the link entry, never the tree it points at):
    a linked directory can target a location outside the Daecore home, so
    recursing through it would delete files this process does not own.
    """
    try:
        return path.is_symlink() or path.is_junction()
    except OSError:
        return False


def _remove_path(path: Path, *, dry_run: bool) -> UninstallReport:
    """Remove one non-bundle home artifact (file or dir tree), best-effort.

    A busy or ACL-denied path reports ``error`` rather than raising, so the
    reduce pass finishes and the receipt shows exactly what could not go.
    A symlink or junction is unlinked as a link — the target tree is never
    entered (``os.unlink`` removes directory links on Windows without
    touching their contents).
    """
    item = UninstallItem(
        target_path=path,
        kind='remove-non-bundle',
        rationale='Non-bundle home artifact (index, model cache, config/registry, backups, logs, Archon meta)',
    )
    if not path.exists() and not _is_fs_link(path):
        return UninstallReport(item=item, status='noop', detail='absent')
    if dry_run:
        return UninstallReport(item=item, status='removed', detail=f'dry-run: would remove {path}')
    try:
        if path.is_dir() and not _is_fs_link(path):
            shutil.rmtree(path)
        else:
            path.unlink()
    except OSError as exc:
        return UninstallReport(item=item, status='error', detail=f'{type(exc).__name__}: {exc}')
    return UninstallReport(item=item, status='removed', detail=f'removed {path}')


def reduce_home_to_bundle(
    daecore_home: Path | None = None,
    *,
    dry_run: bool = False,
    remove_runtime: Callable[[Path], UninstallReport] | None = None,
) -> list[UninstallReport]:
    """Reduce the Daecore home to the orphaned memory bundle.

    Preserve exactly three things: every recognised memory store
    (``paths.memory_store_dirs`` — the SHARED store-recognition set, so the
    reducer can never eat a layout the presence probe calls a store), the
    sealed-key material (``.keystore/`` — on the TPM/DPAPI branch the only copy
    of the store's key), and the ``orphaned.json`` manifest. Everything else
    under the home is removed: index, model caches, config/registry, backups,
    logs, and the Archon meta store.

    Preserve-by-ALLOWLIST, not delete-by-denylist: an unrecognised top-level
    entry is deleted, but any recognised store is preserved wholesale, so a new
    encrypted store layout is never silently destroyed.

    ``runtime/`` is routed through ``remove_runtime`` (the busy-interpreter-
    tolerant remover injected by the CLI) instead of a blind ``rmtree`` that
    would choke on the Windows venv this process may be running from.

    Links bound the blast radius: a symlink or junction is only ever removed
    AS a link, and nothing is deleted whose physical location resolves outside
    the home. A linked ``projects/`` root (whose children live elsewhere) is
    preserved wholesale with a loud skip rather than swept through.

    Ownership bounds it further: the sweep refuses dangerous roots and any
    directory carrying no Daecore-authored artifact (see
    :func:`_refuse_home_reduction`) — deleting the unrecognised contents of a
    directory that was never a Daecore home is data destruction, not cleanup.
    A refusal returns one ``error`` report and touches nothing.
    """
    from daecore.paths import memory_store_dirs

    target = daecore_home if daecore_home is not None else home()
    reports: list[UninstallReport] = []
    if not target.exists():
        return reports

    refusal = _refuse_home_reduction(target)
    if refusal is not None:
        return [UninstallReport(
            item=UninstallItem(
                target_path=target,
                kind='refuse-home-reduction',
                rationale='blast-radius guard: ownership / dangerous-root check',
            ),
            status='error',
            detail=refusal,
        )]

    physical_home = target.resolve()
    store_dirs = {d.resolve() for d in memory_store_dirs(target)}
    keystore = (target / _KEYSTORE_DIRNAME).resolve()
    manifest = (target / BUNDLE_MANIFEST_FILENAME).resolve()
    runtime_root = (target / _RUNTIME_DIRNAME).resolve()
    # Resolve the projects root too — comparing resolved paths (not the raw
    # name) keeps this branch case-robust on Windows, matching every other
    # compare here so the reducer can't diverge from memory_store_dirs under a
    # case variation and delete a store the presence probe would preserve.
    projects_root = (target / _PROJECTS_DIRNAME).resolve()

    for entry in sorted(target.iterdir()):
        resolved = entry.resolve()
        if resolved in (keystore, manifest):
            continue  # sealed key material + manifest — the bundle's spine
        if resolved == runtime_root:
            reports.append(
                remove_runtime(entry) if remove_runtime is not None
                else _remove_path(entry, dry_run=dry_run)
            )
            continue
        if resolved in store_dirs:
            continue  # an encrypted store — preserve wholesale
        if resolved == projects_root and entry.is_dir():
            if _is_fs_link(entry):
                # A linked projects root — its children live outside the
                # physical home, so sweeping through it would delete files
                # beyond this uninstall's blast radius. Preserve it wholesale
                # and say so; any recognised stores behind it stay intact.
                reports.append(UninstallReport(
                    item=UninstallItem(
                        target_path=entry,
                        kind='preserve-linked-path',
                        rationale='projects root is a link; children resolve outside the home',
                    ),
                    status='skip',
                    detail=f'link to {resolved}; stray children left untouched',
                ))
                continue
            # Preserve the recognised per-project stores; sweep stray children.
            for child in sorted(entry.iterdir()):
                child_resolved = child.resolve()
                if child_resolved in store_dirs:
                    continue
                if not _is_fs_link(child) and not child_resolved.is_relative_to(physical_home):
                    # A real directory resolving outside the physical home
                    # (a mount point, an unrecognised reparse form) — refuse
                    # rather than reach past the blast radius. A link is fine
                    # here: _remove_path deletes the link entry only.
                    reports.append(UninstallReport(
                        item=UninstallItem(
                            target_path=child,
                            kind='preserve-linked-path',
                            rationale='resolves outside the Daecore home',
                        ),
                        status='skip',
                        detail=f'resolves to {child_resolved}, outside the home; refusing to remove',
                    ))
                    continue
                reports.append(_remove_path(child, dry_run=dry_run))
            continue
        reports.append(_remove_path(entry, dry_run=dry_run))
    return reports


def remove_bundle(
    daecore_home: Path | None = None,
    *,
    dry_run: bool = False,
    store_only: bool = False,
) -> list[UninstallReport]:
    """Delete the orphaned bundle itself — the ``--purge`` extra beyond reduce.

    Removes every recognised memory store, the sealed-key material, and the
    manifest so nothing decryptable survives on disk. The OS-keychain entries
    (a separate store) are removed by the caller via
    ``keychain_common.delete_all_keys``. Best-effort per path.

    ``store_only=True`` restricts the sweep to the recognised memory-store
    directories ONLY — ``.keystore`` and the manifest are never appended to
    the delete list, full stop. Use this for an EXTERNAL store home (the
    parent directory ``DAECORE_MEMORY_HOME`` relocated the store under):
    Daecore's real keystore and manifest live at the system home and are
    purged there through a separate call, so a ``.keystore`` directory or
    ``orphaned.json`` file sitting beside an external store parent may well
    be the operator's OWN unrelated data — deleting it by bare name would be
    data loss, not cleanup.

    Even on the default (``store_only=False``) path, the keystore/manifest
    deletions are gated on the same ownership predicates the reducer uses
    (:func:`_is_daecore_keystore` / :func:`_is_daecore_manifest`) rather than
    trusted by bare filename alone — belt-and-suspenders so a foreign-looking
    artifact sitting at the expected path is never removed on name alone.

    A store directory that is itself a link (the operator relocated it by
    symlink/junction) is unlinked as a link — the contents at the physical
    location are NOT deleted through it; the report says so loudly. The purge
    contract is that nothing of this home survives; a legacy shared keychain
    entry, if present, is retained and reported. Linked store bytes are not
    that permitted exception and require operator removal.
    """
    from daecore.paths import memory_store_dirs

    target = daecore_home if daecore_home is not None else home()
    reports: list[UninstallReport] = []
    if not target.exists():
        return reports
    targets: list[Path] = list(memory_store_dirs(target))
    if not store_only:
        keystore = target / _KEYSTORE_DIRNAME
        if keystore.exists() and _is_daecore_keystore(keystore):
            targets.append(keystore)
        manifest = target / BUNDLE_MANIFEST_FILENAME
        if manifest.exists() and _is_daecore_manifest(manifest):
            targets.append(manifest)
    for path in targets:
        linked_to: Path | None = None
        if _is_fs_link(path):
            try:
                linked_to = path.resolve()
            except OSError:
                linked_to = None
        report = _remove_path(path, dry_run=dry_run)
        if linked_to is not None and report.status == 'removed' and not dry_run:
            # A distinct kind so the CLI can tell this apart from a benign warn
            # (a busy runtime venv) and refuse to claim "purged" while the store
            # bytes provably survive at the link target.
            report = UninstallReport(
                item=UninstallItem(
                    target_path=report.item.target_path,
                    kind='purge-store-residue',
                    rationale='linked store: contents survive at the physical location',
                ),
                status='warn',
                detail=(
                    f'removed the link only; store contents at {linked_to} '
                    'were left on disk — remove them manually'
                ),
            )
        reports.append(report)
    return reports


def remove_home_root(
    daecore_home: Path | None = None, *, dry_run: bool = False,
) -> UninstallReport:
    """`--purge` final step: remove the (bundle-stripped) home directory itself
    so nothing of this home survives; a legacy shared keychain entry, if
    present, is retained and reported. This includes the now-empty
    ``projects/`` and the home dir. Best-effort: a busy runtime remnant on
    Windows reports ``error`` with
    the pipx hint rather than raising. It runs AFTER :func:`remove_bundle`, so
    the store + sealed key are already gone even if this final rmtree cannot
    finish (the running interpreter's venv).
    """
    target = daecore_home if daecore_home is not None else home()
    item = UninstallItem(
        target_path=target,
        kind='remove-home-root',
        rationale='Daecore home directory (final --purge wipe)',
    )
    if not target.exists():
        return UninstallReport(item=item, status='noop', detail='absent')
    # Dangerous-root guard only: by the time this final wipe runs, the reduce
    # and bundle passes have already removed the ownership markers, so the
    # marker gate cannot apply here — but a home that IS the filesystem root,
    # the user home, or the cwd must still never be rmtree'd.
    danger = _dangerous_root_reason(target)
    if danger is not None:
        return UninstallReport(item=item, status='error', detail=danger)
    if dry_run:
        return UninstallReport(item=item, status='removed', detail=f'dry-run: would remove {target}')
    try:
        shutil.rmtree(target)
    except OSError as exc:
        return UninstallReport(
            item=item, status='error',
            detail=(
                f'{type(exc).__name__}: {exc} -- a runtime file is still in use (likely the '
                'running interpreter); run `pipx uninstall daecore` to finish removing the home'
            ),
        )
    return UninstallReport(item=item, status='removed', detail=f'removed {target}')


def _resolve_store_key(config: Any = None) -> bytes | None:
    """Best-effort SQLCipher key via the keystore chain (TPM → keychain →
    machine-derived), GET-ONLY.

    ``create=False`` so counting records during an uninstall never seals or
    mints fresh key material: a TPM-broken host would otherwise fall through to
    the keychain tier and strand a fresh, store-mismatched `daecore.main` entry
    while the operator is trying to REMOVE Daecore. None on any failure — the
    caller degrades gracefully (count is a manifest nicety, never load-bearing).
    """
    try:
        from daecore.security.sqlcipher_keystore import resolve_key
        return resolve_key(config=config, create=False).key
    except Exception:  # noqa: BLE001 — count is best-effort; never raise
        return None


def count_bundle_records(
    daecore_home: Path | None = None, *, config: Any = None,
) -> int | None:
    """Best-effort total generated-memory record count across the bundle.

    Opens each ``projects/<id>/store.enc`` with the per-project key derived
    from the resolved master (``derive_project_key(master, <dir name>)`` —
    the same derivation the store itself uses; the raw master never opens a
    project store), runs ``SELECT COUNT(*) FROM records``, and CLOSES before
    returning (so no handle is left to block the reducer on Windows). Returns
    None on ANY failure
    (no key, driver missing, locked/corrupt store): the count is a nicety for
    the manifest and the "restored N records" line, and uninstall must never
    fail on the crypto stack. Stop the daemon before calling so its own handle
    is released.
    """
    target = daecore_home if daecore_home is not None else home()
    total = 0
    found = False

    projects = target / _PROJECTS_DIRNAME
    key = _resolve_store_key(config) if projects.is_dir() else None
    if key is not None:
        # Guard the driver import + dir listing too (not just per-store) so an
        # ImportError or PermissionError degrades to None instead of raising
        # past this best-effort contract into the CLI's crash boundary.
        try:
            from daecore.security.keys import derive_project_key
            from daecore.storage.encrypted import open_encrypted_db
            children = sorted(projects.iterdir())
        except Exception:  # noqa: BLE001 — driver missing / listing denied
            children = []
        for child in children:
            store = child / 'store.enc'
            if store.exists():
                conn = None
                try:
                    conn = open_encrypted_db(
                        store,
                        derive_project_key(key, child.name),
                        mode='recovery-ro',
                    )
                    row = conn.execute('SELECT COUNT(*) FROM records').fetchone()
                    total += int(row[0])
                    found = True
                except Exception:  # noqa: BLE001 — best-effort per store
                    continue
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:  # noqa: BLE001
                            pass

    return total if found else None


def write_orphaned_manifest(
    daecore_home: Path | None = None,
    *,
    version: str,
    record_count: int | None,
    dry_run: bool = False,
    created_at: str | None = None,
) -> tuple[bool, str]:
    """Write ``<home>/orphaned.json``; return ``(ok, detail)``.

    Call LAST, after the reducer, so the reduce pass can never delete the
    manifest it just wrote. ``created_at`` is injectable for deterministic
    tests; production stamps UTC now.
    """
    target = daecore_home if daecore_home is not None else home()
    manifest_path = target / BUNDLE_MANIFEST_FILENAME
    if dry_run:
        return (True, f'dry-run: would write {BUNDLE_MANIFEST_FILENAME}')
    if created_at is None:
        from daecore.time_utils import utc_now
        created_at = utc_now().isoformat()
    payload = {
        'schema': MANIFEST_SCHEMA,
        'daecore_version': version,
        'created_at': created_at,
        'record_count': record_count,
    }
    try:
        target.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    except OSError as exc:
        return (False, f'{type(exc).__name__}: {exc}')
    return (True, f'wrote {BUNDLE_MANIFEST_FILENAME}')


def read_orphaned_manifest(daecore_home: Path | None = None) -> dict | None:
    """Return the parsed ``orphaned.json`` when a well-formed one exists, else
    None. ``daecore install`` uses this to detect a bundle to adopt."""
    target = daecore_home if daecore_home is not None else home()
    path = target / BUNDLE_MANIFEST_FILENAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def delete_orphaned_manifest(daecore_home: Path | None = None) -> bool:
    """Remove the manifest once install has adopted the bundle. Best-effort."""
    target = daecore_home if daecore_home is not None else home()
    path = target / BUNDLE_MANIFEST_FILENAME
    try:
        path.unlink()
        return True
    except OSError:
        return False
