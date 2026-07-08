"""MCP .mcp.json path and template-hash doctor checks."""

from __future__ import annotations

import json
from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding


def _check_mcp_json_paths(project_root: Path) -> DoctorFinding:
    """Verify ``.mcp.json`` command and script args resolve to files on disk.

    A stale ``.mcp.json`` (renamed launcher, moved venv) breaks MCP
    reconnect with cryptic JSON-RPC errors. This check surfaces the
    missing file before the operator encounters the launcher's
    ``can't find __main__`` trace.
    """
    mcp_json = project_root / '.mcp.json'
    if not mcp_json.exists():
        return DoctorFinding('mcp-json-paths', 'OK', 'no .mcp.json at project root')

    try:
        data = json.loads(mcp_json.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        return DoctorFinding(
            'mcp-json-paths', 'FAIL',
            f'{mcp_json} unparseable: {exc.__class__.__name__}: {exc}',
        )

    servers = data.get('mcpServers', {})
    if not isinstance(servers, dict):
        return DoctorFinding('mcp-json-paths', 'OK', f'no mcpServers object in {mcp_json.name}')

    missing: list[str] = []
    for server_name, spec in servers.items():
        if not isinstance(spec, dict):
            continue
        command = spec.get('command')
        if isinstance(command, str) and ('/' in command or '\\' in command):
            if not Path(command).expanduser().exists():
                missing.append(f'{server_name}.command: {command!r}')
        for i, arg in enumerate(spec.get('args', [])):
            if isinstance(arg, str) and arg.endswith(('.py', '.js', '.mjs')):
                if not Path(arg).expanduser().exists():
                    missing.append(f'{server_name}.args[{i}]: {arg!r}')

    if missing:
        return DoctorFinding(
            'mcp-json-paths', 'FAIL',
            f'{mcp_json} references missing files: {"; ".join(missing)}. '
            'Run `daecore setup --refresh-templates` to refresh the template.',
        )
    return DoctorFinding('mcp-json-paths', 'OK', f'all paths in {mcp_json.name} resolve')


def _check_mcp_json_template_hash(project_root: Path) -> DoctorFinding:
    """Detect template hash drift in ``.mcp.json``.

    When the daecore setup template changes (launcher renamed, env vars
    added), existing ``.mcp.json`` files become stale. The
    ``_daecore_setup_template_hash`` key records the hash of the template
    as it shipped. Comparing against the current bundled template exposes
    staleness so the operator can act before hitting -32000 at ``/mcp``
    reconnect time.
    """
    mcp_json = project_root / '.mcp.json'
    if not mcp_json.exists():
        # Applicability predicate: a missing .mcp.json is only an inactive-
        # applicable feature when a Claude-Code host is actually configured at
        # this root (a ``.claude`` dir is present). A bare directory with no
        # host wired has no MCP server to be absent — that stays OK.
        if (project_root / '.claude').is_dir():
            return DoctorFinding(
                'mcp-json-template-hash', 'ACTIVATION',
                'a Claude-Code host is configured here (.claude/) but no .mcp.json '
                'is present — the Daecore MCP server is not wired, so recall/remember '
                'tools are unavailable. Run `daecore install` to wire the MCP server.',
            )
        return DoctorFinding('mcp-json-template-hash', 'OK', 'no .mcp.json at project root')

    try:
        data = json.loads(mcp_json.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        # Covered by mcp-json-paths; avoid double-reporting.
        return DoctorFinding('mcp-json-template-hash', 'SKIP', '.mcp.json unparseable; see mcp-json-paths')

    recorded_template_hash = data.get('_daecore_setup_template_hash')
    if recorded_template_hash is None:
        return DoctorFinding(
            'mcp-json-template-hash', 'SKIP',
            'no setup hash recorded (legacy or non-daecore-managed .mcp.json)',
        )

    # Compute the expected template hash from the bundled patch template.
    try:
        from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
        from daecore.setup import template_root as _template_root

        tmpl_path = _template_root() / 'claude-code' / 'mcp.json.patch'
        expected_template_hash = compute_content_hash(normalise_newlines(
            tmpl_path.read_text(encoding='utf-8')
        ))
    except Exception as exc:  # noqa: BLE001 — fail-soft; don't break doctor
        return DoctorFinding(
            'mcp-json-template-hash', 'SKIP',
            f'could not compute expected template hash: {exc.__class__.__name__}: {exc}',
        )

    if recorded_template_hash != expected_template_hash:
        return DoctorFinding(
            'mcp-json-template-hash', 'WARN',
            f'.mcp.json template hash drift '
            f'(recorded={recorded_template_hash}, expected={expected_template_hash}). '
            'Run `daecore setup --refresh-templates` to refresh the daecore env block.',
        )

    # Template hash matches. Now check whether the daecore-owned section
    # has been hand-edited since install (content hash drift).
    recorded_content_hash = data.get('_daecore_setup_content_hash')
    if recorded_content_hash is not None:
        try:
            from daecore.setup.merge.json_patch import (
                _canonical_json,
                _collect_owned_payload,
            )
            owned = _collect_owned_payload(data)
            current_content_hash = compute_content_hash(_canonical_json(owned)) if owned else None
        except Exception:  # noqa: BLE001
            current_content_hash = None

        if current_content_hash is not None and recorded_content_hash != current_content_hash:
            return DoctorFinding(
                'mcp-json-template-hash', 'WARN',
                '.mcp.json daecore-owned section has been hand-edited since install '
                '(content hash drift). Run `daecore setup --check` to review the diff, '
                'then `--refresh-templates` to reset to the template or '
                '`--refresh-templates --force` to '
                're-stamp the hash while keeping your edits.',
            )

    return DoctorFinding(
        'mcp-json-template-hash', 'OK',
        f'.mcp.json matches current daecore setup template (hash={recorded_template_hash})',
    )
