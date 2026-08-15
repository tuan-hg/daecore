"""Static MCP configuration probes used by host repair preconditions.

Each ``*_finding`` helper inspects one host wiring surface and returns a
:class:`ProbeFinding` only when there is something to report — ``None``
means the surface is absent or healthy.
"""

from __future__ import annotations

import json
from pathlib import Path

from daecore.assurance.repair.probes.findings import ProbeFinding


def _mcp_json_paths_finding(project_root: Path) -> ProbeFinding | None:
    """FAIL when a project ``.mcp.json`` is unparseable or references missing files.

    A stale ``.mcp.json`` (renamed launcher, moved venv) breaks MCP
    reconnect with cryptic JSON-RPC errors. This probe surfaces the
    missing file before the operator encounters the launcher's
    ``can't find __main__`` trace. An absent ``.mcp.json`` is the normal
    user-scope-wired state and reports nothing.
    """
    mcp_json = project_root / '.mcp.json'
    if not mcp_json.exists():
        return None

    try:
        data = json.loads(mcp_json.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        return ProbeFinding(
            'host-templates', 'FAIL',
            f'{mcp_json} unparseable: {exc.__class__.__name__}: {exc}',
        )

    servers = data.get('mcpServers', {})
    if not isinstance(servers, dict):
        return None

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
        return ProbeFinding(
            'host-templates', 'FAIL',
            f'{mcp_json} references missing files: {"; ".join(missing)}. '
            'Run `daecore setup --refresh-templates` to refresh the template.',
        )
    return None


def _mcp_json_template_hash_finding(project_root: Path) -> ProbeFinding | None:
    """WARN on template or content hash drift in a project ``.mcp.json``.

    When the daecore setup template changes (launcher renamed, env vars
    added), existing ``.mcp.json`` files become stale. The
    ``_daecore_setup_template_hash`` key records the hash of the template
    as it shipped; comparing against the current bundled template exposes
    staleness before it hits -32000 at ``/mcp`` reconnect time. This probe
    catches a stale ``--scope project`` install even when the current
    setup plan no longer covers the project file. Absent, non-daecore-managed,
    or unparseable files (the paths probe owns that FAIL) report nothing.
    """
    mcp_json = project_root / '.mcp.json'
    if not mcp_json.exists():
        # daecore setup wires the Claude MCP server at USER scope
        # (~/.claude.json -> mcpServers.daecore) by default; a project
        # .mcp.json only exists under --scope project. A missing project
        # .mcp.json is therefore the normal, healthy state regardless of
        # whether a .claude/ dir is present here — never an activation gap.
        return None

    try:
        data = json.loads(mcp_json.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None  # the paths probe reports the unparseable file

    recorded_template_hash = data.get('_daecore_setup_template_hash')
    if recorded_template_hash is None:
        return None  # legacy or non-daecore-managed .mcp.json — not owned drift

    # Compute the expected template hash from the bundled patch template.
    try:
        from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
        from daecore.setup import template_root as _template_root

        tmpl_path = _template_root() / 'claude-code' / 'mcp.json.patch'
        expected_template_hash = compute_content_hash(normalise_newlines(
            tmpl_path.read_text(encoding='utf-8')
        ))
    except Exception:  # noqa: BLE001 — fail-soft; don't break doctor
        return None

    if recorded_template_hash != expected_template_hash:
        return ProbeFinding(
            'host-templates', 'WARN',
            f'.mcp.json template hash drift '
            f'(recorded={recorded_template_hash}, expected={expected_template_hash}). '
            'Run `daecore setup --refresh-templates` to refresh the daecore env block.',
        )

    # Template hash matches. Only a stamp written under the current basis is
    # comparable. Older installs are migration metadata, not evidence that
    # the operator edited the owned section.
    stamped_content_hash = data.get('_daecore_setup_content_hash')
    if stamped_content_hash is None:
        return None
    try:
        from daecore.setup.merge.json_patch import (
            SETUP_HASH_BASIS,
            SETUP_HASH_BASIS_KEY,
            mcp_json_patches,
            recorded_content_hash,
        )
    except Exception as exc:  # noqa: BLE001 - a broken install must be visible
        return ProbeFinding(
            'host-templates', 'WARN',
            f'.mcp.json ownership contract is unavailable '
            f'({type(exc).__name__}: {exc}). Reinstall Daecore, then run '
            '`daecore setup --refresh-templates`.',
        )
    if data.get(SETUP_HASH_BASIS_KEY) != SETUP_HASH_BASIS:
        return None

    # Check whether the daecore-owned section has been hand-edited since
    # install (content hash drift).
    try:
        # Recomputed through the engine that WRITES the stamp, using the
        # same template's patches: the hash covers a template-anchored
        # projection, so a second derivation here would agree only by
        # coincidence.
        patches = mcp_json_patches()
        current_content_hash = recorded_content_hash(data, patches)
    except Exception as exc:  # noqa: BLE001 - never fail open on ownership
        return ProbeFinding(
            'host-templates', 'WARN',
            f'.mcp.json ownership contract could not be evaluated '
            f'({type(exc).__name__}: {exc}). Reinstall Daecore, then run '
            '`daecore setup --refresh-templates`.',
        )

    if current_content_hash is not None and stamped_content_hash != current_content_hash:
        return ProbeFinding(
            'host-templates', 'WARN',
            '.mcp.json daecore-owned section has been hand-edited since install '
            '(content hash drift). Run `daecore setup --check` to review the diff, '
            'then `--refresh-templates` to reset to the template or '
            '`--refresh-templates --force` to '
            're-stamp the hash while keeping your edits.',
        )

    return None


def _codex_config_transport_finding(path: Path) -> ProbeFinding | None:
    """Static host-safety verdict for the Daecore block in a Codex config.

    Returns a FAIL when the config is unparseable or the Daecore MCP server has
    no transport (no ``command``/``url``) — either state makes Codex reject the
    whole file and refuse to launch — a WARN when the relay script the block
    points at no longer exists (stale runtime after an update), or None when the
    file has no Daecore block or the block is healthy. Pure parse; runs no
    subprocess and never mutates.
    """
    import tomllib

    try:
        raw = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    except OSError as exc:
        return ProbeFinding(
            'host-templates',
            'WARN',
            f'could not inspect Codex config at {path}: '
            f'{type(exc).__name__}: {exc}',
        )
    if (
        'mcp_servers.daecore' not in raw
        and '_daecore_owned: codex.mcp_servers.daecore' not in raw
    ):
        return None
    heal = 'Run `daecore setup --host codex --yes` to heal.'
    try:
        doc = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        # `daecore setup` cannot repair unparseable TOML: its engine splices the
        # Daecore block into the existing text and then validates the result,
        # which still carries the operator's syntax error, so planning raises
        # before anything is written. Declared as a manual action so `--fix`
        # neither prescribes nor prompts for that heal — see
        # `manual_actions_from_payload`.
        instruction = (
            f'Codex config at {path} is not valid TOML ({exc}); the Codex CLI '
            f'cannot load it and will not launch. Hand-fix the TOML syntax error '
            f'(or remove the file and re-run `daecore setup --host codex --yes`).'
        )
        return ProbeFinding(
            'host-templates', 'FAIL', instruction,
            payload={'manual_actions': [instruction]},
        )
    servers = doc.get('mcp_servers')
    server = servers.get('daecore') if isinstance(servers, dict) else None
    if not isinstance(server, dict):
        return None  # mentioned but no resolvable server table — leave to live check
    cmd = server.get('command')
    url = server.get('url')
    if not (str(cmd or '').strip() or str(url or '').strip()):
        # Missing OR empty (e.g. a template var rendered to '') — no transport.
        return ProbeFinding(
            'host-templates',
            'FAIL',
            f'Codex config at {path} has a Daecore MCP server with no transport '
            f'(no command / url); Codex rejects the whole config and will not '
            f'launch. {heal}',
        )
    args = server.get('args')
    if isinstance(args, list):
        for arg in args:
            if (
                isinstance(arg, str)
                and arg.lower().endswith('.py')
                and not Path(arg).exists()
            ):
                return ProbeFinding(
                    'host-templates',
                    'WARN',
                    f'Codex config at {path} points at a Daecore relay script '
                    f'that no longer exists ({arg}) — likely a stale runtime '
                    f'after an update. {heal}',
                )
    return None
