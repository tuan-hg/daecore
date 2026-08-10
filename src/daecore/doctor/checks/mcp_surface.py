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
        # daecore setup wires the Claude MCP server at USER scope
        # (~/.claude.json -> mcpServers.daecore) by default; a project
        # .mcp.json only exists under --scope project. A missing project
        # .mcp.json is therefore the normal, healthy state regardless of
        # whether a .claude/ dir is present here — never an activation gap.
        return DoctorFinding(
            'mcp-json-template-hash', 'OK',
            'no .mcp.json at project root (Claude MCP wired at user scope)',
        )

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

    # Template hash matches. Only a stamp written under the current basis is
    # comparable. Older installs are migration metadata, not evidence that
    # the operator edited the owned section.
    stamped_content_hash = data.get('_daecore_setup_content_hash')
    if stamped_content_hash is None:
        return DoctorFinding(
            'mcp-json-template-hash', 'OK',
            f'.mcp.json matches current daecore setup template '
            f'(hash={recorded_template_hash})',
        )
    try:
        from daecore.setup.merge.json_patch import (
            SETUP_HASH_BASIS,
            SETUP_HASH_BASIS_KEY,
            mcp_json_patches,
            recorded_content_hash,
        )
    except Exception as exc:  # noqa: BLE001 - a broken install must be visible
        return DoctorFinding(
            'mcp-json-template-hash', 'WARN',
            f'.mcp.json ownership contract is unavailable '
            f'({type(exc).__name__}: {exc}). Reinstall Daecore, then run '
            '`daecore setup --refresh-templates`.',
        )
    if data.get(SETUP_HASH_BASIS_KEY) != SETUP_HASH_BASIS:
        return DoctorFinding(
            'mcp-json-template-hash', 'OK',
            '.mcp.json carries legacy ownership metadata; no content edit '
            'comparison was made. The next setup refresh will migrate it.',
        )

    # Check whether the daecore-owned section has been hand-edited since
    # install (content hash drift).
    try:
        current_content_hash = recorded_content_hash(
            data, mcp_json_patches(),
        )
    except Exception as exc:  # noqa: BLE001 - never fail open on ownership
        return DoctorFinding(
            'mcp-json-template-hash', 'WARN',
            f'.mcp.json ownership contract could not be evaluated '
            f'({type(exc).__name__}: {exc}). Reinstall Daecore, then run '
            '`daecore setup --refresh-templates`.',
        )

    if current_content_hash is not None and stamped_content_hash != current_content_hash:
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


def _check_codex_cli_config_home(project_root: Path) -> DoctorFinding:
    """Detect the Codex CLI home mismatch that hides a good Daecore config.

    Daecore setup can write the correct ``[mcp_servers.daecore]`` block,
    but Codex will still show no tools if the launching environment points
    Codex at a different home. This check compares ``codex mcp list`` in
    the current environment with the same command under the config home
    Daecore manages.
    """
    import os as _os

    from daecore.paths import codex_config_home

    codex_home_env = _os.environ.get('CODEX_HOME', '').strip()
    codex_home = codex_config_home()
    codex_config = codex_home / 'config.toml'
    project_config = project_root / '.codex' / 'config.toml'

    has_daecore_config = (
        _codex_config_mentions_daecore(codex_config)
        or _codex_config_mentions_daecore(project_config)
    )
    if not has_daecore_config:
        return DoctorFinding('codex-cli-config-home', 'SKIP', 'no Daecore Codex config found')

    # Static host-safety validation FIRST — no subprocess, and no CODEX_HOME
    # short-circuit. A Daecore MCP server with no transport, or an unparseable
    # config, makes Codex reject the WHOLE file ("invalid transport") so the CLI
    # will not launch at all. That is a hard FAIL an operator must heal, and it
    # must surface even when CODEX_HOME is set or the `codex` binary is absent.
    for _cfg_path in (codex_config, project_config):
        _verdict = _codex_config_transport_finding(_cfg_path)
        if _verdict is not None:
            return _verdict

    if codex_home_env:
        return DoctorFinding(
            'codex-cli-config-home',
            'OK',
            f'CODEX_HOME={codex_home}; Codex should read the Daecore config there',
        )

    # The subprocess probe resolves through the checks package at call time;
    # tests patch `checks._run_codex_mcp_list` to script its verdicts.
    from daecore.doctor import checks as _pkg

    rc, out, err = _pkg._run_codex_mcp_list()
    if rc is None:
        return DoctorFinding(
            'codex-cli-config-home',
            'WARN',
            f'Daecore Codex config exists at {codex_config}, but Codex CLI '
            f'could not be checked: {err}',
        )
    if rc == 0 and 'daecore' in out:
        return DoctorFinding('codex-cli-config-home', 'OK', 'Codex CLI lists Daecore without CODEX_HOME')

    override_env = dict(_os.environ)
    override_env['CODEX_HOME'] = str(codex_home)
    override_rc, override_out, override_err = _pkg._run_codex_mcp_list(env=override_env)
    if override_rc == 0 and 'daecore' in override_out:
        return DoctorFinding(
            'codex-cli-config-home',
            'WARN',
            f'Daecore config is present at {codex_config}, but current '
            f'`codex mcp list` does not see it. Set CODEX_HOME={codex_home} '
            f'in the environment that launches Codex, then restart Codex.',
        )

    detail = (err or out or '').strip()
    if override_err:
        detail = f'{detail}; with CODEX_HOME: {override_err}'.strip('; ')
    # Detect the space-in-home-path EPERM failure machine-agnostically: a shim
    # that splits the home path on the first space sees only the prefix (e.g.
    # `C:\Users\First` of `C:\Users\First Last`) and hits EPERM. Match that
    # truncated prefix for whatever the current user's home actually is.
    home = str(Path.home())
    home_prefix_before_space = home.split(' ', 1)[0] if ' ' in home else ''
    if (
        'EPERM' in detail
        and home_prefix_before_space
        and home_prefix_before_space in detail
    ):
        return DoctorFinding(
            'codex-cli-config-home',
            'WARN',
            f'Daecore Codex config exists at {codex_config}, but the `codex` '
            f'executable on PATH fails before reading MCP config. This usually '
            f'means a stale Windows shim or path-with-space home mismatch. Put '
            f'the correct Codex shim earlier on PATH, set CODEX_HOME={codex_home} '
            f'in the environment that launches Codex, then restart Codex.',
        )
    return DoctorFinding(
        'codex-cli-config-home',
        'WARN',
        f'Daecore Codex config exists at {codex_config}, but Codex CLI did '
        f'not list Daecore. Run `daecore setup --host codex --refresh-templates --yes` '
        f'and restart Codex. Detail: {detail[:240]}',
    )


def _codex_config_mentions_daecore(path: Path) -> bool:
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return False
    return (
        '[mcp_servers.daecore' in text
        or '_daecore_owned: codex.mcp_servers.daecore' in text
    )


def _codex_config_transport_finding(path: Path) -> DoctorFinding | None:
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
    except OSError:
        return None
    if (
        'mcp_servers.daecore' not in raw
        and '_daecore_owned: codex.mcp_servers.daecore' not in raw
    ):
        return None
    heal = 'Run `daecore setup --host codex --yes` to heal.'
    try:
        doc = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        # `daecore setup` cannot repair unparseable TOML — its own parser rejects
        # the file before the heal path — so do NOT prescribe the heal here.
        return DoctorFinding(
            'codex-cli-config-home',
            'FAIL',
            f'Codex config at {path} is not valid TOML ({exc}); the Codex CLI '
            f'cannot load it and will not launch. Hand-fix the TOML syntax error '
            f'(or remove the file and re-run `daecore setup --host codex --yes`).',
        )
    servers = doc.get('mcp_servers')
    server = servers.get('daecore') if isinstance(servers, dict) else None
    if not isinstance(server, dict):
        return None  # mentioned but no resolvable server table — leave to live check
    cmd = server.get('command')
    url = server.get('url')
    if not (str(cmd or '').strip() or str(url or '').strip()):
        # Missing OR empty (e.g. a template var rendered to '') — no transport.
        return DoctorFinding(
            'codex-cli-config-home',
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
                return DoctorFinding(
                    'codex-cli-config-home',
                    'WARN',
                    f'Codex config at {path} points at a Daecore relay script '
                    f'that no longer exists ({arg}) — likely a stale runtime '
                    f'after an update. {heal}',
                )
    return None


def _run_codex_mcp_list(env: dict[str, str] | None = None) -> tuple[int | None, str, str]:
    import shutil
    import subprocess

    codex = shutil.which('codex')
    if not codex:
        return (None, '', 'codex executable not found on PATH')
    try:
        proc = subprocess.run(
            [codex, 'mcp', 'list'],
            capture_output=True,
            text=True,
            encoding='utf-8', errors='replace',  # codex emits UTF-8; never cp1252-decode on Windows
            timeout=8,
            env=env,
            check=False,
        )
    except OSError as exc:
        return (None, '', f'{type(exc).__name__}: {exc}')
    except subprocess.TimeoutExpired:
        return (None, '', 'codex mcp list timed out after 8s')
    return (proc.returncode, proc.stdout, proc.stderr)
