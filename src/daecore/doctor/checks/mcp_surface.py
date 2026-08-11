"""MCP surface probes composed into the host-templates / host-runtime checks.

Each ``*_finding`` helper inspects one host wiring surface and returns a
:class:`DoctorFinding` only when there is something to report — ``None``
means the surface is absent or healthy, so the composing check can render
one honest row instead of a ✓ per absent file.
"""

from __future__ import annotations

import json
from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding


def _mcp_json_paths_finding(project_root: Path) -> DoctorFinding | None:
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
        return DoctorFinding(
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
        return DoctorFinding(
            'host-templates', 'FAIL',
            f'{mcp_json} references missing files: {"; ".join(missing)}. '
            'Run `daecore setup --refresh-templates` to refresh the template.',
        )
    return None


def _mcp_json_template_hash_finding(project_root: Path) -> DoctorFinding | None:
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
        return DoctorFinding(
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
        return DoctorFinding(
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
        return DoctorFinding(
            'host-templates', 'WARN',
            f'.mcp.json ownership contract could not be evaluated '
            f'({type(exc).__name__}: {exc}). Reinstall Daecore, then run '
            '`daecore setup --refresh-templates`.',
        )

    if current_content_hash is not None and stamped_content_hash != current_content_hash:
        return DoctorFinding(
            'host-templates', 'WARN',
            '.mcp.json daecore-owned section has been hand-edited since install '
            '(content hash drift). Run `daecore setup --check` to review the diff, '
            'then `--refresh-templates` to reset to the template or '
            '`--refresh-templates --force` to '
            're-stamp the hash while keeping your edits.',
        )

    return None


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
    except FileNotFoundError:
        return None
    except OSError as exc:
        return DoctorFinding(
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
        return DoctorFinding(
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
        return DoctorFinding(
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
                return DoctorFinding(
                    'host-templates',
                    'WARN',
                    f'Codex config at {path} points at a Daecore relay script '
                    f'that no longer exists ({arg}) — likely a stale runtime '
                    f'after an update. {heal}',
                )
    return None


def _codex_runtime_finding(project_roots: list[Path]) -> DoctorFinding | None:
    """Live-evidence verdict for the Codex CLI actually reaching Daecore.

    Daecore setup can write the correct ``[mcp_servers.daecore]`` block, but
    Codex will still show no tools if the launching environment points Codex
    at a different home. Compares ``codex mcp list`` in the current
    environment with the same command under the config home Daecore manages.

    Returns ``None`` when no Daecore Codex config exists anywhere (the host is
    simply not wired — absence is not a defect) or when the static transport
    probe reports the config broken (host-templates owns that diagnosis; a
    live-probe WARN on top would be a second row for the same root cause).
    """
    import os as _os

    from daecore.paths import codex_config_home

    codex_home_env = _os.environ.get('CODEX_HOME', '').strip()
    codex_home = codex_config_home()
    codex_config = codex_home / 'config.toml'
    project_configs = [root / '.codex' / 'config.toml' for root in project_roots]

    has_daecore_config = _codex_config_mentions_daecore(codex_config) or any(
        _codex_config_mentions_daecore(path) for path in project_configs
    )
    if not has_daecore_config:
        return None

    # Deferral is limited to the USER-scope config, the one file `host-templates`
    # is guaranteed to have probed. Project configs here come from the registry,
    # while that check scans doctor's own workspace targets — the two sets differ
    # whenever the registry read fails (targets collapses to the cwd) or
    # `--project-root` narrows the run. Deferring on a project config outside
    # those targets handed the diagnosis to a row that never scanned it, and
    # silently dropped the `codex mcp list` verdict for the CURRENT environment.
    if _codex_config_transport_finding(codex_config) is not None:
        return None  # statically broken — see the host-templates finding

    if codex_home_env:
        return DoctorFinding(
            'host-runtime',
            'OK',
            f'codex: CODEX_HOME={codex_home}; Codex reads the Daecore config there',
        )

    rc, out, err = _run_codex_mcp_list()
    if rc is None:
        return DoctorFinding(
            'host-runtime',
            'WARN',
            f'codex: Daecore config exists at {codex_config}, but Codex CLI '
            f'could not be checked: {err}',
        )
    if rc == 0 and 'daecore' in out:
        return DoctorFinding(
            'host-runtime', 'OK', 'codex: `codex mcp list` shows Daecore',
        )

    override_env = dict(_os.environ)
    override_env['CODEX_HOME'] = str(codex_home)
    override_rc, override_out, override_err = _run_codex_mcp_list(env=override_env)
    if override_rc == 0 and 'daecore' in override_out:
        return DoctorFinding(
            'host-runtime',
            'WARN',
            f'codex: Daecore config is present at {codex_config}, but current '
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
            'host-runtime',
            'WARN',
            f'codex: Daecore config exists at {codex_config}, but the `codex` '
            f'executable on PATH fails before reading MCP config. This usually '
            f'means a stale Windows shim or path-with-space home mismatch. Put '
            f'the correct Codex shim earlier on PATH, set CODEX_HOME={codex_home} '
            f'in the environment that launches Codex, then restart Codex.',
        )
    return DoctorFinding(
        'host-runtime',
        'WARN',
        f'codex: Daecore config exists at {codex_config}, but Codex CLI did '
        f'not list Daecore. Run `daecore setup --host codex --refresh-templates --yes` '
        f'and restart Codex. Detail: {detail[:240]}',
    )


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
