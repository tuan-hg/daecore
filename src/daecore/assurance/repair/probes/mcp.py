"""Static MCP configuration probes used by host repair preconditions.

Each ``*_finding`` helper inspects one host wiring surface and returns a
:class:`ProbeFinding` only when there is something to report — ``None``
means the surface is absent or healthy.
"""

from __future__ import annotations

from pathlib import Path

from daecore.assurance.repair.probes.findings import ProbeFinding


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
