"""What setup writes into a host configuration, and what it must leave alone."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from installation_verifier import (
    runner,
    sandbox,
)


def _codex_mcp_server(drive) -> dict:
    """The isolated Codex host's ``daecore`` MCP server entry, or ``{}``."""
    config_path = drive.box.profile / "codex" / "config.toml"
    try:
        parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    server = parsed.get("mcp_servers", {}).get("daecore", {}) if isinstance(parsed, dict) else {}
    return server if isinstance(server, dict) else {}


def host_mcp_command(drive) -> tuple[tuple[str, ...], dict[str, str]] | None:
    """``(command line, environment)`` a host launches for Daecore's MCP server.

    That is the stable relay under the base interpreter wherever a relay
    ships, not the ``daecore-mcp`` launcher, so a request through it takes
    the path hosts take: relay demand start, serve startup recovery, and a
    handoff to the runtime that should serve. ``None`` when unreadable.
    """
    server = _codex_mcp_server(drive)
    command, args, env = server.get("command"), server.get("args", []), server.get("env", {})
    if not (
        isinstance(command, str) and isinstance(args, list) and isinstance(env, dict)
        and all(isinstance(argument, str) for argument in args)
    ):
        return None
    return (command, *args), {str(key): str(value) for key, value in env.items()}


def _codex_host_readback(drive: runner.Runner) -> tuple[bool, dict[str, bool]]:
    """Read the isolated host files the install claims it converged."""
    from daecore.relay_support.processes import RELAY_IMAGE
    from daecore.subprocesses import WINDOWS_RELAY_LOADER

    config_path = drive.box.profile / "codex" / "config.toml"
    agents_path = drive.box.profile / "codex" / "AGENTS.md"
    server = _codex_mcp_server(drive)
    env = server.get("env", {})
    command = server.get("command")
    args = server.get("args")
    try:
        agents = agents_path.read_text(encoding="utf-8")
    except OSError:
        agents = ""
    try:
        cli_path_matches = (
            Path(str(env.get("DAECORE_CLI"))).resolve(strict=False)
            == drive.box.seed_daecore_exe.resolve(strict=False)
        )
    except (OSError, ValueError):
        cli_path_matches = False
    relay = sandbox.stable_relay(drive.box)
    try:
        relay_transport_matches = bool(
            Path(str(command)).is_file()
            and isinstance(args, list)
            # Predecessors and installations without a verified Windows image
            # still run the script directly. Accept no other inline program.
            and (len(args) == 1 or (
                os.name == 'nt' and Path(str(command)).name.casefold() == RELAY_IMAGE
                and tuple(args[:-1]) == WINDOWS_RELAY_LOADER
            ))
            and Path(str(args[-1])).resolve(strict=False)
            == relay.resolve(strict=False)
            and relay.is_file()
        )
    except (OSError, ValueError):
        relay_transport_matches = False
    evidence = {
        "config_present": config_path.is_file(),
        "mcp_command_present": bool(server.get("command")),
        "mcp_args_present": isinstance(server.get("args"), list),
        "relay_transport_matches": relay_transport_matches,
        "daemon_port_matches": (
            str(env.get("DAECORE_DAEMON_PORT")) == str(drive.box.port)
        ),
        "cli_path_matches": cli_path_matches,
        "constitution_present": (
            "Continuity constitution" in agents and "digest" in agents
        ),
    }
    return all(evidence.values()), evidence


def record_host_setup(
    drive: runner.Runner,
    *,
    name: str,
    installed: runner.Outcome,
    proof: str,
) -> bool:
    host_ok, host_evidence = _codex_host_readback(drive)
    passed = installed.accepted and host_ok
    if not passed:
        drive.retain_for_diagnosis(installed)
    runner.check(
        drive, name, passed,
        passed=proof,
        failed="install did not leave a parseable, correctly targeted Codex host",
        data={**installed.receipt_evidence(), **host_evidence},
        duration_ms=installed.duration_ms,
    )
    return passed


def setup_installed(
    drive: runner.Runner, *options: str, timeout: float = 2400,
    accept: tuple[int, ...] = (0,),
) -> runner.Outcome:
    """Run setup against the already verified installed dependency bytes."""
    # Initial installation took the pinned dependency bytes. Setup reconstructs
    # and checks the installed wheels, then reinstalls them by path. Repeating
    # the external pin would name a second URL for the same package.
    return drive.run('setup', *options, timeout=timeout, accept=accept, pin_dependencies=False)


#: Synthetic user content in the isolated Codex host files. Every removal, and
#: any later managed-template refresh, must keep it.
_FOREIGN_CONFIG_KEY = 'daecore_verifier_foreign'


_FOREIGN_NOTE = 'Verifier sample user instruction: retain this paragraph.'


def _codex_host_files(drive) -> tuple[Path, Path]:
    codex = drive.box.profile / 'codex'
    return codex / 'config.toml', codex / 'AGENTS.md'


def _foreign_config_present(text: str) -> bool:
    try:
        return tomllib.loads(text).get(_FOREIGN_CONFIG_KEY) == 'retained'
    except tomllib.TOMLDecodeError:
        return False


def plant_foreign_host_content(drive) -> None:
    """Add the synthetic user content once; a later removal finds it already there."""
    config, agents = _codex_host_files(drive)
    text = config.read_text(encoding='utf-8')
    if not _foreign_config_present(text):
        config.write_text(f'{_FOREIGN_CONFIG_KEY} = "retained"\n' + text, encoding='utf-8')
    text = agents.read_text(encoding='utf-8')
    if _FOREIGN_NOTE not in text:
        agents.write_text(_FOREIGN_NOTE + '\n\n' + text, encoding='utf-8')


def foreign_host_content_survived(drive) -> bool:
    config, agents = _codex_host_files(drive)
    try:
        return (_foreign_config_present(config.read_text(encoding='utf-8'))
                and _FOREIGN_NOTE in agents.read_text(encoding='utf-8'))
    except OSError:
        return False


def codex_instructions_unwired(drive) -> bool:
    _config, agents = _codex_host_files(drive)
    return not agents.exists() or 'daecore-setup:begin' not in agents.read_text(encoding='utf-8')


def codex_mcp_unwired(drive) -> bool:
    """Whether the isolated Codex config provably names no ``daecore`` MCP server.

    Any ``daecore`` entry counts, even an empty one; a config that cannot be
    read or parsed proves nothing.
    """
    config, _agents = _codex_host_files(drive)
    try:
        parsed = tomllib.loads(config.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return True
    except (OSError, tomllib.TOMLDecodeError):
        return False
    servers = parsed.get('mcp_servers')
    return not (isinstance(servers, dict) and 'daecore' in servers)
