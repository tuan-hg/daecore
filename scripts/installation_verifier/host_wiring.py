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
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return {}
    servers = parsed.get("mcp_servers")
    server = servers.get("daecore") if isinstance(servers, dict) else None
    return server if isinstance(server, dict) else {}


def _python_transport(drive, command: str, args: list[str]) -> bool:
    from daecore.relay_support.processes import RELAY_IMAGE, named_interpreter
    from daecore.relay_support.runtime_selection import venv_base_python
    from daecore.subprocesses import WINDOWS_RELAY_LOADER

    relay = sandbox.stable_relay(drive.box)
    image = Path(command)
    active = drive.active_runtime_python()
    base = venv_base_python(active.parent.parent) if active else None
    if base is None:
        return False
    if os.name == 'nt':
        base = base.with_name('pythonw.exe')
    # Older releases run the script directly. The only inline loader we
    # accept is the one used with the named Windows interpreter.
    return bool(
        image.is_absolute() and image.is_file()
        and (image == base or image == named_interpreter(base, relay=True))
        and (len(args) == 1 or (
            os.name == 'nt' and image.name.casefold() == RELAY_IMAGE
            and tuple(args[:-1]) == WINDOWS_RELAY_LOADER
        ))
        and Path(args[-1]) == relay and relay.is_file() and not relay.is_symlink()
    )


def _connection(drive, server: dict) -> tuple[tuple[tuple[str, ...], dict[str, str]] | None, dict[str, bool]]:
    """Check and return one read of the host registration, before starting any process."""
    command, args, env = server.get('command'), server.get('args'), server.get('env')
    if not isinstance(env, dict):
        env = {}
    command_ok = isinstance(command, str) and bool(command)
    args_ok = isinstance(args, list) and all(isinstance(arg, str) for arg in args)
    cli = env.get('DAECORE_CLI')
    try:
        managed = getattr(drive, 'managed_relay', None)
        if managed is None:
            matches = command_ok and args_ok and _python_transport(drive, command, args)
        else:
            matches = command_ok and args_ok and (command, *args) == managed.command(drive.box)
            if matches:
                active = drive.active_runtime_python()
                matches = active is not None and bool(managed.verify(drive.box, active))
    except (OSError, RuntimeError, ValueError):
        matches = False
    checks = {
        'mcp_command_present': command_ok,
        'mcp_args_present': args_ok,
        'relay_transport_matches': matches,
        'daemon_port_matches': env.get('DAECORE_DAEMON_PORT') == str(drive.box.port),
        'cli_path_matches': isinstance(cli, str) and Path(cli) == drive.box.seed_daecore_exe,
        'environment_matches': set(env) == {'DAECORE_CLI', 'DAECORE_DAEMON_PORT'},
        'stdio_enabled': server.get('enabled', True) is True and not (
            {'url', 'cwd', 'env_vars', 'bearer_token_env_var'} & server.keys()
        ),
    }
    return (((command, *args), env) if all(checks.values()) else None), checks


def host_mcp_command(drive) -> tuple[tuple[str, ...], dict[str, str]] | None:
    """Return only a command that passed the same checks as the installation receipt."""
    return _connection(drive, _codex_mcp_server(drive))[0]


def _codex_host_readback(drive: runner.Runner) -> tuple[bool, dict[str, bool]]:
    """Read the isolated host files the install claims it converged."""
    config_path, agents_path = _codex_host_files(drive)
    _, checks = _connection(drive, _codex_mcp_server(drive))
    try:
        agents = agents_path.read_text(encoding='utf-8')
    except (OSError, UnicodeError):
        agents = ''
    evidence = {
        'config_present': config_path.is_file(),
        **checks,
        'constitution_present': 'Continuity constitution' in agents and 'digest' in agents,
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
