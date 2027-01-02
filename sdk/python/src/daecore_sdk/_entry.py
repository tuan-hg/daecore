"""Read the connection file that `daecore setup` writes."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, TypedDict

from ._errors import DaecoreError, NextStep

_RUN_SETUP: NextStep = ('Run `daecore setup`. If the file is still missing, run `daecore update`.', 'operator', False)

# If Daecore is not running, the relay starts it with these variables, and it then serves all agents.
# So the program's API keys and settings are not passed on.
_ALLOWED_VARIABLES = (
    ('APPDATA', 'COMSPEC', 'HOMEDRIVE', 'HOMEPATH', 'LOCALAPPDATA', 'PATH', 'PATHEXT', 'PROCESSOR_ARCHITECTURE',
     'PROGRAMDATA', 'PROGRAMFILES', 'PROGRAMFILES(X86)', 'PROGRAMW6432', 'SYSTEMDRIVE', 'SYSTEMROOT', 'TEMP',
     'USERNAME', 'USERPROFILE', 'WINDIR')
    if sys.platform == 'win32' else ('HOME', 'LOGNAME', 'PATH', 'SHELL', 'TERM', 'USER')
)


class Entry(TypedDict):
    """The command that connects to Daecore, with its arguments and environment variables."""

    command: str
    args: list[str]
    env: dict[str, str]


def connection_file() -> Path:
    if sys.platform == 'win32':
        local = os.environ.get('LOCALAPPDATA')
        return (Path(local) if local else Path.home() / 'AppData' / 'Local') / 'Daecore' / 'mcp.json'
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Application Support' / 'Daecore' / 'mcp.json'
    data = os.environ.get('XDG_DATA_HOME')
    return (Path(data) if data else Path.home() / '.local' / 'share') / 'daecore' / 'mcp.json'


def connection() -> Entry:
    """Return the command that connects to Daecore, for a framework that starts MCP servers itself.

    Call this each time your program starts, because `daecore setup` can change the command.
    """
    file = connection_file()
    try:
        servers = json.loads(file.read_text(encoding='utf-8'))['mcpServers']
        return _validated(servers['daecore'])
    except FileNotFoundError:
        problem = f"Daecore's connection file {file} does not exist."
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        problem = f"Daecore's connection file {file} has no valid entry for Daecore."
    raise DaecoreError('not_set_up', problem, _RUN_SETUP)


def _validated(entry: Any) -> Entry:
    command, args, env = entry['command'], entry.get('args', []), entry.get('env', {})
    texts = [command, *args, *env.keys(), *env.values()]
    if not command or not isinstance(args, list) or not all(isinstance(text, str) for text in texts):
        raise ValueError('invalid entry')
    return {'command': command, 'args': args, 'env': env}


def relay_environment(entry: Entry) -> dict[str, str]:
    allowed = {name: value for name, value in os.environ.items() if name in _ALLOWED_VARIABLES or name.startswith('XDG_')}
    return allowed | entry['env']
