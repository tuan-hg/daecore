"""One-hop environment transport for internal handoffs."""
from __future__ import annotations

import os

HANDOFF_ENV_VARS = frozenset({
    'DAECORE_SERVE_HANDOFF', 'DAECORE_SPAWN_OUTCOME',
    'DAECORE_INSTALL_TRANSACTION_ID', 'DAECORE_UPDATE_CONVERGENCE',
    'DAECORE_SEED_VENV', 'DAECORE_WMI_SPAWN_COMMAND', 'DAECORE_LAUNCHER_WAITING',
    'DAECORE_SCREEN', 'DAECORE_LAUNCHER_RENAMES', 'DAECORE_RENAME_OUTCOME',
    'DAECORE_LAUNCHER_REMOVES_COMMAND', 'DAECORE_PROGRESS', 'DAECORE_LAUNCHER_ENDS_SCREEN',
})
#: Set by a release's install code for the runtime it starts: the install screen's title is
#: showing, and since when. The runtime's own screen continues under it.
SCREEN_HANDOFF = 'DAECORE_SCREEN'
#: Set for a process whose captured errors reach a screen that can draw its progress.
PROGRESS_HANDOFF = 'DAECORE_PROGRESS'

# A runtime's exit status asking the launcher waiting for it to remove the
# runtime, and after a purge the emptied home too. The launcher deletes files on
# seeing one, so neither may be a value a failing process could return by
# accident. They stop at the launcher.
REMOVE_RUNTIME_EXIT = 0x44414543
REMOVE_HOME_EXIT = 0x44414544
# A runtime's exit status asking the launcher waiting outside the home to rename it, as the
# note the move left says. Only a launcher that set ``DAECORE_LAUNCHER_RENAMES`` is asked.
RENAME_HOME_EXIT = 0x44414545
#: Set by a launcher that waits outside the home and can rename it for a move.
LAUNCHER_RENAMES = 'DAECORE_LAUNCHER_RENAMES'
#: Set by that launcher on the runtime it starts again: what became of the rename it was asked for.
RENAME_OUTCOME = 'DAECORE_RENAME_OUTCOME'
#: Set by a launcher that waits outside the runtime for an uninstall: once it has removed the
#: runtime the uninstall left, it has its installer remove the `daecore` command too.
LAUNCHER_REMOVES_COMMAND = 'DAECORE_LAUNCHER_REMOVES_COMMAND'
#: Set by that launcher when it can also close the uninstall's screen, once the runtime is gone.
LAUNCHER_ENDS_SCREEN = 'DAECORE_LAUNCHER_ENDS_SCREEN'
# The statuses that ask it to: as the two above, from an uninstall and a purge that printed no verdict.
# Only a launcher that offered this is sent one.
END_UNINSTALL_EXIT = 0x44414546
END_PURGE_EXIT = 0x44414547

_CAPTURED_HANDOFFS = None


def capture_handoffs(source=None) -> None:
    """Move entry-time handoffs out of the environment before starting work.

    The seed stub can transfer its capture directly when it enters the package
    in the same process. Repeated entry calls cannot replace or revive values.
    """
    global _CAPTURED_HANDOFFS
    source = os.environ if source is None else source
    if _CAPTURED_HANDOFFS is None:
        _CAPTURED_HANDOFFS = {name: source[name] for name in HANDOFF_ENV_VARS if name in source}
    for name in tuple(source):
        if name.upper() in HANDOFF_ENV_VARS:
            source.pop(name)


def handoff_value(name: str, *, consume: bool = False) -> str | None:
    """Read captured transport evidence; the receiver must still validate it."""
    if _CAPTURED_HANDOFFS is None:
        return None
    return _CAPTURED_HANDOFFS.pop(name, None) if consume else _CAPTURED_HANDOFFS.get(name)


def child_environment(environ=None, *, handoff=None) -> dict[str, str]:
    """Copy ordinary configuration; forward only explicitly selected handoffs.

    Receivers still validate their evidence. Host configuration and the test
    lease are not handoffs and keep their existing inheritance.
    """
    env = {name: value for name, value in (os.environ if environ is None else environ).items()
           if name.upper() not in HANDOFF_ENV_VARS}
    if handoff:
        env.update(handoff)
    return env
