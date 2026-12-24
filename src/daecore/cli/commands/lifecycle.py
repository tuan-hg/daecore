"""`daecore enable` and `daecore disable`: the whole of Daecore, or one workspace."""
from __future__ import annotations

import sys
from contextlib import closing
from pathlib import Path

from daecore import exit_codes, file_probe, term
from daecore.daemon import disable as daemon_control


def cmd_disable(args) -> int:
    """Turn Daecore off without removing anything, or with a workspace name only that workspace.

    The bare form writes the durable off switch, `~/.daecore/disabled`, and
    stops the running Daecore. The two are independent, so it also stops one
    that still runs behind a switch set earlier. `daecore enable` undoes it.
    """
    if getattr(args, 'workspace', None):
        return _toggle_workspace(args.workspace, disable=True)
    from daecore.enablement import disable

    # A toggle takes seconds and acts on no target worth naming: no header.
    with term.lifecycle(None, stream=sys.stdout) as flow:
        flow.stage('apply', 'Turning Daecore off')
        [switch] = disable(scope='user')
        # A switch that could not be written stops Daecore all the same: each of the two helps without the other.
        flow.stage('apply', 'Stopping Daecore')
        stopped = daemon_control.stop_disabled_daemon()
        if switch.status == 'error':
            return _failed(flow, 'Daecore could not be turned off', f'{switch.target_path}: {switch.detail}')
        if stopped.status == 'error':
            return _failed(flow, 'Daecore did not stop', stopped.detail)
        if stopped.status == 'unowned':
            # Without proof of ownership it is not safe to stop that process, and automation must see the difference.
            flow.finish('partial', title='Daecore disabled', detail=stopped.detail)
            return exit_codes.DRIFT
        if (switch.status, stopped.status) == ('noop', 'absent'):
            flow.finish('complete', title='Daecore is already disabled', detail='nothing changed')
        else:
            flow.finish('complete', title='Daecore disabled',
                        detail="your agents' requests are refused until `daecore enable`")
        return exit_codes.OK


def cmd_enable(args) -> int:
    """Turn Daecore on again, or with a workspace name only that workspace.

    The bare form removes the off switch, then restarts and verifies Daecore
    even when it was on already.
    """
    if getattr(args, 'workspace', None):
        return _toggle_workspace(args.workspace, disable=False)
    from daecore.cli.commands.restart import cmd_restart
    from daecore.enablement import enable, sentinel_state

    with term.lifecycle(None, stream=sys.stdout) as flow:
        flow.stage('apply', 'Turning Daecore on')
        [switch] = enable(scope='user')
        if switch.status == 'error':
            # A Daecore that still runs is left alone while the switch stands.
            return _failed(flow, 'Daecore could not be turned on', f'{switch.target_path}: {switch.detail}')
        if cmd_restart(args, flow=flow) != exit_codes.OK:
            flow.finish('failed', title='Daecore did not start', detail=_switch_now())
            return exit_codes.FAILED
        if sentinel_state(scope='user') != 'enabled':
            flow.finish('failed', title='Daecore did not stay enabled', detail=_switch_now())
            return exit_codes.FAILED
        flow.finish('ready', title='Daecore enabled', detail='open agent sessions reconnect by themselves')
        return exit_codes.OK


def _failed(flow, title: str, cause: str) -> int:
    term.step('fail', title, detail=cause, stream=sys.stderr)
    flow.finish('failed', title=title, detail=_switch_now())
    return exit_codes.FAILED


def _switch_now() -> str:
    """How the off switch stands now. Another command can have changed it meanwhile."""
    from daecore.enablement import sentinel_state

    return {'disabled': "it is turned off: agents' requests are refused, and nothing starts it",
            'enabled': 'it is turned on, and the next tool call or `daecore restart` starts it',
            }.get(sentinel_state(scope='user'), 'whether it is turned on could not be read; see `daecore status`')


# One workspace.

def _toggle_workspace(name: str, *, disable: bool) -> int:
    """`daecore disable <workspace>` / `daecore enable <workspace>`."""
    from daecore.workspace.config_transaction import set_workspace_disabled
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import display_label, selector_argument

    entry, problem = _named_workspace(name.strip())
    if entry is None:
        term.step('fail', problem, stream=sys.stderr)
        return exit_codes.FAILED
    changed = entry.disabled != disable
    if changed:
        entry = set_workspace_disabled(entry.workspace_id, disable)
    problem = _mirror_problem(entry, disabled=disable)
    if problem is not None:
        term.step('warn', "The workspace's setting did not reach the agents", detail=problem,
                  fix='run the command again, or `daecore doctor`', stream=sys.stderr)
    registry = load_registry()
    note = (f'Recall, indexing and syncing skip it until `daecore enable {selector_argument(entry, registry)}`'
            if disable else _catch_up(entry))
    show_toggled(display_label(entry, registry), disable=disable, changed=changed, note=note)
    # The registry decides and has changed. A mirror that disagrees with it is a drift that scripts must see.
    return exit_codes.OK if problem is None else exit_codes.DRIFT


def show_toggled(label: str, *, disable: bool, changed: bool, note: str) -> None:
    """The workspace's new state, with what it means beneath it."""
    state = 'disabled' if disable else 'enabled'
    term.summary(f'{label} {state}' if changed else f'{label} is already {state}', notes=(note,), stream=sys.stdout)


def _catch_up(entry) -> str:
    """How the workspace's files get up to date again."""
    from daecore.server.watch.update_policy import automatic_sync_enabled

    if not file_probe.path_exists(Path(entry.root_path)):
        return f'Its folder is missing: {entry.root_path}'
    if not _is_indexed(entry.workspace_id):
        return 'The search index does not hold its files; run `daecore refresh` in its folder'
    if automatic_sync_enabled():
        return 'Automatic sync catches up its changed files'
    return 'Automatic sync is off; run `daecore sync` to catch up its changed files'


def _is_indexed(workspace_id: str) -> bool:
    """Whether the search index holds this workspace. An index that cannot be read says nothing against it."""
    from daecore.config import load_config
    from daecore.storage.index import connections, file_ledger

    try:
        with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True, metadata_only=True)) as conn:
            return file_ledger.read_workspace(conn, workspace_id) is not None
    except Exception:  # noqa: BLE001 - this only chooses a note
        return True


def _named_workspace(name: str):
    """The workspace that an id, a name or a qualified name selects, or why none does."""
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import WorkspaceSelectorError, resolve_selector

    try:
        registry = load_registry()
        if not registry.workspaces:
            return None, 'no workspace registered — run `daecore add <path>` first'
        return resolve_selector(registry, name), None
    except (ValueError, WorkspaceSelectorError) as exc:
        return None, str(exc)


def _mirror_problem(entry, *, disabled: bool) -> str | None:
    """Bring the workspace's marker beneath `~/.daecore/disabled-workspaces/` in step, and return why that failed.

    The MCP transport reads that marker without loading Daecore, and the
    registry decides. Doctor's workspace check reports the same difference.
    """
    from daecore import enablement

    root = Path(entry.root_path)
    try:
        if not file_probe.path_exists(root):
            return None  # Nothing reads a marker for a folder that is gone.
        [marker] = (enablement.disable if disabled else enablement.enable)(scope='project', project_root=root)
        problem = marker.detail or marker.status if marker.status == 'error' else None
    except Exception as exc:  # noqa: BLE001 - told as a warning, and as drift in the exit code
        problem = term.reason(exc)
    return None if problem is None else f"{enablement.sentinel_path('project', root)}: {problem}"


__all__ = ['cmd_disable', 'cmd_enable', 'show_toggled']
