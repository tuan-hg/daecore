"""Prove daemon shutdown and remove installed runtime files."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import file_probe
from daecore.relay_support.environment import handoff_value
from daecore.term import reason


def launcher_removes_runtime(runtime_root: Path) -> bool:
    """Whether the runtime stays for the launcher waiting outside it.

    Windows refuses to delete a program while it runs, and this process runs
    from the runtime with its compiled modules loaded. Its launcher runs from
    the tool environment and outlives it, so that removal is the launcher's.
    The tool environment's own package cannot do this work: it can be older
    than this runtime, and uninstall deletes whatever it does not recognize.
    A linked root is only unlinked, which needs no help.
    """
    if handoff_value('DAECORE_LAUNCHER_WAITING') is None or file_probe.path_is_symlink(runtime_root) \
            or file_probe.path_is_junction(runtime_root):
        return False
    try:
        return Path(sys.prefix).resolve().is_relative_to(runtime_root.resolve())
    except OSError:
        return False


def remove_root(runtime_root: Path, *, dry_run: bool, leave_for_launcher: bool = False):
    """Remove `~/.daecore/runtime/` -- every side-by-side venv plus the
    `current`/`current.rollback` pointers.

    With no launcher waiting, the CURRENTLY-RUNNING process may itself be
    executing out of a runtime venv, and on Windows its busy files cannot be
    unlinked. Removal is best-effort and never raises for that case --
    whatever survives is reported back as a `warn` status with a hint to retry
    after the process exits, so the rest of uninstall still completes instead
    of crashing.
    """
    from daecore.setup.uninstall_types import UninstallItem, UninstallReport

    item = UninstallItem(
        target_path=runtime_root,
        kind='remove-runtime-root',
        rationale='Side-by-side runtime venvs (daecore-<version>/, current, current.rollback)',
    )
    if not file_probe.path_exists(runtime_root):
        return UninstallReport(item=item, status='noop', detail=f'{runtime_root} absent')
    if leave_for_launcher:
        return UninstallReport(item=item, status='deferred', detail=f'{runtime_root} goes when this command exits')
    if dry_run:
        return UninstallReport(
            item=item, status='removed', detail=f'dry-run: would remove {runtime_root}',
        )
    import os
    import shutil
    import stat

    from daecore.filesystem_walk import physical_path

    def keep_going(function, failed, _exc):
        # A read-only entry is made writable and retried; one still in use stays for the report below.
        if function in (os.unlink, os.rmdir):
            try:
                os.chmod(failed, stat.S_IWRITE)
                function(failed)
            except OSError:
                pass

    # Uninstall removes every runtime, including one without use tracking that retirement would keep.
    try:
        if file_probe.path_is_symlink(runtime_root) or file_probe.path_is_junction(runtime_root):
            runtime_root.unlink()  # A linked root is removed as a link; its target is never entered.
        else:
            shutil.rmtree(physical_path(runtime_root), onexc=keep_going)
    except OSError:
        pass  # Whatever survives is reported below.
    if not file_probe.path_exists(runtime_root):
        return UninstallReport(item=item, status='removed', detail=f'removed {runtime_root}')
    return UninstallReport(
        item=item, status='warn',
        detail=(
            f'{runtime_root} partially removed -- some runtime files are still in use. '
            'Close remaining Daecore processes and run `daecore uninstall` again.'
        ),
    )



def stop_daemon(system_home: Path) -> tuple[str, str]:
    """Stop the daemon and prove the singleton is absent before mutation."""
    from daecore._exclusive_lock import probe_lock_held
    from daecore.daemon.activation import request_daemon_stop
    from daecore.daemon_lock import read_lock_owner

    stopped = request_daemon_stop()
    lock_path = Path(system_home) / 'daemon.lock'
    owner = read_lock_owner(lock_path)
    if owner is not None:
        return (
            'failed',
            f'Daecore is still running as pid {owner[0]}; nothing was removed',
        )
    if file_probe.path_exists(lock_path):
        try:
            with open(lock_path, 'a+') as handle:
                if probe_lock_held(handle):
                    return (
                        'failed',
                        'Daecore still holds its lock, but the owner is not verifiable; '
                        'nothing was removed',
                    )
        except OSError as exc:
            return (
                'failed',
                f'cannot verify that Daecore stopped: {reason(exc)}; '
                'nothing was removed',
            )
    if stopped:
        return 'stopped', 'Daecore stopped'
    return 'absent', 'Daecore was not running'
