"""Prove daemon shutdown and remove installed runtime files."""
from __future__ import annotations

from pathlib import Path

from daecore import file_probe
from daecore.term import reason


def remove_root(runtime_root: Path, *, dry_run: bool):
    """Remove `~/.daecore/runtime/` -- every side-by-side venv plus the
    `current`/`current.rollback` pointers.

    On Windows the CURRENTLY-RUNNING process may itself be executing out of
    a runtime venv (`daecore uninstall` invoked via `runtime/current` rather
    than the tool seed venv); the busy interpreter file cannot be unlinked
    while this process holds it open. Removal is best-effort and never
    raises for that case -- whatever survives is reported back as a `warn`
    status with a hint to retry after the process exits, so the rest
    of uninstall still completes instead of crashing.
    """
    from daecore.setup.uninstall import UninstallItem, UninstallReport

    item = UninstallItem(
        target_path=runtime_root,
        kind='remove-runtime-root',
        rationale='Side-by-side runtime venvs (daecore-<version>/, current, current.rollback)',
    )
    if not file_probe.path_exists(runtime_root):
        return UninstallReport(item=item, status='noop', detail=f'{runtime_root} absent')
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
