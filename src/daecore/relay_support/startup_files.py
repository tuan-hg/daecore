"""Physical control paths and the shared daemon boot log."""
from __future__ import annotations

import os
import stat
import time
from pathlib import Path

from daecore.relay_support import protocol

_BOOT_LOG_ROTATE_BYTES = 1_000_000



def boot_log_path(home: Path) -> Path:
    """The bounded log every daemon spawner appends the child's stderr to."""
    return home / protocol.BOOT_LOG_NAME



def open_daemon_boot_log(cmd: list[str], home: Path):
    """Open the shared daemon boot log for a spawned daemon's stderr, or None.

    A spawn whose stderr goes to DEVNULL dies invisibly (faulthandler, atexit,
    and the CLI crash handler all live inside the process and cannot record a
    death the process does not get to handle), so the relay and the launcher
    append daemon stderr to one bounded log. Best-effort: any failure returns
    None and the caller falls back to DEVNULL; a failed rotation degrades to
    appending in place.
    """
    path = boot_log_path(home)
    try:
        try:
            if path.stat().st_size > _BOOT_LOG_ROTATE_BYTES:
                os.replace(path, path.with_name(path.name + ".1"))
        except OSError:
            pass
        handle = open(path, "ab")
    except OSError:
        return None
    try:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        handle.write(
            f"--- spawn {stamp} spawner_pid={os.getpid()} cmd={cmd}\n".encode(
                "utf-8", "replace",
            )
        )
        handle.flush()
    except OSError:
        try:
            handle.close()
        except OSError:
            pass
        return None
    return handle



class UnsafeControlPathError(RuntimeError):
    """The external control path cannot provide independent physical custody."""



def validate_external_control_dir(control: Path, removable_homes) -> Path:
    """Resolve ``control`` and refuse it inside any removable home.

    The lifecycle lease, the uninstall journal, and the maintenance intent must
    outlive the home they govern: a control file inside the home would vanish
    with a purge and lose the barrier that refuses the next spawn.
    """
    lexical = control.expanduser().absolute()
    directory = Path(lexical.anchor)
    for name in lexical.parts[1:]:
        directory /= name
        try:
            info = directory.lstat()
        except FileNotFoundError:
            break
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & 0x400):
            raise UnsafeControlPathError(f'lifecycle control directory is linked or nonphysical: {directory}')
    resolved = lexical.resolve(strict=False)
    for home in removable_homes:
        removable = Path(home).expanduser().resolve(strict=False)
        if resolved == removable or resolved.is_relative_to(removable):
            raise UnsafeControlPathError(
                f'lifecycle control path {resolved} is inside removable '
                f'Daecore home {removable}'
            )
    # Writers open this spelling without following links. Returning the resolved
    # path would turn a substituted directory into fresh write authority.
    return lexical



def _external_state_root() -> Path:
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA')
        root = Path(base) if base else Path.home() / 'AppData' / 'Local'
        return root.expanduser().resolve(strict=False) / 'DaecoreControl' / 'control'
    state = os.environ.get('XDG_STATE_HOME')
    root = Path(state) if state else Path.home() / '.local' / 'state'
    return root.expanduser().resolve(strict=False) / 'daecore-control' / 'control'



def lifecycle_control_dir(home: Path) -> Path:
    """Per-user OS-lease directory outside every removable home.

    POSIX prefers ``XDG_RUNTIME_DIR`` so a stale lease cannot outlive a
    reboot; the durable state directory is the fallback.
    """
    if os.name != 'nt':
        runtime = os.environ.get('XDG_RUNTIME_DIR')
        if runtime:
            control = Path(runtime).expanduser().resolve(strict=False) / 'daecore-control' / 'control'
            return validate_external_control_dir(control, (home,))
    return validate_external_control_dir(_external_state_root(), (home,))



def lifecycle_state_dir(home: Path) -> Path:
    """Durable per-user lifecycle state that survives a POSIX reboot."""
    return validate_external_control_dir(_external_state_root(), (home,))



def lifecycle_lock_path(home: Path) -> Path:
    return lifecycle_control_dir(home) / protocol.LIFECYCLE_LOCK_NAME



def spawn_lock_path(home: Path) -> Path:
    return lifecycle_control_dir(home) / protocol.SPAWN_LOCK_NAME



def uninstall_journal_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / protocol.UNINSTALL_JOURNAL_NAME



def maintenance_intent_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / protocol.MAINTENANCE_INTENT_NAME



def maintenance_manifest_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / protocol.MAINTENANCE_MANIFEST_NAME
