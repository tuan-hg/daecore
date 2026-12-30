"""Physical control paths and the shared daemon boot log."""
from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

from daecore.relay_support import home_location, protocol, uninstall_record

_BOOT_LOG_ROTATE_BYTES = 1_000_000
SET_ASIDE_MARKER_NAME = 'daecore.retired.json'
_SET_ASIDE_MARKER_MAX_BYTES = 1024 * 1024



def set_aside_marker_path(home: Path) -> Path:
    """The file that sets a folder aside: a finished move left the folder behind, or it never became a home."""
    return Path(home) / SET_ASIDE_MARKER_NAME



def is_set_aside(home: Path) -> bool:
    """Whether ``home`` carries the marker.

    Presence decides. A marker that cannot be read, or holds something else, still sets the
    folder aside: a damaged marker is an interrupted write, never proof that the folder is a home.
    """
    try:
        os.lstat(set_aside_marker_path(home))
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True



def moved_to(home: Path) -> str | None:
    """Where Daecore moved to, when ``home`` is the folder a finished move left and its marker says so."""
    try:
        with open(set_aside_marker_path(home), 'rb') as stream:
            value = json.loads(stream.read(_SET_ASIDE_MARKER_MAX_BYTES))
    except (OSError, ValueError, RecursionError):
        return None
    if isinstance(value, dict) and value.get('state') == 'decaying':
        target = value.get('target')
        if isinstance(target, str) and target:
            return target
    return None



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
    return validate_external_control_dir(home_location.external_state_root(), (home,))



def lifecycle_state_dir(home: Path) -> Path:
    """Durable per-user lifecycle state that survives a POSIX reboot."""
    return validate_external_control_dir(home_location.external_state_root(), (home,))



def lifecycle_lock_path(home: Path) -> Path:
    return lifecycle_control_dir(home) / protocol.LIFECYCLE_LOCK_NAME



def spawn_lock_path(home: Path) -> Path:
    return lifecycle_control_dir(home) / protocol.SPAWN_LOCK_NAME



def uninstall_journal_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / uninstall_record.UNINSTALL_JOURNAL_NAME



def maintenance_intent_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / protocol.MAINTENANCE_INTENT_NAME



def maintenance_manifest_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / protocol.MAINTENANCE_MANIFEST_NAME
