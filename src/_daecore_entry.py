"""The launcher behind the ``daecore`` and ``daecore-mcp`` commands.

The pipx or uv tool environment holds only this file and uv. Daecore itself runs
from a managed runtime under ``~/.daecore/runtime/daecore-<version>/``, on a
managed Python, and ``~/.daecore/runtime/current`` names the active one -- a real
symlink on platforms that support it, and on Windows (where creating a symlink
needs a privilege most installs do not have) a small text file whose body is the
target path.

The launcher does three things. It routes a command, it stages a release for the
few commands a runtime cannot serve for itself, and it hands over: to the selected
runtime, or to a staged release's ``_handover.py``. It uses the standard library
alone and never imports the ``daecore`` package, because whatever it does freezes
on every machine that holds it, and a later release cannot repair code already
running. ``python -m daecore`` shares this exact authority: ``daecore.__main__``
delegates to :func:`main`, so both public spellings select the same runtime.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace


def suppress_windows_error_dialogs() -> None:
    """Set the process policy before child creation; descendants inherit it."""
    if os.name != 'nt':
        return
    import ctypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetErrorMode.restype = ctypes.c_uint
    kernel.SetErrorMode.argtypes = [ctypes.c_uint]
    kernel.SetErrorMode.restype = ctypes.c_uint
    # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX.
    required = 0x0001 | 0x0002 | 0x8000
    mode = kernel.GetErrorMode()
    if mode & required != required:
        kernel.SetErrorMode(mode | required)


suppress_windows_error_dialogs()

# Updated independently inside the tool seed by ``daecore update``.  The seed
# is a stable handoff point, not a second Daecore runtime; this integer lets a
# managed runtime tell an older launcher from a current one without importing
# anything from the seed.
LAUNCHER_PROTOCOL_VERSION = 14

# BEGIN GENERATED RUNTIME USE
def _runtime_control_windows_known_folder(folder_id: str) -> Path:
    """Ask Windows for one of the account's folders, which needs no environment variable."""
    import ctypes
    from ctypes import wintypes
    first, second, third, fourth, fifth = folder_id.split('-')
    raw = int(first, 16).to_bytes(4, 'little') + int(second, 16).to_bytes(2, 'little') + int(third, 16).to_bytes(2, 'little') + bytes.fromhex(fourth + fifth)
    shell = ctypes.WinDLL('shell32', use_last_error=True)
    ole = ctypes.WinDLL('ole32', use_last_error=True)
    shell.SHGetKnownFolderPath.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.HANDLE, ctypes.POINTER(ctypes.c_wchar_p)]
    shell.SHGetKnownFolderPath.restype = ctypes.c_long
    ole.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole.CoTaskMemFree.restype = None
    found = ctypes.c_wchar_p()
    status = shell.SHGetKnownFolderPath(ctypes.c_char_p(raw), 0, None, ctypes.byref(found))
    try:
        if status != 0 or not found.value:
            raise OSError(f'Windows could not locate the account folder {folder_id}')
        return Path(found.value)
    finally:
        ole.CoTaskMemFree(ctypes.cast(found, ctypes.c_void_p))

def _runtime_control_user_profile_dir() -> Path:
    """The account's home folder, found even when a host passes no environment."""
    try:
        return Path.home()
    except RuntimeError:
        if os.name != 'nt':
            raise
    try:
        return _runtime_control_windows_known_folder('5E6C858F-0E22-4760-9AFE-EA3317B67173')
    except OSError as exc:
        raise RuntimeError('Could not determine home directory.') from exc

def _runtime_control_per_user_state_dir() -> Path:
    """The per-user folder that holds Daecore's control directory.

    ``LOCALAPPDATA`` or ``XDG_STATE_HOME`` selects it when set, which is how tests and isolated runs
    keep their own. Otherwise the operating system's own answer for the account is used.
    """
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA')
        return Path(base) if base else _runtime_control_windows_known_folder('F1B32785-6FBA-4FCF-9D55-7B8E7F157091')
    state = os.environ.get('XDG_STATE_HOME')
    return Path(state) if state else _runtime_control_user_profile_dir() / '.local' / 'state'

def _runtime_control_control_root_under(state_dir: Path) -> Path:
    name = 'DaecoreControl' if os.name == 'nt' else 'daecore-control'
    return state_dir.expanduser().resolve(strict=False) / name / 'control'

def _runtime_control_external_state_root() -> Path:
    """The per-user control directory, outside every home."""
    return _runtime_control_control_root_under(_runtime_control_per_user_state_dir())

class _runtime_control_UnsafeControlPathError(RuntimeError):
    """The external control path cannot provide independent physical custody."""

def _runtime_control_validate_external_control_dir(control: Path, removable_homes) -> Path:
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
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024:
            raise _runtime_control_UnsafeControlPathError(f'lifecycle control directory is linked or nonphysical: {directory}')
    resolved = lexical.resolve(strict=False)
    for home in removable_homes:
        removable = Path(home).expanduser().resolve(strict=False)
        if resolved == removable or resolved.is_relative_to(removable):
            raise _runtime_control_UnsafeControlPathError(f'lifecycle control path {resolved} is inside removable Daecore home {removable}')
    return lexical

def _runtime_control_lifecycle_state_dir(home: Path) -> Path:
    """Durable per-user lifecycle state that survives a POSIX reboot."""
    return _runtime_control_validate_external_control_dir(_runtime_control_external_state_root(), (home,))

def _runtime_custody_identity_sid_text(sid):
    import ctypes
    from ctypes import wintypes
    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    security.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    security.ConvertSidToStringSidW.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    value = ctypes.c_void_p()
    if not security.ConvertSidToStringSidW(sid, ctypes.byref(value)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.wstring_at(value)
    finally:
        kernel.LocalFree(value)

def _runtime_custody_identity_windows_user():
    import _winapi
    import ctypes
    from ctypes import wintypes
    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    security.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    security.OpenProcessToken.restype = wintypes.BOOL
    security.GetTokenInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    security.GetTokenInformation.restype = wintypes.BOOL
    token = wintypes.HANDLE()
    if not security.OpenProcessToken(kernel.GetCurrentProcess(), 8, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        size = wintypes.DWORD()
        security.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))
        if not 0 < size.value <= 65536:
            raise OSError('Windows user identity is unavailable')
        buffer = ctypes.create_string_buffer(size.value)
        if not security.GetTokenInformation(token, 1, buffer, len(buffer), ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        return _runtime_custody_identity_sid_text(ctypes.c_void_p.from_buffer(buffer).value)
    finally:
        _winapi.CloseHandle(token.value)

def _runtime_custody_identity_windows_security(handle):
    """Read owner and discretionary grants from the opened kernel object."""
    import ctypes
    from ctypes import wintypes
    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    pointer = ctypes.c_void_p
    security.GetSecurityInfo.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, *[ctypes.POINTER(pointer)] * 5]
    security.GetSecurityInfo.restype = wintypes.DWORD
    security.GetAce.argtypes = [pointer, wintypes.DWORD, ctypes.POINTER(pointer)]
    security.GetAce.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [pointer]
    kernel.LocalFree.restype = pointer
    owner, dacl, descriptor = (pointer(), pointer(), pointer())
    result = security.GetSecurityInfo(handle, 1, 5, ctypes.byref(owner), None, ctypes.byref(dacl), None, ctypes.byref(descriptor))
    if result:
        raise ctypes.WinError(result)
    try:
        if not owner.value or not dacl.value:
            raise OSError('daemon identity has no owner or discretionary ACL')
        grants = []
        count = ctypes.c_ushort.from_address(dacl.value + 4).value
        for index in range(count):
            ace = pointer()
            if not security.GetAce(dacl, index, ctypes.byref(ace)):
                raise ctypes.WinError(ctypes.get_last_error())
            kind = ctypes.c_ubyte.from_address(ace.value).value
            ace_flags = ctypes.c_ubyte.from_address(ace.value + 1).value
            if ace_flags & 8:
                continue
            if kind in {1, 6, 10, 12}:
                continue
            if kind not in {0, 5, 9, 11}:
                raise OSError('daemon identity has an unsupported discretionary grant')
            mask = ctypes.c_uint32.from_address(ace.value + 4).value
            offset = 8
            if kind in {5, 11}:
                flags = ctypes.c_uint32.from_address(ace.value + 8).value
                offset = 12 + 16 * bool(flags & 1) + 16 * bool(flags & 2)
            grants.append((mask, _runtime_custody_identity_sid_text(ace.value + offset)))
        return (_runtime_custody_identity_sid_text(owner), grants)
    finally:
        kernel.LocalFree(descriptor)

def _runtime_private_create_windows_private_directory_for_sid(path, user):
    """The private-directory primitive also used before dependencies install."""
    import ctypes
    from ctypes import wintypes

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [('length', wintypes.DWORD), ('descriptor', ctypes.c_void_p), ('inherit', wintypes.BOOL)]
    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    convert = security.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    convert.restype = wintypes.BOOL
    kernel.CreateDirectoryW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(SecurityAttributes)]
    kernel.CreateDirectoryW.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    descriptor = ctypes.c_void_p()
    sddl = f'O:{user}D:P(A;OICI;FA;;;{user})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)'
    if not convert(sddl, 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attributes = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptor, False)
        if not kernel.CreateDirectoryW(str(path), ctypes.byref(attributes)):
            error = ctypes.get_last_error()
            if error in {80, 183}:
                raise FileExistsError(str(path))
            raise ctypes.WinError(error)
    finally:
        kernel.LocalFree(descriptor)

RUNTIME_USE_PROTOCOL = 1

RUNTIME_USE_RECORD = '.daecore-runtime.json'

def is_managed_runtime_location(root):
    """Recognize the address only; the current enrollment proves ownership."""
    root = Path(root)
    parent, name = root.parent.name, root.name
    if os.name == 'nt':
        parent, name = parent.casefold(), name.casefold()
    return parent == 'runtime' and name.startswith('daecore-')

def runtime_directory_identity(root):
    info = Path(root).lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise OSError('runtime directory is linked or unavailable')
    return info.st_dev, info.st_ino

def runtime_use_record(root, *, read_bytes=None):
    """Read only the current protocol; absence means untracked process use."""
    root = Path(root)
    path = root / RUNTIME_USE_RECORD
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 4096
            or getattr(info, 'st_file_attributes', 0) & 0x400):
        raise OSError('runtime use record is not an owned bounded file')
    try:
        if read_bytes is not None:
            value = json.loads(read_bytes(path))
        else:
            with path.open('rb') as stream:
                opened = os.fstat(stream.fileno())
                if (opened.st_dev, opened.st_ino, opened.st_size) != (info.st_dev, info.st_ino, info.st_size):
                    raise OSError('runtime use record changed during inspection')
                value = json.loads(stream.read(4097))
    except (ValueError, UnicodeError) as exc:
        raise OSError('runtime use record is unreadable') from exc
    if (not isinstance(value, dict) or not {'protocol', 'id', 'control', 'state'} <= set(value)
            or type(value['protocol']) is not int or value['protocol'] != RUNTIME_USE_PROTOCOL
            or not isinstance(value['id'], str) or len(value['id']) != 32
            or any(character not in '0123456789abcdef' for character in value['id'])
            or not isinstance(value['control'], str) or not 0 < len(value['control']) <= 2048
            or value['state'] not in ('staged', 'verified', 'failed')):
        raise OSError('runtime use protocol is unsupported')
    _runtime_control_pool_path(value['control'], root.parent.parent)
    return value

def runtime_fallback_problem(root):
    """Structural completeness alone never grants ordinary fallback eligibility."""
    try:
        record = runtime_use_record(root)
        if record is None:
            return 'runtime has no verified completion or tracked process-use protocol'
        if record['state'] != 'verified':
            return f"runtime is {record['state']}; no verified activation permits fallback"
    except OSError as exc:
        return str(exc)
    return None

def runtime_control_directory(home):
    """Choose the durable lifecycle namespace once, when enrolling the runtime."""
    try:
        return _runtime_control_lifecycle_state_dir(home) / 'runtime-use'
    except (_runtime_control_UnsafeControlPathError, ValueError, UnicodeError) as exc:
        raise OSError(str(exc)) from exc

def _runtime_control_pool_path(control, home):
    pool = Path(control)
    names = (pool.name, pool.parent.name, pool.parent.parent.name)
    if os.name == 'nt':
        names = tuple(name.casefold() for name in names)
    expected = ('runtime-use', 'control', 'daecorecontrol' if os.name == 'nt' else 'daecore-control')
    if not pool.is_absolute() or '..' in pool.parts or names != expected:
        raise OSError('runtime control location is outside its owned namespace')
    try:
        return _runtime_control_validate_external_control_dir(pool, (home,))
    except (_runtime_control_UnsafeControlPathError, ValueError, UnicodeError) as exc:
        raise OSError(str(exc)) from exc

def ensure_runtime_control_pool(control, home):
    """Recreate missing control storage with physical custody and private ACLs."""
    pool = _runtime_control_pool_path(control, home)
    if os.name == 'nt':
        try:
            _close_runtime_handle(_runtime_windows_handle(pool, False, pool=True))
            return pool
        except FileNotFoundError:
            pass
    with contextlib.ExitStack() as held:
        if os.name == 'nt':
            user = _runtime_custody_identity_windows_user()
            current = Path(pool.anchor)
            held.callback(_close_runtime_handle, _runtime_windows_handle(current, False, pool=True, custody=False))
            for name in pool.parts[1:]:
                current /= name
                try:
                    _runtime_private_create_windows_private_directory_for_sid(current, user)
                except FileExistsError:
                    pass
                handle = _runtime_windows_handle(current, False, pool=True, custody=current == pool)
                held.callback(_close_runtime_handle, handle)
        else:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            fd = os.open(pool.anchor, flags)
            held.callback(os.close, fd)
            for name in pool.parts[1:]:
                ancestor = os.fstat(fd)
                if (ancestor.st_uid not in {0, os.getuid()}
                        or ancestor.st_mode & 0o022 and not ancestor.st_mode & stat.S_ISVTX):
                    raise OSError('runtime control storage has an untrusted ancestor')
                try:
                    child = os.open(name, flags, dir_fd=fd)
                except FileNotFoundError:
                    try:
                        os.mkdir(name, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                    child = os.open(name, flags, dir_fd=fd)
                fd = child
                held.callback(os.close, fd)
            info = os.fstat(fd)
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise OSError('runtime control pool is not private to its owner')
    return pool

def _runtime_windows_handle(root, exclusive, *, pool=False, custody=True):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    # Read handles deny write/delete. The exclusive holder requests both,
    # denies other writers, and may delete its gate after the runtime detaches.
    handle = create(str(root), 0x80000000 | 0x20000 | (0x40000000 | 0x10000 if exclusive else 0),
                    3 if pool else 1 | (4 if exclusive else 0), None, 3, 0x02000000 | 0x00200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        runtime_directory_identity(root)
        if custody:
            owner, grants = _runtime_custody_identity_windows_security(handle)
            user = _runtime_custody_identity_windows_user()
            # OWNER RIGHTS is allowed only after proving this user's ownership.
            if owner != user or any(mask and sid not in {user, 'S-1-3-4', 'S-1-5-18', 'S-1-5-32-544'} for mask, sid in grants):
                raise OSError('runtime gate control directory is not private to its owner')
    except BaseException:
        _close_runtime_handle(handle)
        raise
    return handle

def _close_runtime_handle(handle):
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        close = ctypes.WinDLL('kernel32', use_last_error=True).CloseHandle
        close.argtypes = [wintypes.HANDLE]
        close.restype = wintypes.BOOL
        close(handle)
    else:
        os.close(handle)

def _open_runtime_gate(directory, exclusive):
    """Create one private external gate under its already enrolled control pool."""
    if os.name == 'nt':
        parent = _runtime_windows_handle(directory.parent, False, pool=True)
        try:
            try:
                _runtime_private_create_windows_private_directory_for_sid(directory, _runtime_custody_identity_windows_user())
            except FileExistsError:
                pass
            return _runtime_windows_handle(directory, exclusive)
        finally:
            _close_runtime_handle(parent)
    import fcntl

    with contextlib.ExitStack() as held:
        parent = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        held.callback(os.close, parent)
        info = os.fstat(parent)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise OSError('runtime gate pool is not private to its owner')
        try:
            os.mkdir(directory.name, 0o700, dir_fd=parent)
        except FileExistsError:
            pass
        gate = os.open(directory.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        held.callback(os.close, gate)
        info = os.fstat(gate)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise OSError('runtime gate directory is not private to its owner')
        fd = os.open('lease', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=gate)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise OSError('runtime gate is not a private owned file')
            fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
            return fd
        except BaseException:
            os.close(fd)
            raise

class RuntimeUsePin:
    """One OS-held admission, explicitly closed by owners or by process exit."""

    def __init__(self, root, *, exclusive=False, home=None):
        self.root = Path(root).absolute()
        self.identity = runtime_directory_identity(self.root)
        self.handle = None
        self.windows = os.name == 'nt'
        self.exclusive = exclusive
        try:
            record = runtime_use_record(self.root)
            if record is None:
                raise OSError('runtime has no tracked process-use protocol; automatic retirement is blocked')
            pool = ensure_runtime_control_pool(record['control'], self.root.parent.parent if home is None else home)
            self.gate = pool / f"{record['id']}-{self.identity[0]:x}-{self.identity[1]:x}"
            self.handle = _open_runtime_gate(self.gate, exclusive)
            current = runtime_use_record(self.root)
            if (runtime_directory_identity(self.root) != self.identity
                    or current is None or (current['id'], current['control']) != (record['id'], record['control'])):
                raise OSError('runtime identity changed during admission')
        except BaseException:
            self.close()
            raise

    def close(self):
        handle, self.handle = self.handle, None
        if handle is not None:
            _close_runtime_handle(handle)

    def retire_gate(self, detached):
        """Forget the gate while its directory identity still exists in disposal."""
        if (not self.exclusive or self.handle is None or is_managed_runtime_location(detached)
                or runtime_directory_identity(detached) != self.identity):
            raise OSError('runtime gate release requires its exact detached directory')
        if not self.windows:
            info = (self.gate / 'lease').lstat()
            opened = os.fstat(self.handle)
            if (info.st_dev, info.st_ino) != (opened.st_dev, opened.st_ino):
                raise OSError('runtime gate changed before release')
            (self.gate / 'lease').unlink()
        self.gate.rmdir()

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        self.close()

def hold_current_runtime():
    """Pin this interpreter once; never release early during interpreter shutdown."""
    root = Path(sys.prefix).absolute()
    if getattr(sys, '_daecore_runtime_pin', None) is not None:
        return
    if not is_managed_runtime_location(root):
        return
    if runtime_use_record(root) is not None:
        sys._daecore_runtime_pin = RuntimeUsePin(root)

def hold_runtime_startup():
    """A .pth failure must stop startup, since site otherwise only prints it."""
    try:
        hold_current_runtime()
    except Exception as exc:  # noqa: BLE001 - site would otherwise print the failure and run unprotected code
        print(f'daecore: runtime admission failed: {exc}', file=sys.stderr, flush=True)
        os._exit(78)

def _runtime_command_roots(command, roots, environment):
    selected = {Path(root).absolute() for root in roots}
    executables = []
    if isinstance(command, (list, tuple)) and command:
        executables.append(command[0])
    if os.name == 'nt' and environment is not None and environment.get('__PYVENV_LAUNCHER__'):
        executables.append(environment['__PYVENV_LAUNCHER__'])
    for value in executables:
        executable = Path(os.fsdecode(value))
        scripts = executable.parent.name.casefold() if os.name == 'nt' else executable.parent.name
        if executable.is_absolute() and scripts in ('scripts' if os.name == 'nt' else 'Scripts', 'bin'):
            root = executable.parent.parent
            if is_managed_runtime_location(root):
                selected.add(root)
    return sorted(selected, key=str)

@contextlib.contextmanager
def runtime_child(command, *, roots=(), **kwargs):
    """Pin before launch and inherit only these fresh handles into the child."""
    if os.name == 'nt':
        # An explicit console handoff supplies zero after checking the console.
        kwargs.setdefault('creationflags', subprocess.CREATE_NO_WINDOW)
    with contextlib.ExitStack() as held:
        pins = []
        for root in _runtime_command_roots(command, roots, kwargs.get('env', os.environ)):
            if runtime_use_record(root) is not None:
                pins.append(held.enter_context(RuntimeUsePin(root)))
        if pins:
            if os.name == 'nt':
                startup = copy.copy(kwargs.get('startupinfo')) if kwargs.get('startupinfo') else subprocess.STARTUPINFO()
                startup.lpAttributeList = dict(startup.lpAttributeList or {})
                handles = list(startup.lpAttributeList.get('handle_list', ()))
                for pin in pins:
                    os.set_handle_inheritable(pin.handle, True)
                    handles.append(pin.handle)
                startup.lpAttributeList['handle_list'] = handles
                kwargs.update(startupinfo=startup, close_fds=True)
            else:
                descriptors = list(kwargs.get('pass_fds', ()))
                for pin in pins:
                    os.set_inheritable(pin.handle, True)
                    descriptors.append(pin.handle)
                kwargs['pass_fds'] = tuple(descriptors)
        yield kwargs

def runtime_popen(command, *, runtime_roots=(), **kwargs):
    with runtime_child(command, roots=runtime_roots, **kwargs) as options:
        return subprocess.Popen(command, **options)

def runtime_run(command, *, runtime_roots=(), **kwargs):
    with runtime_child(command, roots=runtime_roots, **kwargs) as options:
        return subprocess.run(command, **options)
# END GENERATED RUNTIME USE

# BEGIN GENERATED FILESYSTEM OBSERVATION
def path_stat(path: str | os.PathLike, *, follow_symlinks: bool = True) -> os.stat_result | None:
    """Inspect a path, returning None only when the OS confirms it is missing."""
    try:
        return Path(path).stat(follow_symlinks=follow_symlinks)
    except FileNotFoundError:
        return None

def path_exists(path: str | os.PathLike, *, follow_symlinks: bool = True) -> bool:
    """Test presence; non-following probes count a dangling link as present."""
    return path_stat(path, follow_symlinks=follow_symlinks) is not None

def path_is_file(path: str | os.PathLike, *, follow_symlinks: bool = True) -> bool:
    """Test regular-file type without suppressing inspection errors."""
    info = path_stat(path, follow_symlinks=follow_symlinks)
    return info is not None and stat.S_ISREG(info.st_mode)

def path_is_dir(path: str | os.PathLike, *, follow_symlinks: bool = True) -> bool:
    """Test directory type without suppressing inspection errors."""
    info = path_stat(path, follow_symlinks=follow_symlinks)
    return info is not None and stat.S_ISDIR(info.st_mode)

def path_is_symlink(path: str | os.PathLike) -> bool:
    """Inspect the directory entry itself; an unreadable link is not a plain file."""
    info = path_stat(path, follow_symlinks=False)
    return info is not None and stat.S_ISLNK(info.st_mode)

file_probe = SimpleNamespace(
    path_stat=path_stat,
    path_exists=path_exists,
    path_is_file=path_is_file,
    path_is_dir=path_is_dir,
    path_is_symlink=path_is_symlink,
)
# END GENERATED FILESYSTEM OBSERVATION

# BEGIN GENERATED HANDOFF ENVIRONMENT
HANDOFF_ENV_VARS = frozenset({
    'DAECORE_SERVE_HANDOFF', 'DAECORE_SPAWN_OUTCOME',
    'DAECORE_INSTALL_TRANSACTION_ID', 'DAECORE_UPDATE_CONVERGENCE',
    'DAECORE_SEED_VENV', 'DAECORE_WMI_SPAWN_COMMAND', 'DAECORE_LAUNCHER_WAITING',
    'DAECORE_SCREEN', 'DAECORE_LAUNCHER_RENAMES', 'DAECORE_RENAME_OUTCOME',
    'DAECORE_LAUNCHER_REMOVES_COMMAND', 'DAECORE_PROGRESS', 'DAECORE_LAUNCHER_ENDS_SCREEN',
})

SCREEN_HANDOFF = 'DAECORE_SCREEN'

PROGRESS_HANDOFF = 'DAECORE_PROGRESS'

REMOVE_RUNTIME_EXIT = 0x44414543

REMOVE_HOME_EXIT = 0x44414544

RENAME_HOME_EXIT = 0x44414545

LAUNCHER_RENAMES = 'DAECORE_LAUNCHER_RENAMES'

RENAME_OUTCOME = 'DAECORE_RENAME_OUTCOME'

LAUNCHER_REMOVES_COMMAND = 'DAECORE_LAUNCHER_REMOVES_COMMAND'

LAUNCHER_ENDS_SCREEN = 'DAECORE_LAUNCHER_ENDS_SCREEN'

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
# END GENERATED HANDOFF ENVIRONMENT

# Set on the child: the venv this stub is running from (the tool seed).
# The redirected runtime compares the seed's installed version against its
# own to detect an external `pipx upgrade`/reinstall that the pointer
# redirect would otherwise hide forever (see
# ``daecore.daemon.runtime.detect_seed_drift``). Exporting one env var
# leaves version comparison and reporting in the real CLI.
_SEED_ENV_VAR = "DAECORE_SEED_VENV"

# How long a finished uninstall waits for the files of the runtime it left.
RUNTIME_REMOVAL_WAIT_SECONDS = 20.0




def seed_manager(venv: Path) -> str | None:
    """Identify a persistent tool environment from its installer's receipt.

    A directory name or an environment hint alone cannot make a development
    environment a launcher seed. Conflicting or malformed receipts prove no owner.
    This reader also runs before the Daecore package can be imported.
    """
    if not venv.is_absolute():
        return None
    try:
        pipx = venv / 'pipx_metadata.json'
        uv = venv / 'uv-receipt.toml'
        if file_probe.path_exists(pipx) == file_probe.path_exists(uv):
            return None
        if file_probe.path_exists(pipx):
            apps = json.loads(pipx.read_text(encoding='utf-8'))['main_package']['apps']
            return 'pipx' if isinstance(apps, list) and any(
                isinstance(app, str) and app.lower() in {'daecore', 'daecore.exe'}
                for app in apps
            ) else None
        tool = tomllib.loads(uv.read_text(encoding='utf-8'))['tool']
        requirements, entrypoints = tool['requirements'], tool['entrypoints']
        if not isinstance(requirements, list) or not isinstance(entrypoints, list):
            return None
        # uv defines the first requirement as the tool target; later rows
        # are --with dependencies and do not own the environment's uninstall.
        owns_package = bool(requirements) and isinstance(requirements[0], dict) and requirements[0].get('name') == 'daecore'
        owns_command = any(
            isinstance(row, dict) and row.get('name') in {'daecore', 'daecore.exe'}
            and row.get('from', 'daecore') == 'daecore'
            and isinstance(row.get('install-path'), str)
            and Path(row['install-path']).is_absolute()
            for row in entrypoints
        )
        return 'uv' if owns_package and owns_command else None
    except (KeyError, TypeError, ValueError, OSError, RecursionError, RuntimeError):
        return None


def _managed_seed_venv(venv: Path) -> Path | None:
    return venv if seed_manager(venv) is not None else None


# The home is resolved as ``daecore.paths.home()`` resolves it, from the same
# source: the daemon and the relay locate ``runtime/current`` there, so a second
# rule here would send the launcher to a different folder.
# BEGIN GENERATED HOME LOCATION
HOME_ENV_VAR = 'DAECORE_HOME'

HOME_POINTER_NAME = 'home.json'

HOME_POINTER_VERSION = 1

HOME_POINTER_MAX_BYTES = 65536

HOME_POINTER_READ_ATTEMPTS = 3

_POINTER_PATHS = {}

_POINTER_HOMES = {}

class HomePointerError(RuntimeError):
    """The home pointer exists and cannot be trusted, so no home is resolved."""

def windows_known_folder(folder_id: str) -> Path:
    """Ask Windows for one of the account's folders, which needs no environment variable."""
    import ctypes
    from ctypes import wintypes

    first, second, third, fourth, fifth = folder_id.split('-')
    raw = (int(first, 16).to_bytes(4, 'little') + int(second, 16).to_bytes(2, 'little')
           + int(third, 16).to_bytes(2, 'little') + bytes.fromhex(fourth + fifth))
    shell = ctypes.WinDLL('shell32', use_last_error=True)
    ole = ctypes.WinDLL('ole32', use_last_error=True)
    shell.SHGetKnownFolderPath.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.HANDLE,
                                           ctypes.POINTER(ctypes.c_wchar_p)]
    shell.SHGetKnownFolderPath.restype = ctypes.c_long
    ole.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole.CoTaskMemFree.restype = None
    found = ctypes.c_wchar_p()
    status = shell.SHGetKnownFolderPath(ctypes.c_char_p(raw), 0, None, ctypes.byref(found))
    try:
        if status != 0 or not found.value:
            raise OSError(f'Windows could not locate the account folder {folder_id}')
        return Path(found.value)
    finally:
        ole.CoTaskMemFree(ctypes.cast(found, ctypes.c_void_p))

def user_profile_dir() -> Path:
    """The account's home folder, found even when a host passes no environment."""
    try:
        return Path.home()
    except RuntimeError:
        if os.name != 'nt':
            raise
    try:
        return windows_known_folder('5E6C858F-0E22-4760-9AFE-EA3317B67173')
    except OSError as exc:
        # Callers already treat ``Path.home()``'s error as "no home can be found".
        raise RuntimeError('Could not determine home directory.') from exc

def per_user_state_dir() -> Path:
    """The per-user folder that holds Daecore's control directory.

    ``LOCALAPPDATA`` or ``XDG_STATE_HOME`` selects it when set, which is how tests and isolated runs
    keep their own. Otherwise the operating system's own answer for the account is used.
    """
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA')
        return Path(base) if base else windows_known_folder('F1B32785-6FBA-4FCF-9D55-7B8E7F157091')
    state = os.environ.get('XDG_STATE_HOME')
    return Path(state) if state else user_profile_dir() / '.local' / 'state'

def control_root_under(state_dir: Path) -> Path:
    name = 'DaecoreControl' if os.name == 'nt' else 'daecore-control'
    return state_dir.expanduser().resolve(strict=False) / name / 'control'

def external_state_root() -> Path:
    """The per-user control directory, outside every home."""
    return control_root_under(per_user_state_dir())

def home_pointer_path() -> Path:
    state_dir = per_user_state_dir()
    path = _POINTER_PATHS.get(state_dir)
    if path is None:
        path = _POINTER_PATHS[state_dir] = control_root_under(state_dir) / HOME_POINTER_NAME
    return path

def default_home() -> Path:
    return user_profile_dir() / '.daecore'

def home_pointer_digest(fields: dict) -> str:
    """The digest a pointer carries: SHA-256 over every other field, as canonical JSON."""
    covered = {name: value for name, value in fields.items() if name != 'sha256'}
    body = json.dumps(covered, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(body.encode('utf-8')).hexdigest()

def encode_home_pointer(home: Path, *, journal: str | None = None) -> bytes:
    """The exact bytes of a pointer naming ``home``, for a writer to publish atomically."""
    home = Path(home)
    if not home.is_absolute():
        raise ValueError(f'a home pointer names an absolute path, not {home}')
    fields = {
        'version': HOME_POINTER_VERSION,
        'home': str(home),
        'set_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'journal': journal,
    }
    fields['sha256'] = home_pointer_digest(fields)
    return json.dumps(fields, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')

def decode_home_pointer(raw: bytes) -> Path:
    """The home a pointer names; ``ValueError`` says why its bytes cannot be trusted."""
    try:
        fields = json.loads(raw.decode('utf-8'))
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError('it is not valid JSON') from None
    if not isinstance(fields, dict):
        raise ValueError('it is not a JSON object')
    if fields.get('sha256') != home_pointer_digest(fields):
        raise ValueError('its contents do not match its digest')
    home = fields.get('home')
    if not isinstance(home, str) or '\x00' in home or not Path(home).is_absolute():
        raise ValueError('it names no absolute folder')
    return Path(home)

def read_home_pointer_file(path: Path) -> Path | None:
    """One bounded, physical read of the pointer file; ``None`` when there is none.

    A writer replaces the file and never edits it in place, so a file with the same identity, size
    and modification time is the file already parsed.
    """
    try:
        info = path.lstat()
    except FileNotFoundError:
        _POINTER_HOMES.clear()
        return None
    if stat.S_ISDIR(info.st_mode):
        # Writing the record replaces a file; it never removes a folder someone put there.
        raise ValueError('a folder is in its place; move that folder away first')
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > HOME_POINTER_MAX_BYTES
            or getattr(info, 'st_file_attributes', 0) & 0x400):
        raise ValueError('it is not a plain file of the expected size')
    # A second link can appear without changing the file's identity, size or modification time.
    seen = (str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    if seen in _POINTER_HOMES:
        return _POINTER_HOMES[seen]
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_nlink != 1
                or (opened.st_dev, opened.st_ino, opened.st_size) != (info.st_dev, info.st_ino, info.st_size)):
            raise OSError('the file changed while it was read')
        home = decode_home_pointer(stream.read(HOME_POINTER_MAX_BYTES + 1))
    _POINTER_HOMES.clear()
    _POINTER_HOMES[seen] = home
    return home

def read_home_pointer() -> Path | None:
    """The home the pointer names, ``None`` when no pointer exists, or :class:`HomePointerError`.

    A writer replaces the file atomically, so a read that collides with a replacement is tried
    again; contents that fail their checks are never retried, because they cannot be half-written.
    """
    path = home_pointer_path()
    problem = 'it could not be read'
    for attempt in range(HOME_POINTER_READ_ATTEMPTS):
        try:
            return read_home_pointer_file(path)
        except ValueError as exc:
            problem = str(exc)
            break
        except OSError as exc:
            problem = exc.strerror or str(exc)
            if attempt + 1 < HOME_POINTER_READ_ATTEMPTS:
                time.sleep(0.02)
    raise HomePointerError(
        f"the record of Daecore's location is damaged: {path} ({problem}). Run `daecore setup` once "
        f"with {HOME_ENV_VAR} set to Daecore's folder; it writes the record again"
    )

def daecore_home() -> Path:
    """Resolve the Daecore home; the directory is not created here.

    ``DAECORE_HOME`` wins when set to a non-blank value, then the pointer, then ``~/.daecore``.
    """
    override = os.environ.get(HOME_ENV_VAR, '').strip()
    if override:
        return Path(override).expanduser().resolve()
    pointed = read_home_pointer()
    return pointed if pointed is not None else default_home()
# END GENERATED HOME LOCATION


# BEGIN GENERATED HOME RENAME
LIFECYCLE_LOCK_NAME = "lifecycle.lock"

LIFECYCLE_LOCK_BYTE = 1 << 29

RENAME_NOTE_NAME = 'home-rename.json'

RENAME_NOTE_VERSION = 1

RENAME_NOTE_MAX_BYTES = 65536

RENAME_LOCK_WAIT_SECONDS = 30.0

_RENAME_NOTE_FIELDS = frozenset({'version', 'journal', 'source', 'target', 'source_identity', 'runtimes',
                                 'pointer_sha256', 'sha256'})

def rename_note_path() -> Path:
    """The note sits beside the location record, in the per-user control directory."""
    return home_pointer_path().with_name(RENAME_NOTE_NAME)

def staged_pointer_path(journal: str) -> Path:
    """The location record a move stages for the launcher, beside the one it replaces."""
    return home_pointer_path().with_name(f'home-rename-{journal}.json')

def rename_note_digest(fields: dict) -> str:
    """SHA-256 over every other field, as canonical JSON."""
    covered = {name: value for name, value in fields.items() if name != 'sha256'}
    body = json.dumps(covered, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(body.encode('utf-8')).hexdigest()

def encode_rename_note(*, journal: str, source: Path, target: Path, source_identity: list[int],
                       runtimes: list[Path], pointer_sha256: str) -> bytes:
    """The exact bytes of the note, for the runtime to publish."""
    fields = {
        'version': RENAME_NOTE_VERSION, 'journal': journal, 'source': str(source), 'target': str(target),
        'source_identity': list(source_identity), 'runtimes': [str(path) for path in runtimes],
        'pointer_sha256': pointer_sha256,
    }
    fields['sha256'] = rename_note_digest(fields)
    return json.dumps(fields, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')

def read_rename_note() -> dict | None:
    """The sealed note, ``None`` when there is none; ``ValueError`` when it cannot be trusted."""
    try:
        with open(rename_note_path(), 'rb') as stream:
            raw = stream.read(RENAME_NOTE_MAX_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(raw) > RENAME_NOTE_MAX_BYTES:
        raise ValueError('the home move note is too large')
    fields = json.loads(raw)
    if (not isinstance(fields, dict) or set(fields) != _RENAME_NOTE_FIELDS
            or fields['version'] != RENAME_NOTE_VERSION or fields['sha256'] != rename_note_digest(fields)
            or not all(isinstance(fields[name], str) for name in ('journal', 'source', 'target', 'pointer_sha256'))
            or not isinstance(fields['runtimes'], list) or not all(isinstance(item, str) for item in fields['runtimes'])
            or not (isinstance(fields['source_identity'], list) and len(fields['source_identity']) == 2
                    and all(type(item) is int for item in fields['source_identity']))):
        raise ValueError('the home move note is damaged')
    return fields

@contextlib.contextmanager
def held_lifecycle_lock(wait: float = RENAME_LOCK_WAIT_SECONDS):
    """Hold the lock maintenance recovery takes, so no recovery runs while the home is renamed.

    Only the Windows launcher, which waits for the runtime, renames on its own, and there that
    lock is one byte of ``lifecycle.lock`` beside the location record. Raises ``TimeoutError``
    when another lifecycle operation keeps it past ``wait`` seconds.
    """
    import msvcrt

    fd = os.open(home_pointer_path().with_name(LIFECYCLE_LOCK_NAME), os.O_RDWR | os.O_CREAT | os.O_BINARY, 0o600)
    try:
        deadline = time.monotonic() + wait
        while True:
            os.lseek(fd, LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('another Daecore operation holds the lifecycle lock') from None
                time.sleep(0.1)
        try:
            yield
        finally:
            os.lseek(fd, LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)

def finish_interrupted_rename(home: Path) -> Path:
    """The home to use when a move stopped between renaming the folder and recording it.

    Runs only when the recorded home is missing, so it costs nothing on a normal start. When a
    note says this folder was being renamed, the folder at the new name is the one the move
    prepared, and the record still names the old name, it puts the move's staged record in place,
    which commits the move; recovery then finishes it at the new name. Otherwise ``home`` is
    returned as it was.
    """
    if file_probe.path_exists(home, follow_symlinks=False):
        return home
    try:
        note = read_rename_note()
        if note is None or Path(note['source']) != home or read_home_pointer() != home:
            return home
        target = Path(note['target'])
        info = os.lstat(target)
        if ([info.st_dev, info.st_ino] != note['source_identity'] or file_probe.path_is_symlink(target)
                or not file_probe.path_is_dir(target, follow_symlinks=False)):
            return home
        staged = staged_pointer_path(note['journal'])
        try:
            with open(staged, 'rb') as stream:
                matches = hashlib.sha256(stream.read()).hexdigest() == note['pointer_sha256']
            if matches:
                os.replace(staged, home_pointer_path())
        except FileNotFoundError:
            pass  # Another program starting at the same moment put it in place first.
        return target if read_home_pointer() == target else home
    except (OSError, ValueError):
        return home

def rename_by_note(note: dict) -> str | None:
    """Rename the home as ``note`` says and put the staged location record in place.

    Returns ``None`` once the move is recorded, or why nothing changed. All of these must hold
    first: the recorded location still names the folder being moved, that folder is the one the
    move prepared, nothing exists at the new name, the staged record is the one the note names,
    and no program runs from the home's runtimes, which the exclusive holds prove and keep so
    while the folder is renamed. A record that cannot be put in place renames the folder back.
    """
    source, target = Path(note['source']), Path(note['target'])
    if read_home_pointer() != source:
        return 'the recorded location no longer names the folder being moved'
    try:
        info = os.lstat(source)
    except FileNotFoundError:
        return f'{source} is gone'
    if ([info.st_dev, info.st_ino] != note['source_identity'] or file_probe.path_is_symlink(source)
            or not file_probe.path_is_dir(source, follow_symlinks=False)):
        return f'{source} is not the folder the move prepared'
    if file_probe.path_exists(target, follow_symlinks=False):
        return f'{target} already exists'
    staged = staged_pointer_path(note['journal'])
    try:
        with open(staged, 'rb') as stream:
            if hashlib.sha256(stream.read()).hexdigest() != note['pointer_sha256']:
                return 'the staged location record is not the one the move wrote'
        with contextlib.ExitStack() as held:
            for runtime in note['runtimes']:
                try:
                    held.enter_context(RuntimeUsePin(Path(runtime), exclusive=True, home=source))
                except OSError as exc:
                    return f'a program is running from {runtime} ({exc.strerror or exc})'
            os.rename(source, target)
    except OSError as exc:
        return f'{source} could not be renamed ({exc.strerror or exc})'
    try:
        os.replace(staged, home_pointer_path())
    except OSError as exc:
        os.rename(target, source)  # Unrecorded, so undone; a failure here is left to the interrupted-move check.
        return f'the new location could not be recorded ({exc.strerror or exc}); the folder was renamed back'
    return None
# END GENERATED HOME RENAME


# BEGIN GENERATED RUNTIME SELECTION
def exception_reason(exc: BaseException) -> str:
    """An exception's own words for a note or problem, never its class name:
    the system's text for an OS error, else the message."""
    return (getattr(exc, 'strerror', None) or ' '.join(str(exc).split())
            or 'no further detail was reported')

def read_runtime_pointer(link: Path, *, max_bytes: int | None = None) -> Path | None:
    """Read ``runtime/current``: a symlink (POSIX) or a UTF-8 text marker (Windows).

    A broken symlink still yields its dead target so a caller can classify the
    install as broken rather than absent. An empty marker, a directory, or an
    unreadable file is ``None``. Relative symlinks are relative to the pointer's
    parent; text markers must contain an absolute path.
    """
    try:
        if file_probe.path_is_symlink(link):
            value = os.readlink(link)
            if max_bytes is not None and len(value.encode('utf-8')) > max_bytes:
                return None
            target = Path(value)
            return target if target.is_absolute() else link.parent / target
        if file_probe.path_is_file(link):
            if max_bytes is None:
                text = link.read_text(encoding="utf-8").strip()
            else:
                with link.open('rb') as handle:
                    raw = handle.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    return None
                text = raw.decode('utf-8').strip()
            target = Path(text) if text else None
            return target if target is not None and target.is_absolute() else None
    except (OSError, ValueError):
        return None
    return None


def installed_sites(root: Path) -> list[Path]:
    """Venv layouts, without hiding an unreadable directory as an empty one."""
    sites = [root / "Lib" / "site-packages"]
    for base in ("lib", "lib64"):
        try:
            children = list((root / base).iterdir())
        except FileNotFoundError:
            continue
        sites.extend(
            path / "site-packages" for path in sorted(children)
            if path.name.startswith("python") and file_probe.path_is_dir(path)
        )
    return sites


def installed_package_root(runtime_root: Path) -> Path | None:
    """The one installed ``daecore`` package tree under a runtime, found without
    trusting distribution metadata."""
    try:
        root = Path(runtime_root).expanduser().resolve()
        sites = list(dict.fromkeys(
            site.resolve() for site in installed_sites(root)
            if file_probe.path_is_file(site / "daecore" / "__init__.py")
        ))
        if len(sites) != 1:
            return None
        package = (sites[0] / "daecore").resolve()
        return package if package.is_relative_to(root) else None
    except (OSError, ValueError, RuntimeError):
        return None


def installed_distribution_evidence(runtime_root: Path) -> tuple[Path, str, str] | None:
    """``(package_root, version, RECORD)`` for the single complete Daecore
    distribution under a runtime, or ``None``."""
    package_root = installed_package_root(runtime_root)
    if package_root is None:
        return None
    try:
        dist_dirs = [
            path for path in package_root.parent.iterdir()
            if path.name.startswith("daecore-") and path.name.endswith(".dist-info") and file_probe.path_is_dir(path)
        ]
        if len(dist_dirs) != 1 or not dist_dirs[0].resolve().is_relative_to(runtime_root.resolve()):
            return None
        metadata_text = (dist_dirs[0] / "METADATA").read_text(encoding="utf-8")
        record = (dist_dirs[0] / "RECORD").read_text(encoding="utf-8")
    except (OSError, ValueError, RuntimeError):
        return None
    version = next(
        (
            line.partition(":")[2].strip()
            for line in metadata_text.splitlines()
            if line.lower().startswith("version:")
        ),
        "",
    )
    if not version:
        return None
    return package_root, version, record


def venv_base_python(runtime_root: Path) -> Path | None:
    """Read the venv's base interpreter without executing a redirector."""
    try:
        entries = dict(
            (key.strip().lower(), value.strip())
            for line in (runtime_root / 'pyvenv.cfg').read_text(encoding='utf-8').splitlines()
            for key, sep, value in (line.partition('='),) if sep
        )
        home = Path(entries.get('home', ''))
        if not home.is_absolute():
            return None
        version = entries.get('version_info') or entries.get('version', '')
        parts = version.split('.')
        versioned = (f'python{parts[0]}.{parts[1]}',) if len(parts) >= 2 and all(part.isdigit() for part in parts[:2]) else ()
        names = ('python.exe',) if os.name == 'nt' else (*versioned, 'python', 'python3')
        for name in names:
            candidate = home / name
            if file_probe.path_is_file(candidate):
                base = candidate.resolve()
                if not file_probe.path_exists(base.parent / 'pyvenv.cfg') and not file_probe.path_exists(base.parent.parent / 'pyvenv.cfg'):
                    return base
    except (OSError, ValueError, RuntimeError, UnicodeError):
        pass
    return None


def runtime_target_problem(target: Path, runtime_root: Path) -> str | None:
    """The structural launch predicate; None means an intact, anchored runtime.

    The standalone entry and relay embed this same source; checking a target
    never imports or executes its package.
    """
    try:
        if not target.is_absolute():
            return "target path is not absolute"
        if target.name.endswith(".gc-tmp"):
            return "target is a retired runtime"
        # Resolve the home, but do not allow a runtime-directory junction to
        # move the authority boundary outside it.
        root = runtime_root.parent.resolve() / runtime_root.name
        resolved = target.resolve()
        if resolved.parent != root or not resolved.name.startswith("daecore-"):
            return "target is not an immediate managed runtime child"
        if resolved.name.endswith(".gc-tmp"):
            return "target is a retired runtime"
        if not file_probe.path_is_dir(resolved):
            return "target directory is missing"
        return _runtime_files_problem(resolved)
    except (OSError, ValueError, RuntimeError) as exc:
        return f"target cannot be inspected ({exception_reason(exc)})"


def _runtime_files_problem(resolved: Path) -> str | None:
    binaries = (
        ("Scripts/python.exe", "Scripts/daecore.exe", "Scripts/daecore-mcp.exe")
        if os.name == "nt" else ("bin/python", "bin/daecore", "bin/daecore-mcp")
    )
    missing = [name for name in binaries if not file_probe.path_is_file(resolved / name)]
    if missing:
        return "missing " + ", ".join(missing)
    if venv_base_python(resolved) is None:
        return "pyvenv.cfg does not name an available base interpreter"
    evidence = installed_distribution_evidence(resolved)
    if evidence is None:
        return "installed package or unique versioned distribution metadata is unavailable"
    if not evidence[2].strip():
        return "distribution RECORD is empty"
    return None


def _names_runtime_entry(target: Path, runtime_root: Path) -> bool:
    """Whether a recorded update target is an entry of this home's runtime directory.

    A relative or uninspectable path counts as one, so damaged evidence is
    never read as a fresh install.
    """
    try:
        if not target.is_absolute():
            return True
        # Evidence is what the receipt names, even when that entry is now
        # an escaping link. Launch validity is a separate resolved-path check.
        if target.parent == runtime_root:
            return True
        root = runtime_root.parent.resolve() / runtime_root.name
        return target.parent.resolve() == root or target.resolve().parent == root
    except (OSError, ValueError, RuntimeError):
        return True


class DaemonRuntimeError(RuntimeError):
    """A managed installation cannot safely select its serving runtime."""


class RuntimeSelection:
    """One observation: a managed target, a fresh install, or a refusal."""

    def __init__(self, target: Path | None, managed: bool, problems: tuple[str, ...] = ()):
        self.target = target
        self.managed = managed
        self.problems = problems

    def require_target(self) -> Path | None:
        """Return the serving target, or None only for an unmanaged install."""
        if self.target is None and self.managed:
            raise DaemonRuntimeError(
                self.refusal() + ". To repair, restore access to any unreadable managed state, "
                "then run `daecore update`."
            )
        return self.target

    def refusal(self) -> str:
        return "No intact managed runtime is available: " + "; ".join(self.problems)


def select_runtime(home: Path, *, skip_current: bool = False) -> RuntimeSelection:
    """Select current, the committed update target, then newest verified eligible runtime.

    An existing current entry, a named update target, or unreadable managed
    state commits this installation to managed code. With no such evidence,
    stray candidate directories belong to an uncommitted first update and
    cannot displace the seed. Mtime orders the final scan; names break ties
    in ascending order. Custody skips current when looking for its repair.
    """
    return _RuntimeSelector(home).select(skip_current=skip_current)


class _RuntimeSelector:
    """Keep one ordered observation of managed evidence and eligible targets."""

    def __init__(self, home: Path):
        self.home = home
        self.root = home / 'runtime'
        self.current = self.root / 'current'
        self.problems: list[str] = []
        self.managed = False

    def select(self, *, skip_current: bool) -> RuntimeSelection:
        current = self._from_current(skip_current)
        if current is not None:
            return current
        recorded = self._from_receipt()
        if recorded is not None:
            return recorded
        return self._from_fallback()

    def _from_current(self, skip_current: bool) -> RuntimeSelection | None:
        try:
            self.current.lstat()
        except FileNotFoundError:
            self.problems.append("runtime/current: missing")
        except OSError as exc:
            self.managed = True
            self.problems.append(f"runtime/current: unreadable ({exception_reason(exc)})")
        else:
            self.managed = True
            if not skip_current:
                target = read_runtime_pointer(self.current)
                problem = runtime_target_problem(target, self.root) if target is not None else "unreadable or invalid pointer"
                if problem is None:
                    return RuntimeSelection(target.resolve(), True)
                self.problems.append(f"runtime/current: {problem}")
        return None

    def _receipt_target(self) -> Path | None:
        update_target = None
        try:
            payload = json.loads((self.home / "update-state.json").read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("not a JSON object")
            raw = payload.get("runtime_target")
            if raw is not None and not isinstance(raw, str):
                raise ValueError("runtime_target is not a path")
            # Every installation's release check records the interpreter it runs
            # from here, managed or not. Only an entry of this home's runtime
            # directory commits the installation to managed code.
            if raw and raw.strip() and _names_runtime_entry(Path(raw), self.root):
                update_target = Path(raw)
                self.managed = True
        except FileNotFoundError:
            # A dangling receipt link is damaged evidence, not a fresh install.
            try:
                (self.home / "update-state.json").lstat()
            except FileNotFoundError:
                self.problems.append("update-state.json: missing")
            except OSError as exc:
                self.managed = True
                self.problems.append(f"update-state.json: unreadable ({exception_reason(exc)})")
            else:
                self.managed = True
                self.problems.append("update-state.json: broken link")
        except (OSError, ValueError) as exc:
            self.managed = True
            self.problems.append(f"update-state.json: unreadable or malformed ({exception_reason(exc)})")
        return update_target

    def _from_receipt(self) -> RuntimeSelection | None:
        update_target = self._receipt_target()
        if update_target is not None:
            problem = runtime_target_problem(update_target, self.root) or runtime_fallback_problem(update_target)
            if problem is None:
                return RuntimeSelection(update_target.resolve(), True)
            self.problems.append(f"update-state.json runtime_target: {problem}")
        return None

    def _ordered_targets(self, entries):
        candidates = []
        for path in entries:
            try:
                candidates.append((-path.lstat().st_mtime_ns, path.name, path))
            except OSError as exc:
                self.problems.append(f"runtime/{path.name}: unreadable ({exception_reason(exc)})")
        return sorted(candidates)

    def _from_fallback(self) -> RuntimeSelection:
        try:
            entries = [path for path in self.root.iterdir() if path.name.startswith("daecore-")]
        except FileNotFoundError:
            entries = []
            try:
                self.root.lstat()
            except FileNotFoundError:
                pass
            except OSError:
                self.managed = True
            else:
                self.managed = True
        except OSError as exc:
            self.managed = True
            self.problems.append(f"runtime/daecore-*: directory unreadable ({exception_reason(exc)})")
            return RuntimeSelection(None, self.managed, tuple(self.problems))
        if not self.managed:
            return RuntimeSelection(None, False)
        for _mtime, _name, target in self._ordered_targets(entries):
            problem = runtime_target_problem(target, self.root) or runtime_fallback_problem(target)
            if problem is None:
                return RuntimeSelection(target.resolve(), True)
            self.problems.append(f"runtime/{target.name}: {problem}")
        self.problems.append("runtime/daecore-*: no verified eligible candidate")
        return RuntimeSelection(None, True, tuple(self.problems))
# END GENERATED RUNTIME SELECTION


def managed_python_root() -> Path:
    """The private folder holding managed Pythons, outside any home and off PATH.

    Moving the home leaves the relay and its startup interpreter in place.
    An ordinary ``uv python uninstall`` does not look here.
    """
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA')
        return (Path(base) if base else Path.home() / 'AppData' / 'Local') / 'Daecore' / 'python'
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Application Support' / 'Daecore' / 'python'
    base = os.environ.get('XDG_DATA_HOME')
    return (Path(base) if base else Path.home() / '.local' / 'share') / 'daecore' / 'python'


def remove_managed_python(ran_on: Path | None) -> str | None:
    """After a purge, remove the managed Pythons if the runtime it removed ran on them.

    They belong to the one installation a user account has, so a runtime that ran on
    another Python, such as a source checkout's, leaves them alone. The relay folder beside
    them belongs to that same installation and goes with them. A purge calls this from
    outside them on Windows, where a running interpreter cannot be deleted. They are moved
    aside before they are deleted: deleted in place, a Python some program still ran would
    keep only the files that program held, which uv neither starts nor installs over. Moved,
    the place is empty for the next install. Returns what stayed, for the purge to report.
    """
    import time

    root = managed_python_root()
    try:
        if ran_on is None or root.resolve() not in Path(ran_on).resolve().parents:
            return None
    except (OSError, RuntimeError):
        return None
    # A running Windows relay can keep both the executable and manifest
    # open. Retire the whole folder first so the next setup never discovers
    # a partially deleted copy at its permanent command.
    blocked = None
    for folder in (root, root.with_name('relay')):
        try:
            os.replace(folder, folder.with_name(f'{folder.name}-removing-{time.time_ns()}'))
        except FileNotFoundError:
            pass  # An earlier purge may have moved it already.
        except OSError as exc:
            # Windows can refuse even a directory rename while a session
            # holds the manifest. Leave the complete set for verification
            # at the next install, and still sweep any successful move.
            blocked = f'{folder} remains: {exception_reason(exc)}'
            break
    left = sweep_retired_programs(root)
    if blocked:
        return ', '.join([blocked, *left])
    return f'files a program still uses remain in {", ".join(left)}' if left else None


def sweep_retired_programs(root: Path) -> list[str]:
    """Collect only private Python and relay folders moved aside by this installer."""
    import shutil

    if not file_probe.path_is_dir(root.parent):
        return []
    left = []
    for aside in root.parent.iterdir():
        role, _, stamp = aside.name.partition('-removing-')
        if role not in {root.name, 'relay'} or not stamp.isascii() or not stamp.isdecimal():
            continue
        try:
            info = aside.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(info.st_mode) and not getattr(info, 'st_reparse_tag', 0):
            shutil.rmtree(aside, ignore_errors=True)
        if file_probe.path_exists(aside, follow_symlinks=False):
            left.append(str(aside))
    return left


def forget_home_location(home: Path) -> None:
    """After a purge removed ``home``, remove the record that names it.

    A later setup then starts at the default folder. Until the home is gone the record stays, so
    a purge that could not finish is found again by the next ``daecore uninstall``. A record
    naming another folder belongs to another installation and stays.
    """
    try:
        recorded = read_home_pointer()
        if recorded is not None and os.path.normcase(os.path.abspath(recorded)) == os.path.normcase(
                os.path.abspath(home)):
            home_pointer_path().unlink()
    except (OSError, RuntimeError):
        # A record left behind only makes the next setup offer the folder it names.
        pass


class _RuntimeRemoval:
    """The program files a finished uninstall left, removed step by step. ``left`` is the folder that still has to go.

    The exclusive pin proves that nothing still runs from that runtime and keeps
    new processes out; the move alone proves nothing, because Windows moves a
    folder with a program running from it. The move then takes the pointer and
    every runtime together, once: a runtime in use stays whole and working, and
    one rebuilt after the move is never touched.
    """

    def __init__(self, home: Path, target: Path, *, purge: bool) -> None:
        self.home, self.target, self.purge = home, target, purge
        # Read while the runtime is still here: a purge removes the managed Pythons only if it ran on them.
        self._ran_on = venv_base_python(target) if purge else None
        self.root = self.left = home / "runtime"
        self._aside = home / f".runtime-removing-{os.getpid()}"
        #: What a purge left outside the home, where the purge itself has finished.
        self.outside = None

    def run(self) -> str | None:
        """Remove everything, trying again until the wait is over. Returns what kept ``left`` in place."""
        deadline = time.monotonic() + RUNTIME_REMOVAL_WAIT_SECONDS
        while True:
            try:
                self._advance()
                return None
            except OSError as exc:
                problem = exception_reason(exc)
            if time.monotonic() >= deadline:
                return problem
            time.sleep(0.1)

    def _advance(self) -> None:
        if self.left == self.root:
            self._move_aside()
            self.left = self._aside
        if self.left == self._aside:
            self._delete()
            self.left = self.home
        if self.purge:
            with contextlib.suppress(FileNotFoundError):
                os.rmdir(self.home)
            forget_home_location(self.home)
            self.outside = remove_managed_python(self._ran_on)

    def _move_aside(self) -> None:
        with contextlib.ExitStack() as held:
            pin = None
            if runtime_use_record(self.target) is not None:
                pin = held.enter_context(RuntimeUsePin(self.target, exclusive=True, home=self.home))
            with contextlib.suppress(FileNotFoundError):
                os.replace(self.root, self._aside)
                if pin is not None:
                    pin.retire_gate(self._aside / self.target.name)

    def _delete(self) -> None:
        import shutil

        def clear_read_only(function, path, exc):
            if function not in (os.unlink, os.rmdir):
                raise exc
            os.chmod(path, stat.S_IWRITE)
            function(path)

        text = os.path.abspath(self._aside)
        # Retired runtimes can exceed the ordinary Windows path limit.
        extended = text if text.startswith("\\\\") else "\\\\?\\" + text
        # A file going during the walk raises this too, so only the check below says it finished.
        with contextlib.suppress(FileNotFoundError):
            shutil.rmtree(extended, onexc=clear_read_only)
        if file_probe.path_exists(self._aside, follow_symlinks=False):
            raise OSError("its files kept changing")


def remove_uninstalled_runtime(home: Path, target: Path, *, purge: bool) -> int:
    """Finish an uninstall by removing the runtime it ran from, and name what stays.

    Windows refuses to delete a program while it runs, so the uninstall leaves
    ``runtime/`` to this launcher, which runs from outside it and outlives it.
    """
    removal = _RuntimeRemoval(home, target, purge=purge)
    with Loader(_DELETING):
        problem = removal.run()
    if problem is not None:
        _tell('fail', "Daecore's folder remains" if removal.left == home else _FILES_REMAIN, f'{removal.left}: {problem}',
              fix='close any program using it, then run `daecore uninstall` again' if removal.left == removal.root
              else 'delete it once nothing is using it')
        return 1
    if removal.outside:
        _tell('warn', 'Private installation files remain', f'{removal.outside}; delete it once nothing is using it')
    return 0


# How long the removal of the `daecore` command waits for other Daecore commands to finish.
COMMAND_REMOVAL_WAIT_SECONDS = 30.0

# Runs on the tool environment's base Python, outside every file it waits for. It holds the
# launcher that started it before saying so, so it waits for that launcher and no later process
# with the same number. Then it waits until no process runs the tool's programs: the installer's
# removal would otherwise stop part-way and leave a broken command, so a program still running
# after the wait keeps the whole command.
_COMMAND_REMOVAL = r'''
import ctypes, json, subprocess, sys, time
from ctypes import wintypes
kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
launcher = kernel32.OpenProcess(0x00100000, False, int(sys.argv[1]))
if not launcher:
    sys.exit(1)
print('waiting', flush=True)
sys.stdout.close()
kernel32.WaitForSingleObject(launcher, 0xFFFFFFFF)
plan = json.loads(sys.argv[2])
def free(path):
    try:
        with open(path, 'r+b'):
            return True
    except FileNotFoundError:
        return True
    except OSError:
        return False
deadline = time.monotonic() + plan['wait']
while not all(free(path) for path in plan['programs']):
    if time.monotonic() >= deadline:
        sys.exit(1)
    time.sleep(0.1)
subprocess.run(plan['command'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW, timeout=600)
'''


def command_removal(seed: Path | None) -> list[str] | None:
    """The installer's removal of this command, or ``None`` when this launcher cannot start it.

    Only a Windows launcher outlives the uninstall it waits for, and only a uv or pipx tool
    environment names an installer to ask. That installer must come from outside the
    environment it removes, which a running copy would hold, and the waiter needs a base
    Python outside it too.
    """
    if os.name != 'nt' or seed is None or venv_base_python(seed) is None:
        return None
    manager = seed_manager(seed)
    found = _installer_on_path(manager) if manager is not None else None
    if found is None or Path(found).resolve().is_relative_to(seed.resolve()):
        return None
    return [found, 'tool', 'uninstall', 'daecore'] if manager == 'uv' else [found, 'uninstall', 'daecore']


def _installer_on_path(name: str) -> str | None:
    """The installer's program in an absolute PATH folder. Windows would search the current
    folder first, where any file could stand in for the installer, so it and relative
    entries are skipped, as ``daecore.relay_support.spawn_broker.find_executable`` does."""
    for directory in os.environ.get('PATH', '').split(os.pathsep):
        if directory and os.path.isabs(directory):
            candidate = Path(directory) / f'{name}.exe'
            if file_probe.path_is_file(candidate):
                return str(candidate)
    return None


def remove_command_after_exit(seed: Path, command: list[str]) -> bool:
    """Have the installer remove this command once this launcher has exited.

    Windows refuses to delete a running program, and this launcher runs from the tool
    environment the removal deletes, so a waiter on that environment's base Python runs the
    removal afterwards. True once the waiter holds this process; what it does after that,
    nothing reports.
    """
    entry = Path(sys.argv[0]).absolute().parent
    try:
        # A folder that cannot be listed could hide a running program, so it keeps the command.
        scripts = [str(seed / 'Scripts' / name) for name in os.listdir(seed / 'Scripts') if name.lower().endswith('.exe')]
    except OSError:
        return False
    programs = [*scripts, *(str(entry / name) for name in ('daecore.exe', 'daecore-mcp.exe'))]
    plan = json.dumps({'programs': programs, 'command': command, 'wait': COMMAND_REMOVAL_WAIT_SECONDS})
    try:
        waiter = subprocess.Popen(
            [str(venv_base_python(seed)), '-I', '-c', _COMMAND_REMOVAL, str(os.getpid()), plan],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    except OSError:
        return False
    with waiter.stdout:
        return waiter.stdout.readline().strip() == b'waiting'


#: What each exit status of a finished uninstall asks: whether to remove the emptied home too, and
#: whether to close its screen. An uninstall that closed its own sends one of the first two.
UNINSTALL_STATUSES = {
    REMOVE_RUNTIME_EXIT: (False, False), REMOVE_HOME_EXIT: (True, False),
    END_UNINSTALL_EXIT: (False, True), END_PURGE_EXIT: (True, True),
}
_DELETING = 'Deleting the program files'
_FILES_REMAIN = 'Program files remain'


def finish_uninstall(status: int, home: Path, target: Path | None, *, seed: Path | None, removal: list[str] | None,
                     started: float) -> int:
    """Remove what a finished uninstall left, then the `daecore` command, and close its screen if it asks for that.

    The command goes last: a removal that failed keeps it for the retry.
    """
    purge, ends = UNINSTALL_STATUSES[status]
    _write_utf8()
    try:
        if target is None:
            _tell('fail', _FILES_REMAIN, 'the release that finished the uninstall did not say where they are',
                  fix='daecore uninstall')
            code = 1
        else:
            code = remove_uninstalled_runtime(home, target, purge=purge)
    except KeyboardInterrupt:
        Loader(_DELETING, started=started).cancelled(f"some of Daecore's program files may remain in {home}")
        return 130
    if code == 0 and removal is not None:
        _hand_over_command(seed, removal, tell=ends)
    if ends:
        _put(sys.stdout, uninstall_verdict(code == 0, purge=purge, seconds=time.time() - started, stream=sys.stdout))
    return code


def _hand_over_command(seed: Path | None, removal: list[str], *, tell: bool) -> None:
    """Have the installer remove the `daecore` command. ``tell`` says so when the uninstall did not."""
    if not remove_command_after_exit(seed, removal):
        _tell('warn', 'Daecore command remains', fix=_typed(removal))
    elif tell:
        _put(sys.stdout, command_row(removal, sys.stdout))


def _typed(removal: list[str]) -> str:
    return ' '.join([Path(removal[0]).stem, *removal[1:]])


def command_row(removal: list[str], stream) -> str:
    return result_row('info', 'Daecore command',
                      f'removed once this command exits; if it stays, run `{_typed(removal)}`', stream=stream)


def uninstall_verdict(removed: bool, *, purge: bool, seconds: float, stream) -> str:
    """The last lines of an uninstall, as the terminal package closes a command."""
    if removed:
        mark, code, words = ('✓', '+'), '32', 'Removed from this device'
        detail = 'Daecore home and memory removed' if purge else 'Only your encrypted memory remains in this folder'
    else:
        mark, code, words = ('✗', 'x'), '1;31', 'Uninstall did not finish'
        detail = 'Everything else was removed' + ('' if purge else '; your encrypted memory is still in this folder')
    head = (_styled(_glyph(mark, stream), code, stream) + ' ' + _styled(words, code, stream)
            + _styled(f' {_glyph(_DOT, stream)} {_fmt_secs(max(0.0, seconds))}', '2', stream))
    lines = _wrapped(detail, _row_width(stream) - 2) if _isatty(stream) else [detail]
    return '\n'.join(['', head, *('  ' + _styled(line, '2', stream) for line in lines)]) + '\n'


def _put(stream, text: str) -> None:
    try:
        stream.write(text)
        stream.flush()
    except (OSError, ValueError, UnicodeError):
        pass


def _tell(kind: str, text: str, detail: str | None = None, *, fix: str | None = None) -> None:
    """One row about a problem, on the error output."""
    _put(sys.stderr, result_row(kind, text, detail, stream=sys.stderr, fix=fix))


def _write_utf8() -> None:
    """Write as the runtime does: it wrote the first part of this output in UTF-8, on a pipe too."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, OSError, ValueError):
            stream.reconfigure(encoding='utf-8', errors='replace')


_HELP = frozenset({'-h', '--help'})
_UPDATE_IN_RUNTIME = frozenset({'--models'})
_SETUP_IN_RUNTIME = frozenset({'--check', '--guide', '--refresh-templates', '--accelerator'})
#: The one sentence every surface says before setup: this launcher, status, doctor and memory health.
NOT_SET_UP = 'Daecore is not set up yet'
_UNINSTALL_JOURNAL = 'uninstall-transaction.json'
#: In a handover's staging folder: the runtime a release built to finish an uninstall, for the launcher to remove.
UNINSTALL_RUNTIME_NAME = 'uninstall-runtime'
_HANDOVER_SCHEMA = 1


def _verb(args: list[str]) -> str | None:
    return next((arg for arg in args if not arg.startswith('-')), None)


def _names_option(args: list[str], names: frozenset[str]) -> bool:
    return any(arg.split('=', 1)[0] in names for arg in args)


def _source_tree(args: list[str]) -> str | None:
    """The folder ``--source`` names: the current one without a value, and ``None`` without the option."""
    for index, arg in enumerate(args):
        name, separator, value = arg.partition('=')
        if name == '--source':
            following = args[index + 1] if index + 1 < len(args) else '-'
            return value if separator else '' if following.startswith('-') else following
    return None


def own_version() -> str | None:
    try:
        return metadata.version('daecore')
    except metadata.PackageNotFoundError:
        return None


def uninstall_unfinished(home: Path) -> bool:
    """Whether an uninstall began here and its journal does not say it finished."""
    try:
        journal = _runtime_control_lifecycle_state_dir(home) / _UNINSTALL_JOURNAL
    except (OSError, ValueError):
        return False
    if not file_probe.path_exists(journal):
        return False
    try:
        return json.loads(journal.read_text(encoding='utf-8')).get('phase') != 'complete'
    except (OSError, ValueError, AttributeError):
        # A journal that stands but cannot be read is not a finished uninstall.
        return True


def handover_route(command: str, args: list[str], selection: RuntimeSelection,
                   home: Path | None = None) -> tuple[str, dict] | None:
    """The mode and artifact a command needs staged, or ``None`` to run it in the runtime."""
    if command != 'daecore' or _names_option(args, _HELP):
        return None
    verb = _verb(args)
    if (verb == 'uninstall' and selection.target is None and home is not None
            and uninstall_unfinished(home)):
        # Only a runtime can finish it, so the newest release brings one and runs the uninstall again.
        return 'repair', {'kind': 'index', 'version': None}
    if verb == 'update' and not _names_option(args, _UPDATE_IN_RUNTIME):
        tree = _source_tree(args)
        if tree is not None:
            return 'update', {'kind': 'source', 'tree': str(Path(tree).resolve())}
        return 'update' if selection.target is not None else 'repair', {'kind': 'index', 'version': None}
    if (verb == 'setup' and selection.target is None and not selection.managed
            and not _names_option(args, _SETUP_IN_RUNTIME)):
        return 'provision', {'kind': 'index', 'version': own_version()}
    return None


class Loader:
    """The loader beside work the launcher waits on, gone when the install code takes over.

    It draws as ``daecore.term`` does: nothing for the command's first second, then the
    logo's diamond and the work's time on a colour UTF-8 terminal, or one line on a terminal
    without animation, and nothing on a pipe. tests/term/test_install_screen.py keeps these
    values equal to the terminal package's. Drawing never fails the command.
    """

    DELAY = 1.0
    FRAME_SECONDS = 0.15
    FRAMES = ('⠐⠔', '⠐⠅', '⠐⠑', '⠀⠕')

    def __init__(self, label: str, *, stream=None, started: float | None = None) -> None:
        self.label = label
        self.stream = sys.stdout if stream is None else stream
        self.started = time.time() if started is None else started
        tty = _isatty(self.stream)
        self.live = tty and _color(self.stream) and _unicode(self.stream)
        self.plain_tty = tty and not self.live
        self.written = False
        self._drawn = False
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None

    def __enter__(self) -> Loader:
        if self.live or self.plain_tty:
            if self.live:
                _enable_windows_vt()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_error) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        with self._lock:
            if self._drawn:
                self._write('\r\x1b[K')
                self._drawn = False

    def state(self) -> dict:
        """What the install code needs to continue this screen: when the command began, and
        which line a terminal without animation already shows."""
        return {'started': self.started, 'label': self.label, 'written': self.written}

    def _write(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError, UnicodeError):
            pass

    def _row(self, now: float) -> str:
        """The row as the terminal package draws a wait: the diamond, the work and its time,
        cut to the terminal's width, since a wrapped row could not be repainted in place."""
        frame = self.FRAMES[int(max(0.0, now - self.started - self.DELAY) / self.FRAME_SECONDS) % len(self.FRAMES)]
        timing = f' · {_fmt_clock(now - self.started)}'
        lead = ' ' * (4 - len(frame) - 1)
        width = _row_width(self.stream)
        if len(lead + frame + ' ' + self.label + '...' + timing) > width:
            return lead + frame + ' ' + (self.label + '...' + timing)[:max(1, width - 4)]
        return lead + _styled(frame, '1', self.stream) + ' ' + self.label + '...' + _styled(timing, '2', self.stream)

    def _run(self) -> None:
        if self._stop.wait(max(0.0, self.started + self.DELAY - time.time())):
            return
        if self.plain_tty:
            with self._lock:
                if not self._stop.is_set():
                    self._write(' ' * 4 + self.label + '...\n')
                    self.written = True
            return
        while True:
            with self._lock:
                if self._stop.is_set():
                    return
                self._write('\r' + self._row(time.time()) + '\x1b[K')
                self._drawn = True
            if self._stop.wait(self.FRAME_SECONDS):
                return

    def cancel_line(self, note: str, stream) -> str:
        """The line every interrupted command ends with: ``‒ Cancelled``, its time, and what survived."""
        mark, dot, dash = ('‒', '·', '—') if _unicode(stream) else ('-', '-', '--')
        return ('\n' + _styled(mark, '33', stream) + ' ' + _styled('Cancelled', '1', stream)
                + _styled(f' {dot} {_fmt_secs(max(0.0, time.time() - self.started))}', '2', stream)
                + ' ' + _styled(f'{dash} ', '2', stream) + _styled(note, '2', stream) + '\n')

    def cancelled(self, note: str) -> None:
        try:
            sys.stderr.write(self.cancel_line(note, sys.stderr))
            sys.stderr.flush()
        except (OSError, ValueError, UnicodeError):
            pass


def _row_width(stream) -> int:
    """The columns a repainted row may use, two short of the terminal's against wrapping."""
    try:
        columns = os.get_terminal_size(stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        columns = 80
    return max(24, columns) - 2


def _isatty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001 - a stream without isatty is not a terminal
        return False


def _color(stream) -> bool:
    if os.environ.get('NO_COLOR'):
        return False
    return os.environ.get('FORCE_COLOR', '').strip().lower() in {'1', 'true', 'yes', 'on'} or _isatty(stream)


def _unicode(stream) -> bool:
    return 'utf' in (getattr(stream, 'encoding', '') or '').lower()


def _styled(text: str, code: str, stream) -> str:
    return f'\x1b[{code}m{text}\x1b[0m' if _color(stream) else text


#: A mark with the plain character that stands for it where the output is not Unicode.
_DOT, _DASH = ('·', '-'), ('—', '--')
_ROW_MARKS = {'fail': (('✗', 'x'), '31'), 'warn': (('▲', '!'), '33'), 'info': (_DOT, '2')}


def _glyph(pair: tuple[str, str], stream) -> str:
    return pair[0] if _unicode(stream) else pair[1]


def _with_commands(text: str, code: str, stream) -> str:
    """``text`` in ``code``, with each backticked command bold and without its backticks on a colour terminal."""
    if '`' not in text or not _color(stream):
        return _styled(text, code, stream) if code else text
    parts = re.split('`([^`]+)`', text)
    return ''.join(_styled(part, '1' if index % 2 else code, stream) if index % 2 or code else part
                   for index, part in enumerate(parts) if part)


def _wrapped(text: str, width: int) -> list[str]:
    """``text`` in rows of at most ``width``, never broken inside a backticked command."""
    import textwrap

    held = re.sub('`[^`]+`', lambda command: command[0].replace(' ', '\0'), text)
    rows = textwrap.wrap(held, max(8, width), break_long_words=False, break_on_hyphens=False)
    return [row.replace('\0', ' ') for row in rows]


def _continued(head: str, reasons: list[str], stream, *, wrap: bool) -> list[str]:
    """A row with its one reason beside it while both fit, or every reason beneath it."""
    if len(reasons) == 1:
        beside = f'{head} ' + _styled(f'{_glyph(_DASH, stream)} ', '2', stream) + _with_commands(reasons[0], '2', stream)
        if not _isatty(stream) or len(re.sub('\x1b\\[[0-9;]*m', '', beside)) <= _row_width(stream):
            return [beside]
    beneath = [row for line in reasons for row in (_wrapped(line, _row_width(stream) - 6) if wrap else [line.rstrip()])]
    return [head, *('      ' + _with_commands(row, '', stream) for row in beneath)]


def _fix_row(fix: str, stream) -> str:
    lone = fix.startswith('daecore ') and '`' not in fix
    return f'    {_styled("fix:", "3", stream)} ' + (_styled(fix, '1', stream) if lone else _with_commands(fix, '', stream))


def result_row(kind: str, text: str, detail: str | None = None, *, stream, fix: str | None = None) -> str:
    """One result as the terminal package draws it: its mark, its words, the reason and the fix."""
    mark, code = _ROW_MARKS[kind]
    head = f'  {_styled(_glyph(mark, stream), code, stream)} {text}'
    rows = _continued(head, [detail], stream, wrap=True) if detail else [head]
    return '\n'.join([*rows, *([_fix_row(fix, stream)] if fix else [])]) + '\n'


def _fmt_secs(seconds: float) -> str:
    if round(seconds, 1) < 10:
        return f'{seconds:.1f}s'
    minutes, rest = divmod(round(seconds), 60)
    return f'{minutes}m {rest:02d}s' if minutes else f'{rest}s'


def _fmt_clock(seconds: float) -> str:
    minutes, rest = divmod(int(max(0.0, seconds)), 60)
    return f'{minutes}m {rest:02d}s' if minutes else f'{rest}s'


def _enable_windows_vt() -> None:
    """Let a Windows console read the escape codes the loader repaints with."""
    if os.name != 'nt':
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        for handle_id in (-11, -12):  # stdout, stderr
            handle = kernel32.GetStdHandle(handle_id)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:  # noqa: BLE001 - colour is cosmetic; the words still print
        pass


def seed_uv() -> str | None:
    beside = Path(sys.executable).parent / ('uv.exe' if os.name == 'nt' else 'uv')
    if file_probe.path_is_file(beside):
        return str(beside)
    import shutil

    return shutil.which('uv')


def stage_release(uv: str, version: str | None, staging: Path) -> str | None:
    """Place a release's files in ``staging``; why it could not, or ``None``.

    uv runs from a private empty folder, so a project's ``uv.toml`` or ``pyproject.toml``
    in the current folder or the folders above it cannot redirect it. User-level uv
    settings and uv's index variables still apply. Without a version this asks for the
    newest stable release; the launcher compares no versions, because that release's
    handover decides whether there is anything to do.

    PyPI's servers can disagree for minutes after a release. A named version is therefore
    looked up first in the page uv already has, which often installed this very command.
    """
    settings = staging / 'settings'
    settings.mkdir()
    (settings / 'uv.toml').write_text('', encoding='utf-8')
    (settings / 'pyproject.toml').write_text(
        '[project]\nname = "daecore-staging"\nversion = "0"\n[tool.uv.workspace]\nmembers = []\n',
        encoding='utf-8',
    )
    ask_again = ('--refresh-package', 'daecore')
    for refresh in (ask_again,) if version is None else ((), ask_again):
        done = subprocess.run(
            [uv, 'pip', 'install', '--python', sys.executable, '--no-deps', '--only-binary', 'daecore',
             '--resolution', 'highest', *refresh, '--target', str(staging / 'release'),
             *(('--prerelease', 'disallow', 'daecore') if version is None else (f'daecore=={version}',))],
            cwd=settings, env=child_environment(), stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding='utf-8', errors='replace', check=False,
            **({'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}),
        )
        if not done.returncode:
            return None
        if unreachable_server(done.stderr) is not None:
            break
    return done.stderr.strip() or f'uv exited {done.returncode}'


def console_handoff_kwargs() -> dict:
    """Keep a child on this console, or on a windowless host's pipes."""
    if os.name != 'nt':
        return {}
    import ctypes

    console_window = ctypes.windll.kernel32.GetConsoleWindow
    console_window.restype = ctypes.c_void_p
    if console_window():
        return {'creationflags': 0}
    # A host without a console still owns MCP pipes. Pass its usable
    # descriptors explicitly; missing streams must never allocate one.
    kwargs = {'creationflags': subprocess.CREATE_NO_WINDOW}
    for name in ('stdin', 'stdout', 'stderr'):
        stream = getattr(sys, name, None)
        try:
            os.fstat(stream.fileno())
        except (AttributeError, OSError, TypeError, ValueError):
            stream = subprocess.DEVNULL
        kwargs[name] = stream
    return kwargs


def _recover_from_kit(home: Path, request: dict, staging: Path, environment: dict) -> int | None:
    """With no way to stage, let an interrupted update finish from its own recovery kit.

    This is the only time the launcher runs recorded code. Anything unreadable here means
    there is no kit to run, and the caller reports why staging failed.
    """
    try:
        pending = json.loads((home / 'runtime-update.json').read_text(encoding='utf-8'))
        kit = home / 'recovery' / 'updates' / str(pending['id']) / 'kit' / 'daecore' / '_handover.py'
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not file_probe.path_is_file(kit):
        return None
    return _run_handover(kit, {**request, 'mode': 'recover'}, staging, environment)


def wait_for_child(command: list[str], **options) -> int:
    """Run a command on this terminal, and return its exit code.

    Ctrl+C reaches the child as well, so the child decides what an interrupt means and this
    waits for it. ``subprocess.run`` would kill the child a moment after the first interrupt.
    """
    with subprocess.Popen(command, **console_handoff_kwargs(), **options) as child:
        while True:
            try:
                return child.wait()
            except KeyboardInterrupt:
                continue


def _run_handover(handover: Path, request: dict, staging: Path, environment: dict) -> int:
    path = staging / 'request.json'
    path.write_text(json.dumps(request), encoding='utf-8')
    return wait_for_child([sys.executable, '-I', str(handover), str(path)], env=environment)


def _handed_over_runtime(staging: Path) -> Path | None:
    """The runtime a staged release built to finish an uninstall, if it said where."""
    try:
        return Path((staging / UNINSTALL_RUNTIME_NAME).read_text(encoding='utf-8'))
    except OSError:
        return None


_REINSTALL = 'reinstall the Daecore command'


def _staging_problem(uv: str | None, mode: str, artifact: dict, staging: Path) -> tuple[str, str | None] | None:
    """Why no release could be staged, with a fix when running the command again is none, or ``None`` once one is."""
    if uv is None:
        return 'uv, which Daecore installs with, is missing', _REINSTALL
    if mode == 'provision' and artifact['version'] is None:
        return 'the Daecore command does not know its own version', _REINSTALL
    try:
        problem = stage_release(uv, artifact['version'], staging)
    except OSError as exc:
        problem = f'uv could not start ({exception_reason(exc)})'
    return None if problem is None else (problem, None)


# The install screen's words for an install that stopped. ``daecore/_handover.py`` owns them, and
# tests/term/test_install_screen.py keeps this copy equal, because the launcher never imports the package.
_SERVER = re.compile(r'https?://(?:[^/\s@]*@)?([^/:\s)`]+)')
_LOST = re.compile(r'error sending request|(?:dns|tcp connect) error|connection (?:refused|reset|closed|timed out)|'
                   r'failed to lookup address|network is unreachable|operation timed out|error reading a body from connection')


def unreachable_server(output: str) -> str | None:
    """The server that a lost connection kept uv from, or ``None`` when something else stopped it.

    Only uv's last error counts: an earlier warning can name a server that answered later.
    """
    error = re.split(r'(?m)^(?:error: |\s*× )', output)[-1]
    if not _LOST.search(error.lower()):
        return None
    return next(iter(_SERVER.findall(error)), 'the package index')


def failure_words(mode: str | None, argv: list[str], reason: str, server: str | None,
                  fix: str | None = None) -> tuple[str, str, str]:
    """An install that stopped, in words: what is missing now, why, and what to do about it."""
    what = 'Daecore' if mode == 'provision' else 'New version'
    again = ' '.join(['daecore', *(f'"{word}"' if ' ' in word else word for word in argv)])
    if server is not None:
        return (f'{what} not downloaded', f'{server} could not be reached',
                f'check the internet connection, then run `{again}`')
    return f'{what} not installed', reason, fix or again


def staging_failure(mode: str, args: list[str], problem: tuple[str, str | None], *, seconds: float, stream) -> str:
    """The rows for a release that could not be fetched, laid out as the install screen writes a problem."""
    reason, fix = problem
    text, reason, fix = failure_words(mode, args, reason, unreachable_server(reason), fix)
    mark, code = _ROW_MARKS['fail']
    head = (f'  {_styled(_glyph(mark, stream), code, stream)} {text}'
            + _styled(f' {_glyph(_DOT, stream)} {_fmt_secs(seconds)}', '2', stream))
    rows = _continued(head, reason.strip().splitlines(), stream, wrap=False)
    return '\n'.join([*rows, _fix_row(fix, stream)]) + '\n'


def hand_over(home: Path, args: list[str], mode: str, artifact: dict) -> int:
    """Stage what ``artifact`` names and give it control; nothing after this is the launcher's.

    When nothing can be staged, a missing or broken uv included, an interrupted update still
    finishes from its own kit, which needs neither once its candidate is there. The loader
    shows while the release downloads; Ctrl-C then ends with the line every command ends with.
    """
    loader = Loader('Checking for updates')
    try:
        return _hand_over(home, args, mode, artifact, loader)
    except KeyboardInterrupt:
        loader.cancelled('nothing changed')
        return 130


def _hand_over(home: Path, args: list[str], mode: str, artifact: dict, loader: Loader) -> int:
    uv = seed_uv()
    environment = child_environment()
    if (seed := _managed_seed_venv(Path(sys.prefix).resolve())) is not None:
        environment[_SEED_ENV_VAR] = str(seed)
    # A release that finishes an uninstall runs it from a runtime Windows cannot delete while it
    # runs, nor the managed Python under it, so this launcher removes both once they exit.
    waiting = os.name == 'nt' and _verb(args) == 'uninstall'
    removal = command_removal(seed) if waiting else None
    if waiting:
        environment['DAECORE_LAUNCHER_WAITING'] = environment[LAUNCHER_ENDS_SCREEN] = '1'
    if removal is not None:
        environment[LAUNCHER_REMOVES_COMMAND] = '1'
    with tempfile.TemporaryDirectory(prefix='daecore-stage-', ignore_cleanup_errors=True) as directory:
        staging = Path(directory)
        request = {
            'schema': _HANDOVER_SCHEMA, 'mode': mode, 'home': str(home), 'launcher_python': sys.executable,
            'python_root': str(managed_python_root()), 'uv': uv, 'staging': str(staging), 'argv': args,
            'artifact': artifact, 'screen': loader.state(),
        }
        if artifact['kind'] == 'source' and uv is not None:
            handover = Path(artifact['tree']) / 'src' / 'daecore' / '_handover.py'
            if not file_probe.path_is_file(handover):
                print(f'daecore: {artifact["tree"]} is not a Daecore source tree', file=sys.stderr)
                return 1
            return _run_handover(handover, request, staging, environment)
        with loader:
            problem = _staging_problem(uv, mode, artifact, staging)
        request['screen'] = loader.state()
        if problem is not None:
            recovered = _recover_from_kit(home, request, staging, environment)
            if recovered is None:
                print(staging_failure(mode, args, problem, seconds=time.time() - loader.started, stream=sys.stderr),
                      end='', file=sys.stderr)
            return 1 if recovered is None else recovered
        code = _run_handover(staging / 'release' / 'daecore' / '_handover.py', request, staging, environment)
        if waiting and code in UNINSTALL_STATUSES:
            return finish_uninstall(code, home, _handed_over_runtime(staging), seed=seed, removal=removal,
                                    started=loader.started)
        return code


def not_set_up_answer(stream, *, guide: bool = False) -> str:
    """The answer before setup, in the row layout Daecore's own screens use, without colour.

    ``guide`` says why ``setup --guide`` cannot answer yet: it shows a connection setup creates.
    """
    mark, dash = ('▲', '—') if _unicode(stream) else ('!', '--')
    if guide:
        return (f'  {mark} {NOT_SET_UP} {dash} the guide shows the connection setup creates\n'
                '    fix: run daecore setup, then daecore setup --guide\n')
    return f'  {mark} {NOT_SET_UP}\n    fix: daecore setup\n'


def answer_without_runtime(command: str, args: list[str], selection: RuntimeSelection) -> int:
    """Answer the few things a launcher with no runtime can."""
    if (command == 'daecore' and _verb(args) in {'status', 'doctor'} and '--json' in args
            and not _names_option(args, _HELP) and '--version' not in args):
        owner = 'update' if selection.managed else 'setup'
        print(json.dumps({'blocker': {
            'reason_code': 'runtime_unavailable' if selection.managed else 'not_set_up',
            'owner': owner, 'action': f'daecore {owner}',
        }, 'detail': selection.refusal() if selection.managed else NOT_SET_UP}))
        return 1
    if selection.managed:
        print(f'{command}: {selection.refusal()}. To repair, run `daecore update`.', file=sys.stderr)
        return 1
    if command == 'daecore' and '--version' in args:
        print(f'daecore {own_version() or "version unknown"}')
        return 0
    if command != 'daecore':
        # An agent host keeps this in its log, where one line reads best.
        print(f'{command}: {NOT_SET_UP}; run daecore setup', file=sys.stderr)
        return 1
    asked = _names_option(args, _HELP)
    stream = sys.stdout if asked else sys.stderr
    guide = not asked and _verb(args) == 'setup' and _names_option(args, frozenset({'--guide'}))
    try:
        stream.write(not_set_up_answer(stream, guide=guide))
        stream.flush()
    except (OSError, ValueError, UnicodeError):
        pass
    return 0 if asked else 1


def runtime_command(command: str, target: Path, args: list[str]) -> list[str]:
    """The command line that runs ``command`` in the selected runtime.

    A retained runtime can have an older stub that trusts raw current and
    redirects straight back to the target we rejected. Enter its installed
    package directly, with isolated imports, after making our one selection.
    These are the same public entry functions used by the console scripts.
    """
    module = "daecore.scripts.mcp_launcher" if command == "daecore-mcp" else "daecore.cli"
    bootstrap = (
        f"import sys; sys.argv[0] = {command!r}; from {module} import main; "
        + ("main()" if command == "daecore-mcp" else "sys.exit(main())")
    )
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return [str(python), "-I", "-c", bootstrap, *args]


def rename_handed_over_home(command: str, environment: dict, *, started: float) -> int:
    """Rename the home as the move's note asks, then start the runtime again to finish and report.

    The runtime ran from inside the home, so it prepared the move and left the note. The run
    started here learns what became of the rename and continues the same screen, timed from
    ``started``. A rename this launcher refuses changed nothing, and that run copies instead.
    """
    try:
        note = read_rename_note()
    except (OSError, ValueError) as exc:
        print(f'daecore: the move cannot continue: its note is unreadable ({exception_reason(exc)}); '
              'run `daecore status`', file=sys.stderr)
        return 1
    if note is None:
        # Only recovery removes the note, and it undoes the move as it does.
        print('daecore: the move was undone before its folder could be renamed; nothing was moved, so run it '
              'again', file=sys.stderr)
        return 1
    try:
        # Under the lock recovery takes, the note is read again: a recovery that ran meanwhile undid the move.
        with Loader("Moving Daecore's folder", stream=sys.stderr if '--json' in sys.argv else None), held_lifecycle_lock():
            current = read_rename_note()
            reason = ('Daecore undid the move before it could be renamed'
                      if current is None or current['journal'] != note['journal'] else rename_by_note(current))
    except (OSError, ValueError, TimeoutError) as exc:
        reason = f'the home could not be renamed ({exception_reason(exc)})'
    selection = select_runtime(finish_interrupted_rename(daecore_home()))
    if selection.target is None:
        return answer_without_runtime(command, sys.argv[1:], selection)
    outcome = json.dumps({'journal': note['journal'], 'renamed': reason is None, 'reason': reason})
    rerun = {**environment, 'DAECORE_RENAME_OUTCOME': outcome, SCREEN_HANDOFF: json.dumps({'started': started})}
    return runtime_run(runtime_command(command, selection.target, sys.argv[1:]), env=rerun,
                       **console_handoff_kwargs()).returncode


def main() -> None:
    """Entry point for both public console scripts, selected by executable name.

    Every managed target receives an isolated handoff with the original
    arguments and console. The handoff enters the package directly, so it does
    not invoke this stub again. Windows waits for the child so Ctrl-C, pipes
    and its exit code keep reaching the invoking terminal. POSIX replaces the
    process image.
    """
    command = "daecore-mcp" if Path(sys.argv[0]).stem.lower() == "daecore-mcp" else "daecore"
    args = sys.argv[1:]
    try:
        # A move that stopped between renaming the home and recording it is finished first, so no
        # command answers "not set up" or makes an empty home at the old name.
        home = finish_interrupted_rename(daecore_home())
        selection = select_runtime(home)
        route = handover_route(command, args, selection, home)
        if route is not None:
            sys.exit(hand_over(home, args, *route))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"daecore: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        # Interrupted before anything was handed over.
        sys.exit(130)
    target = selection.target
    if target is None:
        sys.exit(answer_without_runtime(command, args, selection))

    own_venv = Path(sys.prefix).resolve()
    # Redirect the same logical command. The selected package validates
    # attempts, install journals and update ownership before using them.
    forwarded = {}
    waiting = False
    own_seed, removal = _managed_seed_venv(own_venv), None
    if command == 'daecore':
        forwarded = {name: value for name in (
            'DAECORE_SERVE_HANDOFF', 'DAECORE_SPAWN_OUTCOME', 'DAECORE_INSTALL_TRANSACTION_ID',
            'DAECORE_UPDATE_CONVERGENCE',
        ) if (value := os.environ.get(name)) is not None}
        # Windows waits for the child below. Only a launcher outside the
        # runtimes can remove one, so only that launcher offers to.
        waiting = os.name == 'nt' and not own_venv.is_relative_to((home / 'runtime').resolve())
        if waiting:
            forwarded['DAECORE_LAUNCHER_WAITING'] = '1'
            if _verb(args) == 'relocate':
                # A runtime cannot rename the home it runs from; this launcher, waiting outside it, can.
                forwarded['DAECORE_LAUNCHER_RENAMES'] = '1'
            if _verb(args) == 'uninstall':
                forwarded[LAUNCHER_ENDS_SCREEN] = '1'
                removal = command_removal(own_seed)
            if removal is not None:
                # Once this launcher has removed the runtime, the `daecore` command goes too.
                forwarded[LAUNCHER_REMOVES_COMMAND] = '1'
    env = child_environment(handoff=forwarded)
    if (seed := own_seed) is not None:
        env[_SEED_ENV_VAR] = str(seed)
    elif runtime_target_problem(own_venv, home / 'runtime') is None:
        # An update candidate's wrapper may redirect once more. Preserve its
        # seed hint only for the final package's full provenance check.
        raw_seed = os.environ.get(_SEED_ENV_VAR)
        if raw_seed and (seed := _managed_seed_venv(Path(raw_seed))) is not None:
            env[_SEED_ENV_VAR] = str(seed)
    argv = runtime_command(command, target, sys.argv[1:])

    if os.name == "nt":
        started = time.time()
        try:
            proc = runtime_run(argv, env=env, **console_handoff_kwargs())
            if waiting and proc.returncode in UNINSTALL_STATUSES:
                sys.exit(finish_uninstall(proc.returncode, home, target, seed=own_seed, removal=removal,
                                          started=started))
            if waiting and proc.returncode == RENAME_HOME_EXIT:
                sys.exit(rename_handed_over_home(command, env, started=started))
        except KeyboardInterrupt:
            sys.exit(130)
        sys.exit(proc.returncode)
    else:
        with runtime_child(argv):
            os.execve(argv[0], argv, env)
