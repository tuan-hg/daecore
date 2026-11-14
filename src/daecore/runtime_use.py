"""Runtime admission and retirement, a stdlib leaf shared with launchers.

Each new managed environment enrolls before its first child is launched. A
process holds its pin until OS exit, including shutdown imports. A launcher
also passes a pin into the child: killing the parent cannot expose the gap
before Python's startup hook runs. Unenrolled environments are never claimed
safe to retire.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import stat
import subprocess
import sys
from pathlib import Path


# BEGIN GENERATED RUNTIME CONTROL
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
# END GENERATED RUNTIME CONTROL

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
