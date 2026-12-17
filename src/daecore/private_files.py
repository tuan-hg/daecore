"""Create owned private files without a permissive Windows inheritance window."""
from __future__ import annotations

import errno
import functools
import os
import stat
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore import file_probe

_FILE_READ_ATTRIBUTES = 0x0080


@functools.cache
def _windows_user():
    """The process token's user, which cannot change for this process."""
    import win32api
    import win32security

    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    try:
        return win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    finally:
        token.Close()


class ControlCustodyError(OSError):
    """A control path is linked, or other accounts can change it.

    ``kind`` names the refusal: ``write`` when other accounts can change the
    path, ``owner`` when another account owns it, ``linked`` for a link or
    file where a folder must be, ``ancestor`` when other accounts can
    change a folder above it, and ``unopenable`` when the custody walk
    cannot open it at all. :func:`custody_refusal` words it for people.
    """

    def __init__(self, message: str, path, kind: str, *, directory: bool = True) -> None:
        super().__init__(f'{message}: {path}')
        self.path = str(path)
        self.kind = kind
        self.directory = directory


def custody_refusal(exc: ControlCustodyError) -> tuple[str, str]:
    """A custody refusal in plain words: the problem, naming where it is, and
    the change that clears it, which a screen completes with the command to
    run again."""
    try:
        from daecore.paths import home, models_home

        roots = ((models_home(), "Daecore's model folder"), (home(), "Daecore's home folder"))
    except (OSError, RuntimeError):  # an unresolvable home leaves the place unnamed
        roots = ()
    path = Path(exc.path)
    root, area = next(((root, name) for root, name in roots if root == path or root in path.parents),
                      (path, 'a folder Daecore uses'))
    item = 'folder' if exc.directory else 'file'
    if exc.kind == 'owner':
        return (f'Another account owns {area}' if root == path else f'Another account owns part of {area}',
                f'make your account the owner of that {item}')
    if exc.kind == 'linked':
        return 'Daecore needs a real folder here, not a link or file', 'replace it with a real folder'
    if exc.kind == 'ancestor':
        return (f'Another account can change a folder that holds {area}',
                "remove other accounts' write access to the folders above it")
    if exc.kind == 'unopenable':
        return f'{area[:1].upper()}{area[1:]} cannot be opened', f'give your account access to that {item}'
    return f'Another account can change files in {area}', f"remove other accounts' write access to that {item}"


_POSIX_REFUSALS = {'owner': 'ownership', 'write': 'write access'}


def posix_custody_kind(info: os.stat_result, uid: int, *, private: bool,
                       others_may_write: bool = False) -> str | None:
    """Why a POSIX control path fails custody: another account owns it, or
    other accounts can change it (or, when ``private``, open it).

    ``others_may_write`` accepts other accounts' write access, and nothing else, for a lock
    file another program opens to every account on purpose.
    """
    if info.st_uid != uid:
        return 'owner'
    if info.st_mode & (0o077 if private else 0 if others_may_write else 0o022):
        return 'write'
    return None


def _windows_descriptor(readers, *, directory=False):
    import ntsecuritycon
    import win32security

    user = _windows_user()
    descriptor = win32security.SECURITY_DESCRIPTOR()
    descriptor.SetSecurityDescriptorOwner(user, False)
    dacl = win32security.ACL()
    inherit = (ntsecuritycon.OBJECT_INHERIT_ACE | ntsecuritycon.CONTAINER_INHERIT_ACE) if directory else 0
    for sid in (user, win32security.ConvertStringSidToSid('S-1-5-18'),
                win32security.ConvertStringSidToSid('S-1-5-32-544')):
        dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, inherit, ntsecuritycon.FILE_ALL_ACCESS, sid)
    for reader in readers:
        sid = win32security.ConvertStringSidToSid(reader)
        dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, inherit,
                                  ntsecuritycon.FILE_GENERIC_READ | ntsecuritycon.FILE_GENERIC_EXECUTE, sid)
    descriptor.SetSecurityDescriptorDacl(True, dacl, False)
    descriptor.SetSecurityDescriptorControl(win32security.SE_DACL_PROTECTED, win32security.SE_DACL_PROTECTED)
    return descriptor


def open_private(path: Path, *, mode: int = 0o600, readers=(), read_write: bool = False,
                 share_delete: bool = True) -> int:
    """Exclusively create an empty private regular file; caller owns its fd."""
    if os.name != 'nt':
        return os.open(path, (os.O_RDWR if read_write else os.O_WRONLY) | os.O_CREAT | os.O_EXCL, mode)
    import msvcrt

    import win32con
    import win32file
    import win32security

    try:
        attributes = win32security.SECURITY_ATTRIBUTES()
        attributes.SECURITY_DESCRIPTOR = _windows_descriptor(readers)
        handle = win32file.CreateFile(
            str(path), win32con.GENERIC_WRITE | win32con.READ_CONTROL | (win32con.GENERIC_READ if read_write else 0),
            win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE
            | (win32con.FILE_SHARE_DELETE if share_delete else 0),
            attributes, win32con.CREATE_NEW, win32con.FILE_ATTRIBUTE_NORMAL, None,
        )
        try:
            actual = win32security.GetSecurityInfo(
                handle, win32security.SE_FILE_OBJECT,
                win32security.DACL_SECURITY_INFORMATION | win32security.OWNER_SECURITY_INFORMATION,
            )
            _verify_descriptor(actual, attributes.SECURITY_DESCRIPTOR)
            fd = msvcrt.open_osfhandle(int(handle), (os.O_RDWR if read_write else os.O_WRONLY) | os.O_BINARY)
        except BaseException:
            handle.Close()
            raise
        handle.Detach()
        return fd
    except Exception as exc:
        if getattr(exc, 'winerror', None) in (80, 183):
            raise FileExistsError(str(path)) from exc
        raise OSError(f'could not create a private file: {path}: {exc}') from exc


def write_private(path: Path, payload: bytes) -> None:
    """Exclusively create a private file holding ``payload``, on disk when this returns."""
    fd = open_private(path)
    try:
        handle = os.fdopen(fd, 'wb')
    except BaseException:
        os.close(fd)
        raise
    with handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def create_private_directory(path: Path) -> None:
    """Exclusively create an owned directory with privacy from its first entry."""
    with control_directory(path.parent, trusted=True) as parent:
        if os.name != 'nt':
            os.mkdir(path.name, 0o700, dir_fd=parent)
        else:
            _create_windows_private_directory(path)


def _create_windows_private_directory(path: Path) -> None:
    import win32security

    _create_windows_private_directory_for_sid(path, win32security.ConvertSidToStringSid(_windows_user()))


def _create_windows_private_directory_for_sid(path, user):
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
    # Match _windows_descriptor((), directory=True): this user owns the
    # protected DACL; children inherit full access for user, System and Admins.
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


@contextmanager
def control_directory(path: Path, *, create: bool = False, trusted: bool = False, private: bool = False):
    """Hold a physical directory chain; POSIX callers use the returned dirfd.

    Control paths accept no directory aliases. Windows handles prevent rename
    throughout the caller's operation; POSIX descriptor-relative operations
    retain the selected parent even if a namespace writer moves an ancestor.
    """
    trusted = trusted or private
    path = Path(os.path.abspath(path))
    try:
        with ExitStack() as held:
            if os.name != 'nt':
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                fd = os.open(path.anchor, flags)
                held.callback(os.close, fd)
                for name in path.parts[1:]:
                    if trusted:
                        ancestor = os.fstat(fd)
                        if (ancestor.st_uid not in {0, os.getuid()}
                                or ancestor.st_mode & 0o022 and not ancestor.st_mode & stat.S_ISVTX):
                            raise ControlCustodyError('control directory has an untrusted ancestor', path, 'ancestor')
                    if create:
                        try:
                            os.mkdir(name, 0o700, dir_fd=fd)
                        except FileExistsError:
                            pass
                    try:
                        fd = os.open(name, flags, dir_fd=fd)
                    except OSError as exc:
                        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                            # As on Windows, a linked component is a custody refusal.
                            raise ControlCustodyError('control directory is linked or not a directory', path,
                                                      'linked') from exc
                        raise
                    held.callback(os.close, fd)
                if trusted:
                    kind = posix_custody_kind(os.fstat(fd), os.getuid(), private=private)
                    if kind is not None:
                        raise ControlCustodyError(f'control directory has untrusted {_POSIX_REFUSALS[kind]}', path, kind)
                yield fd
            else:
                import ntsecuritycon
                import win32con
                import win32file

                current = Path(path.anchor)
                for name in (None, *path.parts[1:]):
                    if name is not None:
                        current /= name
                        # Lock and log paths pass through here on every use, so
                        # only a missing directory pays for the parent's ACL read.
                        if create and not file_probe.path_exists(current, follow_symlinks=False):
                            # POSIX creates 0o700. Here benign inherited grants
                            # stay; a directory that would inherit write access
                            # for others is created private, so it never has it.
                            try:
                                if _inherits_others_change(current.parent):
                                    _create_windows_private_directory(current)
                                else:
                                    current.mkdir()
                            except FileExistsError:
                                pass
                    # Attribute-only handles do not enforce sharing restrictions.
                    # Directory read access is needed to deny deletion/rename.
                    handle = win32file.CreateFile(
                        str(current), ntsecuritycon.FILE_LIST_DIRECTORY | ntsecuritycon.FILE_READ_ATTRIBUTES
                        | (win32con.READ_CONTROL if trusted and current == path else 0),
                        win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE, None, win32con.OPEN_EXISTING,
                        win32file.FILE_FLAG_BACKUP_SEMANTICS | win32file.FILE_FLAG_OPEN_REPARSE_POINT, None,
                    )
                    held.callback(handle.Close)
                    info = win32file.GetFileInformationByHandle(handle)
                    if info[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT or not info[0] & win32con.FILE_ATTRIBUTE_DIRECTORY:
                        raise ControlCustodyError('control directory is linked or not a directory', current, 'linked')
                if trusted:
                    _require_windows_control_custody(handle, path, directory=True, private=private)
                yield None
    except Exception as exc:
        if os.name == 'nt':
            import pywintypes

            if isinstance(exc, pywintypes.error):
                if getattr(exc, 'winerror', None) in {2, 3}:
                    raise FileNotFoundError(str(path)) from exc
                raise OSError(f'could not hold control directory: {path}: {exc}') from exc
        raise


def custody_cause(exc: BaseException) -> ControlCustodyError | None:
    """The folder-custody refusal behind ``exc``, when that is what it was."""
    return next((error for error in (exc, exc.__cause__) if isinstance(error, ControlCustodyError)), None)


def control_refusal(path: Path) -> ControlCustodyError | None:
    """Why control writes would refuse this directory, or None when they would not.

    A walk that cannot even open the path (another owner's 0700 home, a denied
    listing) refuses every control write just as a link or a shared grant does;
    its kind is ``unopenable``.
    """
    try:
        with control_directory(path, trusted=True):
            return None
    except ControlCustodyError as exc:
        return exc
    except OSError:
        return ControlCustodyError('control directory cannot be opened', path, 'unopenable')


# macOS can answer an open that may create a file "no such file" while another process creates the same
# name. The folder is held open, so the open is repeated; a folder removed meanwhile still fails.
_CREATE_RACE_ATTEMPTS = 3


def _open_in(parent: int, name: str, flags: int, *, create: bool) -> int:
    for attempt in range(1, _CREATE_RACE_ATTEMPTS if create else 1):
        try:
            return os.open(name, flags, 0o600, dir_fd=parent)
        except FileNotFoundError:
            time.sleep(0.01 * attempt)
    return os.open(name, flags, 0o600, dir_fd=parent)


@contextmanager
def control_descriptor(path: Path, *, create: bool = False, writable: bool = False, private: bool = False,
                       append: bool = False, share_delete: bool = False, others_may_write: bool = False):
    """Open a single-owner regular control file without a truncation or alias race.

    ``append`` opens write-only at the end of the file. Windows scans a
    just-written file synchronously whenever it is reopened with read access,
    which made every log append pay milliseconds for data it never reads.
    ``share_delete`` permits concurrent unlinking or renaming on Windows for
    read-only snapshot readers; held lock files leave it false.
    ``others_may_write`` opens another program's lock file that it keeps writable by
    every account on POSIX, as uv does its cache lock. Only that write access is waived;
    the caller must never trust the file's content. Windows checks such a file as usual.
    """
    path = Path(os.path.abspath(path))
    with control_directory(path.parent, trusted=True) as parent:
        if os.name != 'nt':
            access = (os.O_WRONLY | os.O_APPEND) if append else (os.O_RDWR if writable else os.O_RDONLY)
            flags = access | os.O_NOFOLLOW | os.O_NONBLOCK
            if create:
                flags |= os.O_CREAT
            fd = _open_in(parent, path.name, flags, create=create)
        else:
            fd = _open_windows_control(
                path, create=create, writable=writable, append=append, share_delete=share_delete,
            )
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise OSError(f'control file is not a single regular file: {path}')
            if info.st_nlink == 0 and not create and not writable and not append:
                raise FileNotFoundError(str(path))
            if info.st_nlink != 1:
                raise OSError(f'control file is not a single regular file: {path}')
            if os.name != 'nt':
                kind = posix_custody_kind(info, os.getuid(), private=private, others_may_write=others_may_write)
                if kind is not None:
                    raise ControlCustodyError(f'control file has untrusted {_POSIX_REFUSALS[kind]}', path, kind,
                                              directory=False)
            else:
                import msvcrt

                _require_windows_control_custody(msvcrt.get_osfhandle(fd), path, private=private)
            yield fd
        finally:
            os.close(fd)


def _open_windows_control(path: Path, *, create: bool, writable: bool, append: bool,
                          share_delete: bool = False) -> int:
    """Open an existing control file, or create it privately; never follow a final link."""
    import msvcrt

    import win32con
    import win32file

    if append:
        # GENERIC_WRITE carries READ_CONTROL for the custody check; attributes serve fstat.
        access = win32con.GENERIC_WRITE | _FILE_READ_ATTRIBUTES
        mode = os.O_WRONLY | os.O_APPEND
    else:
        access = win32con.GENERIC_READ | win32con.READ_CONTROL | (win32con.GENERIC_WRITE if writable else 0)
        mode = os.O_RDWR if writable else os.O_RDONLY
    share = win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE
    if share_delete:
        share |= win32con.FILE_SHARE_DELETE
    # Opening first keeps the common existing-file case to one CreateFile; a
    # creator that loses the race to another writer opens the winner instead.
    for _attempt in range(2):
        try:
            handle = win32file.CreateFile(
                str(path), access, share, None,
                win32con.OPEN_EXISTING, win32file.FILE_FLAG_OPEN_REPARSE_POINT, None,
            )
        except Exception as exc:
            if getattr(exc, 'winerror', None) not in {2, 3}:
                raise OSError(f'could not open control file: {path}: {exc}') from exc
            if not create:
                raise FileNotFoundError(str(path)) from exc
            try:
                return open_private(path, read_write=True, share_delete=False)
            except FileExistsError:
                continue
        try:
            fd = msvcrt.open_osfhandle(int(handle), mode | os.O_BINARY)
        except BaseException:
            handle.Close()
            raise
        handle.Detach()
        return fd
    raise OSError(f'control file was replaced while it was being created: {path}')


def _custody_accounts() -> set[str]:
    """Accounts whose control of a path is this user's own: the user, SYSTEM, Administrators, owner aliases."""
    import win32security

    return {win32security.ConvertSidToStringSid(_windows_user()), 'S-1-5-18', 'S-1-5-32-544', 'S-1-3-0', 'S-1-3-4'}


def _grants_others_change(dacl, *, directory: bool, private: bool = False, inherited: bool = False) -> bool:
    """Whether *dacl* lets other accounts change its path or, with ``inherited``, a new subdirectory."""
    import ntsecuritycon
    import win32security

    allowed = _custody_accounts()
    dangerous = (ntsecuritycon.FILE_WRITE_DATA | ntsecuritycon.FILE_APPEND_DATA
                 | ntsecuritycon.WRITE_DAC | ntsecuritycon.WRITE_OWNER | ntsecuritycon.DELETE
                 | ntsecuritycon.GENERIC_WRITE | ntsecuritycon.GENERIC_ALL)
    if directory:
        dangerous |= ntsecuritycon.FILE_DELETE_CHILD
    if private:
        dangerous |= ntsecuritycon.FILE_READ_DATA | ntsecuritycon.GENERIC_READ | ntsecuritycon.GENERIC_EXECUTE
    for index in range(dacl.GetAceCount()):
        ace = dacl.GetAce(index)
        (kind, flags), mask, sid = ace[0], ace[1], ace[-1]
        applies = (flags & ntsecuritycon.CONTAINER_INHERIT_ACE if inherited
                   else not flags & ntsecuritycon.INHERIT_ONLY_ACE)
        # Object/callback grants cannot silently bypass the same write policy.
        if (kind in {0, 5, 9, 11} and applies and mask & dangerous
                and win32security.ConvertSidToStringSid(sid) not in allowed):
            return True
    return False


def _inherits_others_change(parent: Path) -> bool:
    """Whether a directory created in *parent* would inherit a grant letting other accounts change it.

    Inheritance that cannot be read counts as such a grant.
    """
    import win32security

    try:
        dacl = win32security.GetNamedSecurityInfo(
            str(parent), win32security.SE_FILE_OBJECT, win32security.DACL_SECURITY_INFORMATION,
        ).GetSecurityDescriptorDacl()
    except Exception:  # noqa: BLE001 - unknown inheritance creates the directory private
        return True
    return dacl is None or _grants_others_change(dacl, directory=True, inherited=True)


def _require_windows_control_custody(handle, path: Path, *, directory: bool = False, private: bool = False) -> None:
    import win32security

    sd = win32security.GetSecurityInfo(handle, win32security.SE_FILE_OBJECT,
                                     win32security.OWNER_SECURITY_INFORMATION | win32security.DACL_SECURITY_INFORMATION)
    if win32security.ConvertSidToStringSid(sd.GetSecurityDescriptorOwner()) not in _custody_accounts():
        raise ControlCustodyError('control path has untrusted ownership', path, 'owner', directory=directory)
    dacl = sd.GetSecurityDescriptorDacl()
    # A null DACL grants every account full access.
    if dacl is None or _grants_others_change(dacl, directory=directory, private=private):
        raise ControlCustodyError('control path has untrusted write access', path, 'write', directory=directory)


@contextmanager
def private_windows_link_handle(path: Path, *, writable: bool):
    """Check the directory entry itself while denying rename. Never open its target."""
    import pywintypes
    import win32con
    import win32file

    try:
        handle = win32file.CreateFile(
            str(path), win32con.GENERIC_READ | (win32con.GENERIC_WRITE if writable else 0),
            win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE, None, win32con.OPEN_EXISTING,
            win32file.FILE_FLAG_BACKUP_SEMANTICS | win32file.FILE_FLAG_OPEN_REPARSE_POINT, None,
        )
        try:
            if not win32file.GetFileInformationByHandle(handle)[0] & win32con.FILE_ATTRIBUTE_DIRECTORY:
                raise OSError(f'not a directory entry: {path}')
            _require_windows_control_custody(handle, path, directory=True, private=True)
            yield handle
        finally:
            handle.Close()
    except pywintypes.error as exc:
        if exc.winerror in {2, 3}:
            raise FileNotFoundError(str(path)) from exc
        raise OSError(f'cannot access the private directory entry: {path}: {exc}') from exc


def read_control_bytes(path: Path, *, max_bytes: int, private: bool = False) -> bytes:
    """Read bounded recovery authority only from an owned, non-writable namespace."""
    with control_descriptor(path, share_delete=True, private=private) as fd:
        before = os.fstat(fd)
        if before.st_size > max_bytes:
            raise OSError(f'control file exceeds {max_bytes} bytes: {path}')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            raw = stream.read(max_bytes + 1)
        after = os.fstat(fd)
        if (len(raw) != before.st_size or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns):
            raise OSError(f'control file changed during reading: {path}')
        return raw


def _verify_descriptor(actual, desired) -> None:
    import win32security

    def grants(descriptor):
        dacl = descriptor.GetSecurityDescriptorDacl()
        if dacl is None:
            raise OSError('private publication has no discretionary ACL')
        return [dacl.GetAce(i) for i in range(dacl.GetAceCount())]
    if (actual.GetSecurityDescriptorOwner() != desired.GetSecurityDescriptorOwner()
            or not actual.GetSecurityDescriptorControl()[0] & win32security.SE_DACL_PROTECTED
            or grants(actual) != grants(desired)):
        raise OSError('private publication ACL could not be verified')


def restrict_owned_directory(path: Path) -> None:
    """Protect a Daecore-owned work directory before it contains private bytes."""
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise OSError(f'private work directory was replaced: {path}')
    if os.name != 'nt':
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            opened = os.fstat(fd)
            if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                raise OSError(f'private work directory changed: {path}')
            if opened.st_uid != os.getuid():
                raise ControlCustodyError('private work directory has a foreign owner', path, 'owner')
            os.fchmod(fd, 0o700)
        finally:
            os.close(fd)
        return
    import ntsecuritycon
    import win32con
    import win32file
    import win32security

    try:
        desired = _windows_descriptor((), directory=True)
        handle = win32file.CreateFile(
            str(path), ntsecuritycon.FILE_LIST_DIRECTORY | ntsecuritycon.FILE_READ_ATTRIBUTES
            | win32con.READ_CONTROL | win32con.WRITE_DAC,
            win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE, None, win32con.OPEN_EXISTING,
            win32file.FILE_FLAG_BACKUP_SEMANTICS | win32file.FILE_FLAG_OPEN_REPARSE_POINT, None,
        )
        try:
            opened = win32file.GetFileInformationByHandle(handle)
            if (opened[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    or not opened[0] & win32con.FILE_ATTRIBUTE_DIRECTORY
                    or ((opened[8] << 32) | opened[9]) != info.st_ino):
                raise OSError(f'private work directory changed: {path}')
            security_info = win32security.OWNER_SECURITY_INFORMATION | win32security.DACL_SECURITY_INFORMATION
            old = win32security.GetSecurityInfo(handle, win32security.SE_FILE_OBJECT, security_info)
            if old.GetSecurityDescriptorOwner() != desired.GetSecurityDescriptorOwner():
                raise ControlCustodyError('private work directory has a foreign owner', path, 'owner')
            try:
                _verify_descriptor(old, desired)
            except OSError:
                win32security.SetSecurityInfo(
                    handle, win32security.SE_FILE_OBJECT,
                    win32security.DACL_SECURITY_INFORMATION | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
                    None, None, desired.GetSecurityDescriptorDacl(), None,
                )
                _verify_descriptor(win32security.GetSecurityInfo(handle, win32security.SE_FILE_OBJECT, security_info), desired)
        finally:
            handle.Close()
    except ControlCustodyError:
        raise
    except Exception as exc:
        raise OSError(f'could not protect private work directory: {path}: {exc}') from exc


__all__ = ['ControlCustodyError', 'control_descriptor', 'control_directory', 'control_refusal', 'custody_cause',
           'custody_refusal',
           'open_private', 'posix_custody_kind', 'read_control_bytes', 'restrict_owned_directory']
