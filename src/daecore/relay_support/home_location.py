"""Where Daecore's home is: the per-user control root, the home pointer and the one resolution order.

Every Daecore program resolves the home here, in this order: ``DAECORE_HOME`` when it is set, then the
pointer ``home.json`` in the per-user control directory, then ``~/.daecore``. The pointer is the only
lasting record of the location, and each resolution reads it again, so a program that started before
a relocation follows the move. ``DAECORE_HOME`` is a temporary override for tests, development and a
one-off setup into a chosen folder.

A pointer that exists but cannot be trusted fails closed. Falling back to ``~/.daecore`` there would
let any command provision a second, empty installation beside the real one.

The pointer's reader freezes with each launcher that carries it, so it tolerates what a later release
may add: it checks the digest over every field it was given, and reads only ``home``. A later
version may add fields and never renames or removes that one.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from pathlib import Path

HOME_ENV_VAR = 'DAECORE_HOME'
HOME_POINTER_NAME = 'home.json'
HOME_POINTER_VERSION = 1
HOME_POINTER_MAX_BYTES = 65536
HOME_POINTER_READ_ATTEMPTS = 3
# A resolution happens on most code paths, so it costs one lstat while the pointer is unchanged: the
# control directory is resolved once per per-user folder, and a pointer is parsed once per file.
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
