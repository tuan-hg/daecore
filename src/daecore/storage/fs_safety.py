"""Runtime filesystem-safety guard for active Daecore stores."""
from __future__ import annotations

import ctypes
import os
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

FsSafetyStatus = Literal['safe', 'unsafe', 'indeterminate']
FsSafetyRule = Literal[
    'drive-remote',
    'unc',
    'cloud-tag',
    'projfs-tag',
    'storage-sync-tag',
    'unknown-reparse-tag',
    'network-fs',
    'name-advisory',
    'retired-marker',
    'resolve-failed',
    'mount-probe-failed',
    'ok',
]

DRIVE_REMOTE = 4
DRIVE_NO_ROOT_DIR = 1

# Microsoft reparse-point tag values:
# https://learn.microsoft.com/windows-hardware/drivers/ifs/reparse-point-tags
IO_REPARSE_TAG_CLOUD = 0x9000001A
IO_REPARSE_TAG_PROJFS = 0x9000001C
IO_REPARSE_TAG_STORAGE_SYNC = 0x8000001E
IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003
IO_REPARSE_TAG_SYMLINK = 0xA000000C

_CLOUD_TAG_MASK = 0xFFFF0FFF
_STRUCTURAL_REPARSE_TAGS = {
    IO_REPARSE_TAG_MOUNT_POINT,
    IO_REPARSE_TAG_SYMLINK,
}
_NETWORK_FILESYSTEMS = {
    '9p',
    'afs',
    'cifs',
    'fuse.sshfs',
    'nfs',
    'nfs4',
    'smb3',
    'smbfs',
}
# macOS statfs() f_flags bit (<sys/mount.h>). Unset means the mount is
# remote or removable; treated the same as a network fstype match.
_MNT_LOCAL = 0x1000
_VERDICT_CACHE_TTL_SECONDS = 60.0
_VERDICT_CACHE: dict[str, tuple[float, FsSafetyVerdict]] = {}
_monotonic = time.monotonic


@dataclass(frozen=True)
class FsSafetyVerdict:
    """A property-based verdict for a store's final filesystem path."""

    status: FsSafetyStatus
    rule: FsSafetyRule
    detail: str
    final_path: Path
    overridable: bool


class StoreFsUnsafeError(RuntimeError):
    """Raised when a Daecore store cannot be served in active mode."""


def _is_windows() -> bool:
    return os.name == 'nt'


def _resolve_final(path: Path) -> Path:
    return path.expanduser().resolve()


def _drive_type(root: str) -> int:
    """Return the Windows drive type for ``root``."""
    import ctypes

    return int(ctypes.windll.kernel32.GetDriveTypeW(str(root)))


def _stat_no_follow(path: Path):
    return os.stat(path, follow_symlinks=False)


def _detect_virtualized_path(path: Path):
    from daecore.setup.fs_probe import detect_virtualized_path

    return detect_virtualized_path(path)


def _normalize_windows_path(path: Path) -> str:
    rendered = str(path)
    if rendered.casefold().startswith('\\\\?\\unc\\'):
        return '\\\\' + rendered[8:]
    if rendered.startswith('\\\\?\\'):
        return rendered[4:]
    return rendered


def _verdict(
    status: FsSafetyStatus,
    rule: FsSafetyRule,
    detail: str,
    final_path: Path,
    *,
    overridable: bool = False,
) -> FsSafetyVerdict:
    return FsSafetyVerdict(status, rule, detail, final_path, overridable)


def _windows_property_verdict(final: Path) -> FsSafetyVerdict | None:
    rendered = _normalize_windows_path(final)
    if rendered.startswith('\\\\'):
        return _verdict(
            'unsafe',
            'unc',
            'the final store path is a UNC or network namespace',
            final,
        )

    root = final.anchor
    if not root:
        return _verdict(
            'indeterminate',
            'resolve-failed',
            'the final path has no Windows drive root',
            final,
        )
    try:
        drive_type = _drive_type(root)
    except OSError as exc:
        return _verdict(
            'indeterminate',
            'resolve-failed',
            f'GetDriveTypeW failed for {root}: {exc}',
            final,
        )
    if drive_type == DRIVE_REMOTE:
        return _verdict(
            'unsafe',
            'drive-remote',
            f'the final store path is on a DRIVE_REMOTE volume ({root})',
            final,
        )
    if drive_type in {0, DRIVE_NO_ROOT_DIR}:
        return _verdict(
            'indeterminate',
            'resolve-failed',
            f'Windows could not determine the drive type for {root}',
            final,
        )

    reparse_attribute = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
    for candidate in (final, *final.parents):
        try:
            info = _stat_no_follow(candidate)
        except FileNotFoundError:
            continue
        except OSError as exc:
            return _verdict(
                'indeterminate',
                'resolve-failed',
                f'could not inspect filesystem properties at {candidate}: {exc}',
                final,
            )
        attributes = int(getattr(info, 'st_file_attributes', 0))
        if not attributes & reparse_attribute:
            continue
        tag = int(getattr(info, 'st_reparse_tag', 0))
        if tag & _CLOUD_TAG_MASK == IO_REPARSE_TAG_CLOUD:
            return _verdict(
                'unsafe',
                'cloud-tag',
                f'cloud-files reparse tag 0x{tag:08X} is present at {candidate}',
                final,
            )
        if tag == IO_REPARSE_TAG_PROJFS:
            return _verdict(
                'unsafe',
                'projfs-tag',
                f'projected-filesystem reparse tag is present at {candidate}',
                final,
            )
        if tag == IO_REPARSE_TAG_STORAGE_SYNC:
            return _verdict(
                'unsafe',
                'storage-sync-tag',
                f'storage-sync reparse tag is present at {candidate}',
                final,
            )
        if tag in _STRUCTURAL_REPARSE_TAGS:
            continue
        return _verdict(
            'indeterminate',
            'unknown-reparse-tag',
            f'unknown reparse tag 0x{tag:08X} is present at {candidate}',
            final,
        )
    return None


def _unescape_proc_mount_path(value: str) -> str:
    return (
        value.replace(r'\040', ' ')
        .replace(r'\011', '\t')
        .replace(r'\134', '\\')
    )


def _read_proc_mounts() -> str:
    """Seam over the raw /proc/mounts read so tests can inject fixture text."""
    return Path('/proc/mounts').read_text(encoding='utf-8')


def _linux_mount_kind(final: Path) -> Literal['network', 'local', 'unknown']:
    """Classify ``final``'s mount via /proc/mounts (longest-prefix match).

    Parsed with ``PurePosixPath`` rather than ``Path`` so the matching
    logic is the same POSIX-flavored comparison on every host platform,
    not just on real Linux.

    ``'unknown'`` covers an unreadable /proc/mounts AND the no-match case
    (no listed mount is a prefix of ``final`` — should not happen with a
    well-formed mounts table, but a missing root entry is not evidence of
    "local"). Either way the caller must fail closed rather than treat
    "could not determine" as "confirmed local" — that conflation was the
    bug.
    """
    try:
        lines = _read_proc_mounts().splitlines()
    except OSError:
        return 'unknown'

    final_posix = PurePosixPath(str(final))
    matches: list[tuple[int, str]] = []
    for line in lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        mount = PurePosixPath(_unescape_proc_mount_path(fields[1]))
        try:
            final_posix.relative_to(mount)
        except ValueError:
            continue
        matches.append((len(mount.parts), fields[2].casefold()))
    if not matches:
        return 'unknown'
    _depth, fs_type = max(matches, key=lambda item: item[0])
    return 'network' if fs_type in _NETWORK_FILESYSTEMS else 'local'


class _MacOSStatfs(ctypes.Structure):
    """Layout of macOS's 64-bit-inode ``struct statfs`` (``<sys/mount.h>``)."""

    _fields_ = [
        ('f_bsize', ctypes.c_uint32),
        ('f_iosize', ctypes.c_int32),
        ('f_blocks', ctypes.c_uint64),
        ('f_bfree', ctypes.c_uint64),
        ('f_bavail', ctypes.c_uint64),
        ('f_files', ctypes.c_uint64),
        ('f_ffree', ctypes.c_uint64),
        ('f_fsid', ctypes.c_int32 * 2),
        ('f_owner', ctypes.c_uint32),
        ('f_type', ctypes.c_uint32),
        ('f_flags', ctypes.c_uint32),
        ('f_fssubtype', ctypes.c_uint32),
        ('f_fstypename', ctypes.c_char * 16),
        ('f_mntonname', ctypes.c_char * 1024),
        ('f_mntfromname', ctypes.c_char * 1024),
        ('f_reserved', ctypes.c_uint32 * 8),
    ]


def _macos_statfs(path: Path) -> _MacOSStatfs | None:
    """Call libc ``statfs()`` on ``path``. None on any failure.

    Binds the ``statfs$INODE64`` symbol when present: the bare ``statfs``
    symbol is the legacy 32-bit-inode ABI on Intel macOS (a shorter,
    differently-laid-out struct) — ordinary C callers never hit this
    because the system headers silently rewrite the call to the suffixed
    symbol via a macro. ctypes does a raw dynamic-symbol lookup with no
    header involved, so it must request the suffixed symbol explicitly or
    every field read is misaligned garbage. Apple Silicon may only export
    the unsuffixed name, hence the fallback.
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        statfs_fn = getattr(libc, 'statfs$INODE64', None) or libc.statfs
        statfs_fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(_MacOSStatfs)]
        statfs_fn.restype = ctypes.c_int
        buf = _MacOSStatfs()
        rc = statfs_fn(os.fsencode(path), ctypes.byref(buf))
    except (OSError, AttributeError):
        return None
    return buf if rc == 0 else None


def _macos_mount_kind(final: Path) -> Literal['network', 'local', 'unknown']:
    """statfs() the nearest existing ancestor of ``final``.

    A relocate/install target legitimately may not exist yet (the whole
    point of `daecore store relocate` is a fresh destination), so this
    walks up through parents exactly like the Windows reparse-tag probe
    does for the same reason — the local/network property of a
    not-yet-created leaf is that of its nearest existing ancestor's mount.
    ``MNT_LOCAL`` unset (remote or removable) OR a known network
    ``f_fstypename`` both classify as 'network'. A statfs failure on every
    candidate up to the root is 'unknown' (fail closed).
    """
    for candidate in (final, *final.parents):
        try:
            exists = candidate.exists()
        except OSError:
            continue
        if not exists:
            continue
        buf = _macos_statfs(candidate)
        if buf is None:
            return 'unknown'
        fstype = buf.f_fstypename.decode('utf-8', 'replace').casefold()
        if fstype in _NETWORK_FILESYSTEMS or not (buf.f_flags & _MNT_LOCAL):
            return 'network'
        return 'local'
    return 'unknown'


def _posix_mount_kind(final: Path) -> Literal['network', 'local', 'unknown']:
    """Classify ``final``'s POSIX mount kind.

    Module-level seam: tests monkeypatch this directly to inject a
    verdict with no real mount involved. ``'unknown'`` must fail closed at
    the call site (indeterminate) — never fall through to "confirmed
    local".
    """
    if sys.platform.startswith('linux'):
        return _linux_mount_kind(final)
    if sys.platform == 'darwin':
        return _macos_mount_kind(final)
    return 'unknown'


def retired_marker_path(home: Path) -> Path:
    """Return the inert-relocate marker path for ``home``."""
    return Path(home) / 'daecore.retired.json'


def is_retired(home: Path) -> bool:
    """Return True whenever a retired marker is present at ``home``.

    Absence is the only "not retired" signal — a normal, untouched home
    has no marker. Once ``daecore.retired.json`` exists at this
    well-known path (written only by the relocate-backup flow), presence
    is authoritative: an unreadable, truncated/unparseable, or
    wrong-shaped marker fails CLOSED to "retired" rather than silently
    re-enabling active use of what is meant to be an inert backup — a
    damaged marker is evidence of an interrupted write, not evidence the
    backup is safe to serve.
    """
    try:
        retired_marker_path(home).read_text(encoding='utf-8')
    except FileNotFoundError:
        return False
    except OSError:
        return True  # present but unreadable — fail closed
    return True


def clear_cache() -> None:
    """Clear process-local filesystem verdicts, primarily for tests."""
    _VERDICT_CACHE.clear()


def invalidate_path(path: Path) -> None:
    """Drop the cached verdict for ``path`` after a known property change."""
    requested = Path(path)
    keys = {
        str(requested),
        str(requested.expanduser().absolute()),
    }
    try:
        keys.add(str(_resolve_final(requested)))
    except (OSError, RuntimeError):
        pass
    for key in keys:
        _VERDICT_CACHE.pop(key, None)


def probe_path_safety(path: Path) -> FsSafetyVerdict:
    """Resolve ``path`` and classify properties that are unsafe for SQLite+WAL."""
    requested = Path(path)
    try:
        final = _resolve_final(requested)
    except (OSError, RuntimeError) as exc:
        fallback = requested.expanduser().absolute()
        return _verdict(
            'indeterminate',
            'resolve-failed',
            f'could not resolve the final store path: {exc}',
            fallback,
        )

    cache_key = str(final)
    now = _monotonic()
    cached = _VERDICT_CACHE.get(cache_key)
    if cached is not None:
        checked_at, verdict = cached
        age = now - checked_at
        if 0.0 <= age < _VERDICT_CACHE_TTL_SECONDS:
            return verdict

    if _is_windows():
        verdict = _windows_property_verdict(final)
    else:
        verdict = None
        mount_kind = _posix_mount_kind(final)
        if mount_kind == 'network':
            verdict = _verdict(
                'unsafe',
                'network-fs',
                'the final path resolves onto a network-mounted filesystem '
                f'({sys.platform} mount probe)',
                final,
            )
        elif mount_kind == 'unknown':
            verdict = _verdict(
                'indeterminate',
                'mount-probe-failed',
                'could not determine whether the final path is local or '
                f'network-mounted ({sys.platform} mount probe failed or found '
                'no match)',
                final,
            )

    if verdict is None and is_retired(final):
        verdict = _verdict(
            'unsafe',
            'retired-marker',
            f'{retired_marker_path(final)} marks this home as a retained relocate backup',
            final,
        )

    if verdict is None:
        advisory = _detect_virtualized_path(final)
        if advisory is not None:
            verdict = _verdict(
                'unsafe',
                'name-advisory',
                advisory.detail,
                final,
                overridable=True,
            )
        else:
            verdict = _verdict(
                'safe',
                'ok',
                'the final path is on a supported local filesystem',
                final,
            )

    _VERDICT_CACHE[cache_key] = (now, verdict)
    return verdict


def ensure_active_store_fs(home: Path, *, ack_present: bool = False) -> None:
    """Refuse a home that cannot safely serve an active writable store."""
    verdict = probe_path_safety(home)
    if verdict.status == 'safe':
        return
    if verdict.rule == 'name-advisory' and ack_present:
        return
    if verdict.rule == 'retired-marker':
        remediation = (
            'this is a retained backup copy — restore or adopt it explicitly '
            'instead of serving from it'
        )
    else:
        remediation = 'move it with `daecore store relocate --to <local path>`'
    raise StoreFsUnsafeError(
        'Daecore store filesystem refused active use: '
        f'rule={verdict.rule}; detail={verdict.detail}; '
        f'final_path={verdict.final_path}; remediation: {remediation}.'
    )


def ensure_active_config_filesystems(config) -> None:
    """Revalidate the system and effective store homes for active use."""
    from daecore.paths import effective_home, home
    from daecore.setup.fs_probe import read_virtualization_ack

    acknowledgement = read_virtualization_ack() is not None
    checked: list[Path] = []
    for candidate in (home(), effective_home(config)):
        if candidate in checked:
            continue
        checked.append(candidate)
        ensure_active_store_fs(candidate, ack_present=acknowledgement)


__all__ = [
    'FsSafetyVerdict',
    'StoreFsUnsafeError',
    'clear_cache',
    'ensure_active_config_filesystems',
    'ensure_active_store_fs',
    'invalidate_path',
    'is_retired',
    'probe_path_safety',
    'retired_marker_path',
]
