"""Private filesystem posture for the Daecore home.

The home root, the relay directory, and the pidfile must be reachable only by
the owning user: the pidfile publishes the per-run attach secret, and the relay
directory holds the script every host launches. Publication already goes through
``mkstemp`` (0600 on POSIX), but nothing verified the directories or Windows
access-control lists, and a home inherited from another tool or created under a
permissive parent can grant a group or everyone. This module observes that
posture and repairs POSIX mode bits when the caller asks. Windows is
observe-only: an access-control exposure is reported through health and
Doctor for the operator to restrict, never rewritten by the daemon.

Trusted Windows principals are the owner, the current user, the local system
account, the Administrators alias, the creator/owner-rights placeholders, any
principal the operator names in ``[posture] trusted_principals`` (a SID or
an account name, matched case-insensitively; a local account may omit the
local machine's prefix, any other authority is named in full), and the
sandbox principal of a host Daecore manages (a local group such as Codex's
``CodexSandboxUsers``, matched only under this machine's authority). A
configured or recognised grant is reported private with a detail naming it,
so the health block still shows who else can read the home. Every other
trustee holding an allow entry is exposure.
"""
from __future__ import annotations

import os
import stat
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, file_probe

PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600
_GROUP_OTHER_BITS = 0o077

WINDOWS_TRUSTED_SIDS = frozenset({
    'S-1-5-18',      # NT AUTHORITY\SYSTEM
    'S-1-5-32-544',  # BUILTIN\Administrators
    'S-1-3-0',       # CREATOR OWNER (inherit-only placeholder)
    'S-1-3-4',       # OWNER RIGHTS
})

STATE_PRIVATE = 'private'
STATE_EXPOSED = 'exposed'
STATE_MISSING = 'missing'
STATE_UNVERIFIED = 'unverified'
STATE_REPAIRED = 'repaired'

KIND_DIR = 'dir'
KIND_FILE = 'file'

GovernedPath = tuple[str, Path, str]
HostSandboxGrant = tuple[str, str]
"""``(principal, label)``: a managed host's sandbox account and how to name it."""


@dataclass(frozen=True)
class PostureItem:
    label: str
    kind: str
    state: str
    detail: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            'label': self.label,
            'kind': self.kind,
            'state': self.state,
            'detail': self.detail,
        }


@dataclass(frozen=True)
class PostureReport:
    platform: str
    items: tuple[PostureItem, ...]

    @property
    def exposed(self) -> tuple[PostureItem, ...]:
        return tuple(item for item in self.items if item.state == STATE_EXPOSED)

    @property
    def unverified(self) -> tuple[PostureItem, ...]:
        return tuple(item for item in self.items if item.state == STATE_UNVERIFIED)

    @property
    def private(self) -> bool:
        """Every existing governed path was inspected and grants access to no
        one beyond the trusted principals. A path that could not be inspected
        is not proven private."""
        return not self.exposed and not self.unverified

    @property
    def concerns(self) -> str:
        """The exposed and unverified paths, as one warning's detail."""
        return ', '.join(
            f'{item.label}: {item.detail or item.state}'
            for item in (*self.exposed, *self.unverified)
        )

    def as_dict(self) -> dict[str, object]:
        return {
            'platform': self.platform,
            'private': self.private,
            'items': [item.as_dict() for item in self.items],
        }


def governed_paths(home: Path | str) -> tuple[GovernedPath, ...]:
    """The paths whose posture protects the attach secret and the relay."""
    root = Path(home)
    return (
        ('home', root, KIND_DIR),
        ('relay', root / 'relay', KIND_DIR),
        ('pidfile', root / 'daemon.pid', KIND_FILE),
    )


def inspect_posture(
    home: Path | str,
    *,
    enforce: bool = False,
    trusted_principals: Sequence[str] = (),
    host_sandboxes: Sequence[HostSandboxGrant] = (),
) -> PostureReport:
    """Observe the governed paths; on POSIX, ``enforce`` also repairs mode bits.

    Windows is observe-only: access-control exposure is reported, never
    rewritten, so the operator restricts the paths deliberately.
    ``trusted_principals`` names the operator's own grants (SIDs or account
    names) and ``host_sandboxes`` the sandbox principals of the hosts Daecore
    manages, each with the label its grant is reported under; neither has an
    effect on POSIX, where posture is mode bits and ownership.
    """
    paths = governed_paths(home)
    if os.name == 'nt':
        return _inspect_windows(
            paths,
            trusted_principals=trusted_principals,
            host_sandboxes=host_sandboxes,
        )
    return _inspect_posix(paths, enforce=enforce)


def configured_trusted_principals(config) -> tuple[str, ...]:
    """The ``[posture] trusted_principals`` of a loaded configuration."""
    posture = getattr(config, 'posture', None)
    return tuple(getattr(posture, 'trusted_principals', ()) or ())


def judge_home_posture(
    home: Path | str,
    *,
    config=None,
    host_sandboxes: Sequence[HostSandboxGrant] = (),
) -> PostureReport:
    """The home's private-file posture, judged the same way by the service and by Doctor.

    The declared principals come from ``config``; a fault reading them leaves
    the built-in trusted set in place, so it never hides an exposure.
    """
    trusted: tuple[str, ...] = ()
    if config is not None:
        try:
            trusted = configured_trusted_principals(config)
        except Exception:  # noqa: BLE001 - a declared grant then reads as exposure
            pass
    return inspect_posture(home, trusted_principals=trusted, host_sandboxes=host_sandboxes)


def publication_readers(*, trusted_principals=(), host_sandboxes=()) -> tuple[str, ...]:
    """Resolve only configured readers and managed local sandboxes to Windows SIDs."""
    if os.name != 'nt':
        return ()
    api = _windows_security()
    if api is None:
        raise OSError('private Windows publication requires pywin32')
    win32api, security, _constants = api
    readers = set()
    for principal in trusted_principals:
        try:
            sid = (security.ConvertStringSidToSid(principal) if principal.startswith('S-1-')
                   else security.LookupAccountName(None, principal)[0])
            readers.add(security.ConvertSidToStringSid(sid))
        except Exception as exc:
            raise OSError(f'configured publication reader cannot be resolved: {principal}') from exc
    for principal, _label in host_sandboxes:
        try:
            sid, _domain, _kind = security.LookupAccountName(None, f'{win32api.GetComputerName()}\\{principal}')
        except Exception as exc:
            if getattr(exc, 'winerror', None) == 1332:  # This host has not created its sandbox group.
                continue
            raise OSError(f'host sandbox cannot be resolved: {principal}') from exc
        readers.add(security.ConvertSidToStringSid(sid))
    return tuple(sorted(readers))


# --------------------------------------------------------------------------- #
# POSIX
# --------------------------------------------------------------------------- #

def _inspect_posix(
    paths: Sequence[GovernedPath],
    *,
    enforce: bool,
    stat_fn: Callable[[Path], os.stat_result] = os.stat,
    chmod_fn: Callable[[Path, int], None] = os.chmod,
    uid: int | None = None,
) -> PostureReport:
    if uid is None:
        getuid = getattr(os, 'getuid', None)
        uid = getuid() if getuid is not None else None
    items: list[PostureItem] = []
    for label, path, kind in paths:
        try:
            observed = stat_fn(path)
        except FileNotFoundError:
            items.append(PostureItem(label, kind, STATE_MISSING))
            continue
        except OSError as exc:
            items.append(PostureItem(
                label, kind, STATE_UNVERIFIED, exception_text.reason(exc),
            ))
            continue
        if uid is not None and observed.st_uid != uid:
            items.append(PostureItem(
                label, kind, STATE_EXPOSED,
                f'owned by uid {observed.st_uid}, not the daemon user {uid}',
            ))
            continue
        mode = stat.S_IMODE(observed.st_mode)
        if mode & _GROUP_OTHER_BITS == 0:
            items.append(PostureItem(label, kind, STATE_PRIVATE))
            continue
        detail = f'mode {mode:04o} grants group or other access'
        if not enforce:
            items.append(PostureItem(label, kind, STATE_EXPOSED, detail))
            continue
        target = PRIVATE_DIR_MODE if kind == KIND_DIR else PRIVATE_FILE_MODE
        try:
            chmod_fn(path, target)
        except OSError as exc:
            items.append(PostureItem(
                label, kind, STATE_EXPOSED, f'{detail}; repair failed: {exc}',
            ))
            continue
        items.append(PostureItem(
            label, kind, STATE_REPAIRED, f'{detail}; set to {target:04o}',
        ))
    return PostureReport('posix', tuple(items))


# --------------------------------------------------------------------------- #
# Windows
# --------------------------------------------------------------------------- #

def _windows_security():
    """The pywin32 security modules, or None when they cannot be imported."""
    if os.name != 'nt':
        return None
    try:
        import ntsecuritycon  # type: ignore
        import win32api  # type: ignore
        import win32security  # type: ignore
    except ImportError:
        return None
    return win32api, win32security, ntsecuritycon


def _current_user_sid(win32api, win32security):
    token = win32security.OpenProcessToken(
        win32api.GetCurrentProcess(), win32security.TOKEN_QUERY,
    )
    try:
        return win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    finally:
        token.Close()


def _trustee_name(win32security, sid, sid_text: str) -> str:
    try:
        name, domain, _kind = win32security.LookupAccountSid(None, sid)
    except Exception:  # noqa: BLE001 - an unresolvable SID is still reportable
        return sid_text
    return f'{domain}\\{name}' if domain else name


def _normalized_principals(trusted_principals: Sequence[str]) -> frozenset[str]:
    return frozenset(
        name.strip().lower() for name in trusted_principals if name and name.strip()
    )


def _local_machine_name(win32api) -> str | None:
    try:
        return str(win32api.GetComputerName())
    except Exception:  # noqa: BLE001 - then only full names and SIDs match
        return None


def _principal_is_configured(
    configured: frozenset[str],
    sid_text: str,
    trustee: str,
    *,
    machine_name: str | None,
) -> bool:
    """True when the SID or the trustee name is one the operator declared.

    A local account or group resolves as ``MACHINE\\Name`` and may be declared
    without the prefix. Any other authority (a domain, ``BUILTIN``,
    ``NT AUTHORITY``) must be declared in full or by SID, so a same-named
    principal from another domain never inherits a local grant.
    """
    if not configured:
        return False
    candidates = {sid_text.lower(), trustee.lower()}
    authority, separator, leaf = trustee.rpartition('\\')
    if separator and machine_name and authority.lower() == machine_name.lower():
        candidates.add(leaf.lower())
    return bool(candidates & configured)


def _normalized_sandboxes(host_sandboxes: Sequence[HostSandboxGrant]) -> dict[str, str]:
    return {
        principal.strip().lower(): label
        for principal, label in host_sandboxes
        if principal and principal.strip()
    }


def _host_sandbox_label(
    sandboxes: dict[str, str],
    trustee: str,
    *,
    machine_name: str | None,
) -> str | None:
    """The label of the managed host sandbox a trustee belongs to, or None.

    Only this machine's own principal matches: the trustee must resolve as
    ``MACHINE\\Name`` under the local authority. A sandbox is never matched
    by SID, whose relative id is minted per machine, nor by a bare name,
    which is how an unresolvable SID reports.
    """
    if not sandboxes or not machine_name:
        return None
    authority, separator, leaf = trustee.rpartition('\\')
    if not separator or authority.lower() != machine_name.lower():
        return None
    return sandboxes.get(leaf.lower())


def _inspect_windows(
    paths: Sequence[GovernedPath],
    *,
    trusted_principals: Sequence[str] = (),
    host_sandboxes: Sequence[HostSandboxGrant] = (),
) -> PostureReport:
    configured = _normalized_principals(trusted_principals)
    sandboxes = _normalized_sandboxes(host_sandboxes)
    api = _windows_security()
    if api is None:
        return PostureReport('windows', tuple(
            PostureItem(label, kind, STATE_UNVERIFIED, 'pywin32 is unavailable')
            for label, _path, kind in paths
        ))
    win32api, win32security, ntsecuritycon = api
    machine_name = _local_machine_name(win32api)
    try:
        user_sid = _current_user_sid(win32api, win32security)
    except Exception as exc:  # noqa: BLE001 - pywintypes.error is not an OSError
        return PostureReport('windows', tuple(
            PostureItem(
                label, kind, STATE_UNVERIFIED,
                f'current user could not be resolved: {exc}',
            )
            for label, _path, kind in paths
        ))
    items: list[PostureItem] = []
    for label, path, kind in paths:
        try:
            if not file_probe.path_exists(path):
                items.append(PostureItem(label, kind, STATE_MISSING))
                continue
            descriptor = win32security.GetFileSecurity(
                str(path),
                win32security.DACL_SECURITY_INFORMATION
                | win32security.OWNER_SECURITY_INFORMATION,
            )
            owner = descriptor.GetSecurityDescriptorOwner()
            dacl = descriptor.GetSecurityDescriptorDacl()
        except Exception as exc:  # noqa: BLE001 - pywintypes.error is not an OSError
            items.append(PostureItem(
                label, kind, STATE_UNVERIFIED, f'security descriptor unreadable: {exc}',
            ))
            continue
        if dacl is None:
            items.append(PostureItem(
                label, kind, STATE_EXPOSED, 'no discretionary ACL: everyone has full access',
            ))
            continue
        foreign: list[str] = []
        recognised: list[str] = []
        declared: list[str] = []
        unverified: str | None = None
        for index in range(dacl.GetAceCount()):
            try:
                (ace_type, _ace_flags), _mask, sid = dacl.GetAce(index)
            except (TypeError, ValueError) as exc:
                unverified = f'unrecognized ACE shape at index {index}: {exc}'
                break
            if ace_type != ntsecuritycon.ACCESS_ALLOWED_ACE_TYPE:
                continue
            if sid == owner or sid == user_sid:
                continue
            sid_text = win32security.ConvertSidToStringSid(sid)
            if sid_text in WINDOWS_TRUSTED_SIDS:
                continue
            trustee = _trustee_name(win32security, sid, sid_text)
            sandbox = _host_sandbox_label(sandboxes, trustee, machine_name=machine_name)
            if sandbox is not None:
                recognised.append(f'{trustee} ({sandbox})')
                continue
            if _principal_is_configured(
                configured, sid_text, trustee, machine_name=machine_name,
            ):
                declared.append(trustee)
                continue
            foreign.append(trustee)
        if unverified is not None:
            items.append(PostureItem(label, kind, STATE_UNVERIFIED, unverified))
        elif foreign:
            items.append(PostureItem(
                label, kind, STATE_EXPOSED,
                'access granted to ' + ', '.join(sorted(set(foreign))),
            ))
        elif recognised or declared:
            notes: list[str] = []
            if recognised:
                notes.append(
                    'access granted to ' + ', '.join(sorted(set(recognised)))
                    + ' as a known host sandbox'
                )
            if declared:
                notes.append(
                    'access granted to ' + ', '.join(sorted(set(declared)))
                    + ' by [posture] trusted_principals'
                )
            items.append(PostureItem(label, kind, STATE_PRIVATE, '; '.join(notes)))
        else:
            items.append(PostureItem(label, kind, STATE_PRIVATE))
    return PostureReport('windows', tuple(items))


__all__ = [
    'KIND_DIR',
    'KIND_FILE',
    'PRIVATE_DIR_MODE',
    'PRIVATE_FILE_MODE',
    'STATE_EXPOSED',
    'STATE_MISSING',
    'STATE_PRIVATE',
    'STATE_REPAIRED',
    'STATE_UNVERIFIED',
    'WINDOWS_TRUSTED_SIDS',
    'HostSandboxGrant',
    'PostureItem',
    'PostureReport',
    'configured_trusted_principals',
    'governed_paths',
    'inspect_posture',
    'publication_readers',
]
