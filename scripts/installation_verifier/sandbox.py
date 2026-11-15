"""A state-hermetic sandbox for exercising an installed Daecore.

"Hermetic" here means isolated from the operator's state, not isolated from the
network: a verifier run may download a model, but it may not read, write or
adopt anything the operator owns. That distinction is the whole design. Every
writable path a scenario touches belongs to one run root or to the separately
sentinel-owned verifier transfer cache selected by its profile, every child
process environment is built from an allow-list rather than inherited, and
cleanup refuses any target that does not carry this run's sentinel.

The allow-list is not defensive decoration. An ordinary operator shell may
export Daecore controls; inheriting them would silently change what the run
proves, and inheriting ``DAECORE_HOME`` would point a scenario at the
operator's real installation.

Two platform details are load-bearing rather than incidental:

* the control root is a **sibling** of the Daecore home, never a child, because
  lifecycle-lock validation rejects control state stored inside the data home;
* pipx and uv keep their own persistent tool layouts and installer receipts;
  the updater must recognize ownership without assuming a default directory.

``DAECORE_DAEMON_URL`` is never set. It bypasses daemon ownership checks, and a
run that set it could not tell its own daemon from someone else's.
"""
from __future__ import annotations

import contextlib
import csv
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import IO
from urllib.request import Request

from installation_verifier.daemon_transport import PIDFILE_SCHEMA, open_daemon_request

SENTINEL_NAME = '.daecore-verifier-sentinel.json'
SENTINEL_SCHEMA = 'daecore.installation-verifier-sandbox.v1'
BASE_SENTINEL_NAME = '.daecore-verifier-runs.json'
BASE_SENTINEL_SCHEMA = 'daecore.installation-verifier-runs.v1'
RUN_LOCK_NAME = '.daecore-verifier-run.lock'
ORPHAN_REAP_AGE_SEC = 60 * 60
# Hex digits naming a run folder; four keep the deepest runtime path within MAX_PATH.
RUN_DIRECTORY_DIGITS = 4
_RUN_LOCKS: dict[str, IO[bytes]] = {}


def _default_state_root() -> Path:
    """User-owned verifier state, outside Daecore's operator installation."""
    if os.name == 'nt':
        base = Path(
            os.environ.get('LOCALAPPDATA')
            or (Path.home() / 'AppData' / 'Local')
        )
    else:
        base = Path(
            os.environ.get('XDG_STATE_HOME')
            or (Path.home() / '.local' / 'state')
        )
    return base / 'Daecore' / 'installation-verifier'


# User-scoped rather than a shared drive root. The short ``runs`` child keeps
# managed-runtime paths within Windows MAX_PATH without granting every local
# account write access to the verifier's persistent inputs.
VERIFIER_STATE_ROOT = _default_state_root()


def _default_run_base() -> Path:
    """Short product root; tooling stays under LocalAppData/XDG.

    On Windows the root sits on the system drive so sandboxed runtimes stay
    within the legacy path limit. One account owns it; another account's run
    is refused rather than given a root of its own.
    """
    if os.name != 'nt':
        return VERIFIER_STATE_ROOT / 'runs'
    drive = os.environ.get('SystemDrive', 'C:')
    return Path(f'{drive}\\daecore-sandbox')


SANDBOX_BASE = _default_run_base()

# The only ambient variables a child inherits. Everything else — including every
# DAECORE_*, PYTHONPATH, package-index override, model token and host-home
# variable — is dropped and then re-supplied explicitly where a profile wants it.
_ALLOWED_AMBIENT = (
    'SystemRoot',
    'windir',
    'ComSpec',
    'PATHEXT',
    'SystemDrive',
    'NUMBER_OF_PROCESSORS',
    'PROCESSOR_ARCHITECTURE',
    'OS',
    # NVML locates the driver's management library under the program-files
    # root; without these two, ``nvidia-smi`` exits 255 ("Failed to initialize
    # NVML"), the residency probe reads free accelerator memory as unknown, and
    # a resource-heavy build (a candidate update that must re-embed) escalates
    # to the offline path on any host below 16 GiB of VRAM. They name OS
    # locations, never operator state, so they do not widen the sandbox.
    'ProgramFiles',
    'ProgramW6432',
)


class SandboxError(RuntimeError):
    """The sandbox could not be created, trusted, or removed."""


@dataclass(frozen=True)
class Sandbox:
    """One run's owned filesystem, environment, and process identities."""

    run_id: str
    directory_id: str
    root: Path
    home: Path
    control: Path
    pipx_home: Path
    bin_dir: Path
    models_home: Path
    workspace: Path
    profile: Path
    temp: Path
    port: int
    installer: str = 'pipx'

    @property
    def daecore_exe(self) -> Path:
        suffix = '.exe' if os.name == 'nt' else ''
        return self.bin_dir / f'daecore{suffix}'

    @property
    def mcp_exe(self) -> Path:
        suffix = '.exe' if os.name == 'nt' else ''
        return self.bin_dir / f'daecore-mcp{suffix}'

    @property
    def seed_daecore_exe(self) -> Path:
        """Stable installer seed command rendered into generated host configs."""
        suffix = '.exe' if os.name == 'nt' else ''
        return self.venv_python.parent / f'daecore{suffix}'

    @property
    def venv_python(self) -> Path:
        root = (self.root / 'uv-tools' / 'daecore' if self.installer == 'uv'
                else self.pipx_home / 'venvs' / 'daecore')
        if os.name == 'nt':
            return root / 'Scripts' / 'python.exe'
        return root / 'bin' / 'python'

    def roles(self) -> dict[str, str]:
        """Map absolute paths to role names for receipt redaction."""
        return {
            str(self.home): 'sandbox_home',
            str(self.control): 'sandbox_control',
            str(self.pipx_home): 'sandbox_pipx',
            str(self.bin_dir): 'sandbox_bin',
            str(self.models_home): 'sandbox_models',
            str(self.workspace): 'sandbox_workspace',
            str(self.profile): 'sandbox_profile',
            str(self.root): 'sandbox_root',
        }


def _free_port() -> int:
    """Reserve a loopback port by binding it, then release it for the daemon.

    Recorded before spawn so ownership can be checked afterwards. A listener on
    this port is never by itself accepted as proof the daemon is ours.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        return int(probe.getsockname()[1])


def port_in_use(port: int) -> bool:
    """Whether anything is listening on one loopback port.

    Reported, never acted on: a listener here is almost certainly this run's
    own daemon, but "almost certainly" is not a basis for killing a process on
    the operator's machine.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(('127.0.0.1', port)) == 0


def port_settles(port: int, *, expected: bool, timeout: float) -> bool:
    """Whether the port reaches the expected state within a bounded wait.

    A lifecycle verb returns when its parent exits; the listening socket is
    bound or torn down a moment either side of that. Sampling once at that
    instant records the previous state and blames the product for a race in
    the observer. Waiting for the expected state and reporting whatever is
    true at the deadline keeps a real failure a failure.
    """
    deadline = time.monotonic() + timeout
    while True:
        observed = port_in_use(port)
        if observed == expected or time.monotonic() >= deadline:
            return observed
        time.sleep(0.25)


def owned_daemon_health(sandbox: Sandbox) -> dict[str, object] | None:
    """Return content-free identity evidence only for this sandbox daemon."""
    pidfile = sandbox.home / 'daemon.pid'
    try:
        record = json.loads(pidfile.read_text(encoding='utf-8'))
        pid = record.get('pid')
        port = record.get('port')
        fingerprint = record.get('runtime_fingerprint')
        # POSIX venv executables link to a shared base Python. Ownership is
        # the environment directory; following the executable would erase it.
        python = Path(str(record.get('python_executable') or ''))
        python.parent.resolve().relative_to(sandbox.root.resolve())
        if (
            record.get('schema') != PIDFILE_SCHEMA
            or record.get('state') != 'running'
            or isinstance(pid, bool)
            or not isinstance(pid, int)
            or pid <= 0
            or port != sandbox.port
            or not record.get('attach_token')
            or not isinstance(fingerprint, str)
            or re.fullmatch(r'[0-9a-f]{32}', fingerprint) is None
        ):
            return None
        request = Request(
            f'https://127.0.0.1:{sandbox.port}/health', method='GET',
        )
        with open_daemon_request(request, home=sandbox.home, timeout=2.0) as response:
            payload = json.loads(response.read().decode('utf-8'))
        if (
            not isinstance(payload, dict)
            or payload.get('pid') != pid
            or payload.get('runtime_fingerprint') != fingerprint
        ):
            return None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return {
        'pidfile_schema': record['schema'],
        'pid': pid,
        'runtime_fingerprint': fingerprint,
        'pid_matches_health': True,
        'fingerprint_matches_health': True,
        'port_matches_sandbox': True,
        'python_environment_inside_sandbox': True,
    }


def wait_for_owned_daemon(
    sandbox: Sandbox,
    *,
    timeout: float = 15.0,
) -> dict[str, object] | None:
    deadline = time.monotonic() + timeout
    while True:
        evidence = owned_daemon_health(sandbox)
        if evidence is not None or time.monotonic() >= deadline:
            return evidence
        time.sleep(0.25)


def _discard_incomplete_root(root: Path, directory_id: str) -> None:
    """Remove only the unique child this failed create call just allocated."""
    resolved = root.resolve(strict=False)
    base = SANDBOX_BASE.resolve(strict=False)
    if resolved.parent != base or resolved.name != directory_id:
        raise SandboxError(
            f'refusing to clean an incomplete root outside the sandbox base: {resolved}'
        )
    if resolved.exists():
        shutil.rmtree(resolved)
    if resolved.exists():
        raise SandboxError(f'incomplete sandbox could not be removed: {resolved}')


def _windows_user_sid() -> str:
    system_root = Path(os.environ.get('SystemRoot', r'C:\Windows'))
    whoami = system_root / 'System32' / 'whoami.exe'
    try:
        done = subprocess.run(
            [str(whoami), '/user', '/fo', 'csv', '/nh'],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=30,
            check=False,
        )
        row = next(csv.reader([done.stdout.strip()]))
        sid = row[1].strip()
    except (OSError, subprocess.SubprocessError, IndexError, StopIteration) as exc:
        raise SandboxError('cannot resolve the Windows verifier owner SID') from exc
    if done.returncode != 0 or not sid.startswith('S-1-'):
        raise SandboxError('cannot resolve the Windows verifier owner SID')
    return sid


def _windows_path_security(path: Path, *, descendants: bool = False):
    """Read filesystem ownership and DACLs in one system-shell invocation."""
    system_root = Path(os.environ.get('SystemRoot', r'C:\Windows'))
    powershell = (
        system_root / 'System32' / 'WindowsPowerShell' / 'v1.0' / 'powershell.exe'
    )
    script = (
        "$ErrorActionPreference='Stop';"
        "Import-Module (Join-Path $env:SystemRoot "
        "'System32\\WindowsPowerShell\\v1.0\\Modules\\"
        "Microsoft.PowerShell.Security\\Microsoft.PowerShell.Security.psd1');"
        "$path=[Environment]::GetEnvironmentVariable("
        "'DAECORE_VERIFIER_OWNER_PATH');"
        "function Read-Security($path) {"
        "$acl=Get-Acl -LiteralPath $path;"
        "$owner=$acl.GetOwner("
        "[System.Security.Principal.SecurityIdentifier]).Value;"
        "$rules=@($acl.GetAccessRules($true,$true,"
        "[System.Security.Principal.SecurityIdentifier]) | ForEach-Object {"
        "[PSCustomObject]@{sid=$_.IdentityReference.Value;"
        "type=$_.AccessControlType.ToString();"
        "rights=[int]$_.FileSystemRights;"
        "inherited=[bool]$_.IsInherited;"
        "inheritance=[int]$_.InheritanceFlags;"
        "propagation=[int]$_.PropagationFlags}});"
        "[PSCustomObject]@{owner_sid=$owner;path=$path;"
        "protected=[bool]$acl.AreAccessRulesProtected;"
        "dacl_present=(-not $acl.Sddl.Contains('NO_ACCESS_CONTROL'));rules=$rules}};"
        "$all=New-Object System.Collections.Generic.List[object];"
        "$pending=New-Object System.Collections.Generic.Stack[string];$pending.Push($path);"
        "while($pending.Count -gt 0){$item=$pending.Pop();"
        "if((Get-Item -LiteralPath $item -Force).Attributes -band 1024){throw 'linked tooling path'};"
        "$all.Add((Read-Security $item));if($all.Count -gt 50000){throw 'tooling entry budget'};"
        "if($env:DAECORE_VERIFIER_OWNER_DESCENDANTS -eq '1' -and "
        "(Get-Item -LiteralPath $item -Force).PSIsContainer){"
        "Get-ChildItem -LiteralPath $item -Force | ForEach-Object {"
        "if($pending.Count+$all.Count -ge 50000){throw 'tooling entry budget'};"
        "$pending.Push($_.FullName)}}};"
        "if($env:DAECORE_VERIFIER_OWNER_DESCENDANTS -eq '1'){ConvertTo-Json -InputObject @($all.ToArray()) -Compress -Depth 5}"
        "else{$all[0] | ConvertTo-Json -Compress -Depth 4}"
    )
    child_env = dict(os.environ)
    child_env['DAECORE_VERIFIER_OWNER_PATH'] = str(path)
    child_env['DAECORE_VERIFIER_OWNER_DESCENDANTS'] = '1' if descendants else '0'
    try:
        done = subprocess.run(
            [
                str(powershell), '-NoLogo', '-NoProfile', '-NonInteractive',
                '-Command', script,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=30,
            check=False,
            env=child_env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxError('cannot inspect the Windows verifier root ACL') from exc
    try:
        payload = json.loads(done.stdout)
    except (TypeError, ValueError) as exc:
        payload = None
        parse_error = exc
    else:
        parse_error = None
    records = payload if descendants and isinstance(payload, list) else [payload]
    if (
        done.returncode != 0
        or not records
        or any(not isinstance(record, dict)
               or not str(record.get('owner_sid') or '').startswith('S-1-')
               or not isinstance(record.get('rules'), list) for record in records)
    ):
        detail = done.stderr.strip().replace('\r', ' ').replace('\n', ' ')
        raise SandboxError(
            'cannot inspect the Windows verifier root ACL '
            f'(exit {done.returncode}: {detail[-240:]})'
        ) from parse_error
    return payload


def _windows_base_acl_is_private(
    security: dict[str, object],
    user_sid: str,
) -> bool:
    """Whether the run root retains exactly the ACL creation publishes."""
    if security.get('owner_sid') != user_sid or security.get('protected') is not True:
        return False
    rules = security.get('rules')
    if not isinstance(rules, list):
        return False
    required = {user_sid, 'S-1-5-18', 'S-1-5-32-544'}
    # OWNER RIGHTS is bound to the owner SID already checked above; some
    # Windows Python directory creators add it for mode 0700.
    allowed = required | {'S-1-3-4'}
    seen: set[str] = set()
    full_control = 0x1F01FF
    for raw in rules:
        if not isinstance(raw, dict):
            return False
        sid = raw.get('sid')
        if (
            not isinstance(sid, str)
            or sid not in allowed
            or raw.get('type') != 'Allow'
            or raw.get('inherited') is not False
            or raw.get('inheritance') != 3
            or raw.get('propagation') != 0
            or not isinstance(raw.get('rights'), int)
            or (int(raw['rights']) & full_control) != full_control
        ):
            return False
        seen.add(sid)
    return seen - {'S-1-3-4'} == required


def _restrict_windows_base(base: Path, user_sid: str) -> None:
    """Remove inherited shared-drive rights before any run data is written."""
    system_root = Path(os.environ.get('SystemRoot', r'C:\Windows'))
    icacls = system_root / 'System32' / 'icacls.exe'
    done = subprocess.run(
        [
            str(icacls), str(base), '/inheritance:r',
            '/grant:r', f'*{user_sid}:(OI)(CI)F',
            '*S-1-5-18:(OI)(CI)F',
            '*S-1-5-32-544:(OI)(CI)F',
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=30,
        check=False,
    )
    if done.returncode != 0:
        raise SandboxError('cannot restrict the Windows verifier run root')


def _validate_existing_base(base: Path, user_sid: str | None) -> Path:
    """Read-only ownership proof for an already-created run parent."""
    sentinel = base / BASE_SENTINEL_NAME
    try:
        present = base.is_dir() and sentinel.is_file()
    except PermissionError as exc:
        raise SandboxError(f'verifier sandbox root belongs to another account: {base}') from exc
    if not present:
        raise SandboxError(
            f'refusing an existing verifier runs root without its sentinel: {base}'
        )
    try:
        payload = json.loads(sentinel.read_text(encoding='utf-8'))
    except PermissionError as exc:
        raise SandboxError(f'verifier sandbox root belongs to another account: {base}') from exc
    except (OSError, ValueError) as exc:
        raise SandboxError(f'verifier runs sentinel is unreadable: {base}') from exc
    if (
        payload.get('schema') != BASE_SENTINEL_SCHEMA
        or Path(str(payload.get('canonical_path', ''))) != base
    ):
        raise SandboxError(f'verifier runs sentinel does not own {base}')
    if payload.get('user_sid') != user_sid:
        raise SandboxError(f'verifier sandbox root belongs to another account: {base}')
    if user_sid is not None:
        security = _windows_path_security(base)
        if security.get('owner_sid') != user_sid:
            raise SandboxError(
                f'verifier runs root is not owned by the current user: {base}'
            )
        if not _windows_base_acl_is_private(security, user_sid):
            raise SandboxError(
                f'verifier runs root ACL is not private to its owner: {base}'
            )
    return base


def _ensure_base() -> Path:
    """Create or validate the user-scoped parent before allocating a run."""
    base = SANDBOX_BASE.resolve(strict=False)
    sentinel = base / BASE_SENTINEL_NAME
    user_sid = _windows_user_sid() if os.name == 'nt' else None
    created = False
    try:
        base.mkdir(parents=True, exist_ok=False)
        created = True
    except FileExistsError:
        pass
    if created:
        try:
            if user_sid is not None:
                _restrict_windows_base(base, user_sid)
        except BaseException:
            with contextlib.suppress(OSError):
                base.rmdir()
            raise
        staged = base / f'.{BASE_SENTINEL_NAME}.{uuid.uuid4().hex}.staged'
        staged.write_text(
            json.dumps({
                'schema': BASE_SENTINEL_SCHEMA,
                'canonical_path': str(base),
                'created_by_pid': os.getpid(),
                'created_at_unix': time.time(),
                'user_sid': user_sid,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        os.replace(staged, sentinel)
    elif base.is_dir() and not sentinel.is_file():
        # A concurrent creator may have made the directory but not yet landed
        # the sentinel. A pre-existing foreign directory never becomes owned.
        deadline = time.monotonic() + 2.0
        while not sentinel.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
    _validate_existing_base(base, user_sid)
    # Creation restricts the ACL before publishing the sentinel; reuse checks
    # that sentinel plus the protected owner/SYSTEM/Administrators DACL.
    # Reapplying inheritable
    # rights to a populated parent makes Windows propagate them through every
    # retained sandbox, turning startup into an unbounded tree walk.
    return base


def _lock_run(root: Path, run_id: str) -> None:
    """Hold one OS-released lease for the verifier process lifetime."""
    path = root / RUN_LOCK_NAME
    handle = path.open('a+b')
    handle.seek(0)
    if handle.read(1) == b'':
        handle.seek(0)
        handle.write(b'0')
        handle.flush()
    try:
        if os.name == 'nt':
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise SandboxError(f'cannot lease new sandbox root: {root}') from exc
    _RUN_LOCKS[run_id] = handle


def _release_run_lock(run_id: str) -> None:
    handle = _RUN_LOCKS.pop(run_id, None)
    if handle is None:
        return
    try:
        if os.name == 'nt':
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _orphan_lock_available(path: Path) -> IO[bytes] | None:
    """Acquire an abandoned run lock, or return None for a live owner."""
    handle = None
    try:
        handle = path.open('a+b')
        if os.name == 'nt':
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        if handle is not None:
            handle.close()
        return None
    return handle


def _close_orphan_lock(handle: IO[bytes]) -> None:
    try:
        if os.name == 'nt':
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _reap_abandoned(
    base: Path,
    *,
    now: float | None = None,
    min_age_sec: float = ORPHAN_REAP_AGE_SEC,
) -> tuple[str, ...]:
    """Remove old, unlocked, non-retained run roots with no live listener."""
    current = time.time() if now is None else now
    removed = []
    for root in sorted(base.iterdir()):
        if not root.is_dir() or len(root.name) != RUN_DIRECTORY_DIGITS:
            continue
        try:
            int(root.name, 16)
        except ValueError:
            continue
        resolved = root.resolve(strict=False)
        if resolved.parent != base:
            continue
        sentinel = resolved / SENTINEL_NAME
        try:
            payload = json.loads(sentinel.read_text(encoding='utf-8'))
            created_at = float(payload['created_at_unix'])
            port = int(payload['port'])
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if (
            payload.get('schema') != SENTINEL_SCHEMA
            or payload.get('directory_id') != root.name
            or Path(str(payload.get('canonical_path', ''))) != resolved
            or payload.get('retained') is True
            or current - created_at < min_age_sec
            or not 1 <= port <= 65535
            or port_in_use(port)
        ):
            continue
        handle = _orphan_lock_available(resolved / RUN_LOCK_NAME)
        if handle is None:
            continue
        _close_orphan_lock(handle)
        shutil.rmtree(resolved, ignore_errors=True)
        if not resolved.exists():
                removed.append(str(payload['run_id']))
    return tuple(removed)


def create(*, retained: bool = False, installer: str = 'pipx') -> Sandbox:
    """Create one sentinel-marked run root and its owned subtrees."""
    if installer not in ('pipx', 'uv'):
        raise SandboxError(f'unsupported installer: {installer}')
    base = _ensure_base()
    _reap_abandoned(base)
    port = _free_port()
    for _attempt in range(16):
        run_id = uuid.uuid4().hex[:12]
        directory_id = run_id[:RUN_DIRECTORY_DIGITS]
        root = base / directory_id
        try:
            # Creating the name is the claim: another run can take a name this
            # one saw free, and only a root this call created is ever reclaimed.
            root.mkdir()
        except FileExistsError:
            continue
        except OSError as exc:
            raise SandboxError(f'could not create sandbox: {exc}') from exc
        break
    else:
        raise SandboxError('could not allocate a unique sandbox root')

    home = root / 'home'
    # Sibling, never a child: lifecycle-lock validation refuses control state
    # stored inside the data home.
    control = root / 'control'
    sandbox = Sandbox(
        run_id=run_id,
        directory_id=directory_id,
        root=root,
        home=home,
        control=control,
        pipx_home=root / 'pipx',
        bin_dir=root / 'bin',
        # Match the ordinary installation depth, including the hub's nested
        # transfer files; a shorter sibling cache hid Windows path failures.
        models_home=home / 'models',
        workspace=root / 'ws',
        profile=root / 'profile',
        temp=root / 'tmp',
        port=port,
        installer=installer,
    )
    owned_paths = [
        sandbox.home,
        sandbox.control,
        sandbox.pipx_home,
        sandbox.bin_dir,
        sandbox.workspace,
        sandbox.profile / 'Local',
        sandbox.profile / 'Roaming',
        sandbox.temp,
    ]
    owned_paths.append(sandbox.models_home)
    try:
        _lock_run(root, run_id)
        (root / SENTINEL_NAME).write_text(
            json.dumps(
                {
                    'schema': SENTINEL_SCHEMA,
                    'run_id': run_id,
                    'directory_id': directory_id,
                    'canonical_path': str(root.resolve()),
                    'created_by_pid': os.getpid(),
                    'created_at_unix': time.time(),
                    'port': sandbox.port,
                    'retained': retained,
                    'platform': platform.platform(),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding='utf-8',
        )
        for path in owned_paths:
            path.mkdir(parents=True, exist_ok=True)
    except BaseException as exc:
        try:
            _release_run_lock(run_id)
            _discard_incomplete_root(root, directory_id)
        except (OSError, SandboxError) as cleanup_exc:
            raise SandboxError(
                'could not create sandbox and could not reclaim its partial root: '
                f'{cleanup_exc}'
            ) from exc
        raise SandboxError(f'could not create sandbox: {exc}') from exc
    return sandbox


def child_env(
    sandbox: Sandbox,
    *,
    allow_weak_encryption: bool = True,
) -> dict[str, str]:
    """Build a child environment from the allow-list, never by inheritance."""
    env = {
        name: os.environ[name]
        for name in _ALLOWED_AMBIENT
        if name in os.environ
    }
    # A curated PATH: the sandbox bin first, then only the OS directories a
    # process needs to start. No operator Daecore entry point and no agent-host
    # launcher can appear on it.
    system_root = env.get('SystemRoot', r'C:\Windows')
    path_parts = [str(sandbox.bin_dir)]
    if os.name == 'nt':
        path_parts += [
            system_root + r'\System32',
            system_root,
            system_root + r'\System32\Wbem',
            # The Windows job-breakaway broker uses the inbox
            # ``powershell.exe`` + CIM boundary.  This is an operating-system
            # dependency, not an operator executable, so the curated PATH must
            # include its system directory explicitly.
            system_root + r'\System32\WindowsPowerShell\v1.0',
        ]
    else:
        path_parts += ['/usr/bin', '/bin']
    env['PATH'] = os.pathsep.join(path_parts)

    env.update({
        'DAECORE_HOME': str(sandbox.home),
        'DAECORE_MODELS_HOME': str(sandbox.models_home),
        # Never let a disposable verifier home mint into the operator's real OS
        # keychain. Windows DPAPI is the earlier sealed-file tier and remains
        # available under the redirected DAECORE_HOME; other platforms fail
        # closed in the release profile until their isolated strong-backend
        # runner exists.
        'PYTHON_KEYRING_BACKEND': 'keyring.backends.null.Keyring',
        'DAECORE_DAEMON_PORT': str(sandbox.port),
        'PIPX_HOME': str(sandbox.pipx_home),
        'PIPX_BIN_DIR': str(sandbox.bin_dir),
        'UV_TOOL_DIR': str(sandbox.root / 'uv-tools'),
        'UV_TOOL_BIN_DIR': str(sandbox.bin_dir),
        'UV_PYTHON_INSTALL_DIR': str(sandbox.root / 'python'),
        # All three spellings: Windows reads TEMP/TMP, POSIX reads TMPDIR, and
        # a child that finds none of them falls back to `/tmp` — outside the
        # run root, which is the containment this whole environment exists for.
        'TEMP': str(sandbox.temp),
        'TMP': str(sandbox.temp),
        'TMPDIR': str(sandbox.temp),
        # Package caches stay disposable with the run. Sharing mutable pip/uv
        # state made concurrent verifier runs affect each other and gave the
        # persistent tooling root unbounded dependency growth.
        'PIP_CACHE_DIR': str(sandbox.root / 'cache' / 'pip'),
        'UV_CACHE_DIR': str(sandbox.root / 'cache' / 'uv'),
        # Model caches: fastembed and huggingface-hub both consult their own
        # roots, so redirecting only one would leave a warm operator cache able
        # to mask a missing remote asset.
        'HF_HOME': str(sandbox.models_home / 'hf'),
        'HF_HUB_CACHE': str(sandbox.models_home / 'hf' / 'hub'),
        'FASTEMBED_CACHE_PATH': str(sandbox.models_home / 'fastembed'),
        'PYTHONNOUSERSITE': '1',
        'PYTHONIOENCODING': 'utf-8',
        # Agent-host roots. Redirecting the profile alone is not enough: a
        # measured run with only USERPROFILE redirected still detected the
        # operator's real `~/.codex/memories`, so every host root that has a
        # documented override gets one pointing inside the sandbox.
        'CODEX_HOME': str(sandbox.profile / 'codex'),
        'COPILOT_HOME': str(sandbox.profile / 'copilot'),
        'OPENCODE_CONFIG_DIR': str(sandbox.profile / '.config' / 'opencode'),
        'XDG_CONFIG_HOME': str(sandbox.profile / '.config'),
        'XDG_DATA_HOME': str(sandbox.profile / '.local' / 'share'),
        'XDG_STATE_HOME': str(sandbox.profile / '.local' / 'state'),
        'XDG_CACHE_HOME': str(sandbox.profile / '.cache'),
    })
    if allow_weak_encryption:
        env['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'
    if os.name == 'nt':
        home_drive, home_path = os.path.splitdrive(str(sandbox.profile))
        env.update({
            'USERPROFILE': str(sandbox.profile),
            'LOCALAPPDATA': str(sandbox.profile / 'Local'),
            'APPDATA': str(sandbox.profile / 'Roaming'),
            'HOMEDRIVE': home_drive,
            'HOMEPATH': home_path,
        })
    else:
        env.update({
            'HOME': str(sandbox.profile),
            'XDG_STATE_HOME': str(sandbox.control / 'xdg-state'),
            'XDG_CONFIG_HOME': str(sandbox.profile / 'config'),
            'XDG_CACHE_HOME': str(sandbox.profile / 'cache'),
            'XDG_DATA_HOME': str(sandbox.profile / 'data'),
        })
    # Checked after the environment is fully assembled, so it catches a
    # forbidden name arriving from either direction: added to the allow-list
    # above, or written into the explicit block below it.
    forbidden = [
        name for name in ('DAECORE_DAEMON_URL', 'PYTHONPATH')
        if name in env
    ]
    if forbidden:
        raise SandboxError(
            f'child environment carries a forbidden variable: {forbidden}'
        )
    return env


def assert_no_ambient_leak() -> list[str]:
    """Report operator ``DAECORE_*`` variables present in this process.

    Recorded rather than raised: the parent may legitimately run inside a shell
    that exports them. What matters is that none of them reach a child, which
    :func:`child_env` guarantees by construction — this list is the evidence
    that the guarantee was needed.
    """
    return sorted(name for name in os.environ if name.startswith('DAECORE_'))


def write_product_authority(
    sandbox: Sandbox,
    *,
    keep_daemon_running: bool = False,
) -> Path:
    """Persist this run's daemon settings through the product authority.

    The update profile keeps its isolated predecessor resident so the verifier
    exercises the ordinary live update and automatic restart path. Other
    profiles retain Daecore's demand-lived default.
    """
    path = sandbox.home / 'daecore.toml'
    if path.exists():
        raise SandboxError(f'sandbox authority already exists: {path}')
    content = (
        'schema_version = 2\n\n'
        '[setup.daemon]\n'
        f'port = {sandbox.port}\n'
    )
    if keep_daemon_running:
        content += '\n[daemon]\nkeep_running = true\n'
    path.write_text(content, encoding='utf-8')
    return path


def _trusted_root(sandbox: Sandbox) -> Path:
    """Re-read and validate this run's sentinel before any removal."""
    resolved = sandbox.root.resolve(strict=False)
    base = SANDBOX_BASE.resolve(strict=False)
    _validate_existing_base(
        base,
        _windows_user_sid() if os.name == 'nt' else None,
    )
    try:
        relative = resolved.relative_to(base)
    except ValueError as exc:
        raise SandboxError(
            f'refusing to remove a root outside the sandbox base: {resolved}'
        ) from exc
    if len(relative.parts) != 1 or relative.name != sandbox.directory_id:
        raise SandboxError(
            f'refusing to remove a root not owned by this sandbox base: {resolved}'
        )
    sentinel = resolved / SENTINEL_NAME
    if not sentinel.is_file():
        raise SandboxError(f'refusing to remove an unsentinelled root: {resolved}')
    try:
        payload = json.loads(sentinel.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise SandboxError(f'sandbox sentinel is unreadable: {resolved}') from exc
    if payload.get('schema') != SENTINEL_SCHEMA:
        raise SandboxError(f'sandbox sentinel schema is foreign: {resolved}')
    if payload.get('run_id') != sandbox.run_id:
        raise SandboxError(f'sandbox sentinel run id is foreign: {resolved}')
    if payload.get('directory_id') != sandbox.directory_id:
        raise SandboxError(f'sandbox sentinel directory id is foreign: {resolved}')
    if Path(payload.get('canonical_path', '')) != resolved:
        raise SandboxError(
            'sandbox sentinel names a different canonical path; refusing to '
            f'remove {resolved}'
        )
    return resolved


def retain(sandbox: Sandbox) -> None:
    """Mark one proven run root as operator-retained after an unexpected abort."""
    root = _trusted_root(sandbox)
    sentinel = root / SENTINEL_NAME
    try:
        payload = json.loads(sentinel.read_text(encoding='utf-8'))
        payload['retained'] = True
        staged = root / f'.{SENTINEL_NAME}.{uuid.uuid4().hex}.staged'
        staged.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        os.replace(staged, sentinel)
    except (OSError, ValueError) as exc:
        raise SandboxError(f'could not retain sandbox for diagnosis: {root}') from exc


def remove(sandbox: Sandbox) -> None:
    """Remove one sandbox after re-validating its sentinel.

    Errors are ignored during the walk but the result is checked: on Windows a
    process still holding a store under the home makes the removal silently
    partial, and a caller told nothing would leave that debris — and whatever
    is holding it — unreported on the operator's machine.
    """
    root = _trusted_root(sandbox)
    _release_run_lock(sandbox.run_id)
    shutil.rmtree(root, ignore_errors=True)
    if root.exists():
        survivors = sorted(str(p.relative_to(root)) for p in root.rglob('*'))
        raise SandboxError(
            f'sandbox was not fully removed: {root} still holds '
            f'{len(survivors)} entries ({survivors[:5]}); a live child may '
            'still be holding them open'
        )


def interpreter_report(
    sandbox: Sandbox,
    *,
    python: Path | None = None,
) -> dict[str, object]:
    """Prove the installed package, not the checkout, is what imports."""
    probe = (
        'import json, sys, platform, daecore, importlib.metadata as md; '
        'print(json.dumps({'
        '"package_root": daecore.__file__, '
        '"version": md.version("daecore"), '
        '"python_version": platform.python_version(), '
        '"sys_path": sys.path, '
        '"executable": sys.executable}))'
    )
    done = subprocess.run(
        [str(Path(python or sandbox.venv_python)), '-c', probe],
        env=child_env(sandbox),
        cwd=str(sandbox.workspace),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if done.returncode != 0:
        raise SandboxError(
            f'installed interpreter could not import daecore: {done.stderr[-800:]}'
        )
    return json.loads(done.stdout.strip().splitlines()[-1])


def managed_python_root(sandbox: Sandbox) -> Path:
    """Where this sandbox's install keeps its managed Python, worked out independently of it."""
    if os.name == 'nt':
        return sandbox.profile / 'Local' / 'Daecore' / 'python'
    if sys.platform == 'darwin':
        return sandbox.profile / 'Library' / 'Application Support' / 'Daecore' / 'python'
    return sandbox.profile / 'data' / 'daecore' / 'python'


def stable_relay(sandbox: Sandbox) -> Path:
    """The relay script this sandbox's hosts must launch.

    It sits beside the managed Python. A release from before it moved there keeps it in the
    home, and writes nothing beside the Python, so that copy counts only while the other is
    absent: once a newer release has written its own, every host entry must name that one.
    """
    current = managed_python_root(sandbox).parent / 'relay' / 'mcp_relay.py'
    return current if current.is_file() else sandbox.home / 'relay' / 'mcp_relay.py'


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def shadow_free(package_root: str) -> bool:
    """True when the imported package is the installed one, not the checkout."""
    try:
        Path(package_root).resolve().relative_to(repository_root())
    except ValueError:
        return True
    return False


__all__ = [
    'Sandbox',
    'SandboxError',
    'VERIFIER_STATE_ROOT',
    'assert_no_ambient_leak',
    'child_env',
    'create',
    'interpreter_report',
    'owned_daemon_health',
    'port_in_use',
    'remove',
    'repository_root',
    'shadow_free',
    'wait_for_owned_daemon',
    'write_product_authority',
]
