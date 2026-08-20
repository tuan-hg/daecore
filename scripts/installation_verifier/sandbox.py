"""A state-hermetic sandbox for exercising an installed Daecore.

"Hermetic" here means isolated from the operator's state, not isolated from the
network: a verifier run may download a model, but it may not read, write or
adopt anything the operator owns. That distinction is the whole design. Every
writable path a scenario touches belongs to one run root, every child process
environment is built from an allow-list rather than inherited, and cleanup
refuses any target that does not carry this run's sentinel.

The allow-list is not defensive decoration. Measured on the development host,
an ordinary shell already exports ``DAECORE_BANNER``, ``DAECORE_SALIENCE_ENABLED``
and ``DAECORE_MCP_RATE_LIMIT_PER_MIN``; inheriting those would silently change
what the run proves, and inheriting ``DAECORE_HOME`` would point a scenario at
the operator's real installation.

Two platform details are load-bearing rather than incidental:

* the control root is a **sibling** of the Daecore home, never a child, because
  lifecycle-lock validation rejects control state stored inside the data home;
* ``PIPX_HOME`` keeps pipx's real ``pipx/venvs/<package>`` shape, because the
  updater uses that structural identity to recognise a first managed-runtime
  migration.

``DAECORE_DAEMON_URL`` is never set. It bypasses daemon ownership checks, and a
run that set it could not tell its own daemon from someone else's.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

SENTINEL_NAME = '.daecore-verifier-sentinel.json'
SENTINEL_SCHEMA = 'daecore.installation-verifier-sandbox.v1'

# Short because managed-runtime paths nest deeply and Windows still enforces
# MAX_PATH for many APIs; a sandbox under the default temp root overflows it.
# One name for both platforms so a test can redirect it and actually be
# redirected — patching only the Windows spelling left POSIX runs building
# sandboxes under a hardcoded `/tmp/dt`.
SANDBOX_BASE = Path('C:/dt') if os.name == 'nt' else Path('/tmp/dt')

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
)


class SandboxError(RuntimeError):
    """The sandbox could not be created, trusted, or removed."""


@dataclass(frozen=True)
class Sandbox:
    """One run's owned filesystem, environment, and process identities."""

    run_id: str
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

    @property
    def daecore_exe(self) -> Path:
        suffix = '.exe' if os.name == 'nt' else ''
        return self.bin_dir / f'daecore{suffix}'

    @property
    def mcp_exe(self) -> Path:
        suffix = '.exe' if os.name == 'nt' else ''
        return self.bin_dir / f'daecore-mcp{suffix}'

    @property
    def venv_python(self) -> Path:
        if os.name == 'nt':
            return self.pipx_home / 'venvs' / 'daecore' / 'Scripts' / 'python.exe'
        return self.pipx_home / 'venvs' / 'daecore' / 'bin' / 'python'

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


def _discard_incomplete_root(root: Path, run_id: str) -> None:
    """Remove only the unique child this failed create call just allocated."""
    resolved = root.resolve(strict=False)
    base = SANDBOX_BASE.resolve(strict=False)
    if resolved.parent != base or resolved.name != run_id:
        raise SandboxError(
            f'refusing to clean an incomplete root outside the sandbox base: {resolved}'
        )
    if resolved.exists():
        shutil.rmtree(resolved)
    if resolved.exists():
        raise SandboxError(f'incomplete sandbox could not be removed: {resolved}')


def create() -> Sandbox:
    """Create one sentinel-marked run root and its owned subtrees."""
    run_id = uuid.uuid4().hex[:12]
    root = SANDBOX_BASE / run_id
    if root.exists():
        raise SandboxError(f'sandbox root already exists: {root}')

    home = root / 'home'
    # Sibling, never a child: lifecycle-lock validation refuses control state
    # stored inside the data home.
    control = root / 'control'
    sandbox = Sandbox(
        run_id=run_id,
        root=root,
        home=home,
        control=control,
        pipx_home=root / 'pipx',
        bin_dir=root / 'bin',
        models_home=root / 'models',
        workspace=root / 'ws',
        profile=root / 'profile',
        temp=root / 'tmp',
        port=_free_port(),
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
        root.mkdir(parents=True, exist_ok=False)
        (root / SENTINEL_NAME).write_text(
            json.dumps(
                {
                    'schema': SENTINEL_SCHEMA,
                    'run_id': run_id,
                    'canonical_path': str(root.resolve()),
                    'created_by_pid': os.getpid(),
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
            _discard_incomplete_root(root, run_id)
        except (OSError, SandboxError) as cleanup_exc:
            raise SandboxError(
                'could not create sandbox and could not reclaim its partial root: '
                f'{cleanup_exc}'
            ) from exc
        raise SandboxError(f'could not create sandbox: {exc}') from exc
    return sandbox


def child_env(sandbox: Sandbox) -> dict[str, str]:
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
        ]
    else:
        path_parts += ['/usr/bin', '/bin']
    env['PATH'] = os.pathsep.join(path_parts)

    env.update({
        'DAECORE_HOME': str(sandbox.home),
        'DAECORE_MODELS_HOME': str(sandbox.models_home),
        # Mandatory encryption with the machine-derived tier explicitly
        # authorized. The alternative reaches the operator's OS keychain, which
        # no environment variable can redirect — so this run records
        # integration-only key-storage evidence and never claims the DPAPI
        # proof a release profile requires.
        'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': '1',
        'DAECORE_DAEMON_PORT': str(sandbox.port),
        'PIPX_HOME': str(sandbox.pipx_home),
        'PIPX_BIN_DIR': str(sandbox.bin_dir),
        # All three spellings: Windows reads TEMP/TMP, POSIX reads TMPDIR, and
        # a child that finds none of them falls back to `/tmp` — outside the
        # run root, which is the containment this whole environment exists for.
        'TEMP': str(sandbox.temp),
        'TMP': str(sandbox.temp),
        'TMPDIR': str(sandbox.temp),
        # Package caches, pinned inside the run root. Left unset, an installer
        # resolves its own default and a measured run wrote a `pip/` cache tree
        # into the repository root. Both families are named because the updater
        # prefers uv when it is available, and clearing only one is insufficient.
        'PIP_CACHE_DIR': str(sandbox.root / 'cache' / 'pip'),
        'UV_CACHE_DIR': str(sandbox.root / 'cache' / 'uv'),
        # Model caches: fastembed and huggingface-hub both consult their own
        # roots, so redirecting only one would leave a warm operator cache able
        # to mask a missing remote asset.
        'HF_HOME': str(sandbox.models_home / 'hf'),
        'HUGGINGFACE_HUB_CACHE': str(sandbox.models_home / 'hf' / 'hub'),
        'FASTEMBED_CACHE_PATH': str(sandbox.models_home / 'fastembed'),
        'PYTHONNOUSERSITE': '1',
        'PYTHONIOENCODING': 'utf-8',
        # Agent-host roots. Redirecting the profile alone is not enough: a
        # measured run with only USERPROFILE redirected still detected the
        # operator's real `~/.codex/memories`, so every host root that has a
        # documented override gets one pointing inside the sandbox.
        'CODEX_HOME': str(sandbox.profile / 'codex'),
    })
    if os.name == 'nt':
        env.update({
            'USERPROFILE': str(sandbox.profile),
            'LOCALAPPDATA': str(sandbox.profile / 'Local'),
            'APPDATA': str(sandbox.profile / 'Roaming'),
            'HOMEDRIVE': 'C:',
            'HOMEPATH': str(sandbox.profile)[2:],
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


def _trusted_root(sandbox: Sandbox) -> Path:
    """Re-read and validate this run's sentinel before any removal."""
    resolved = sandbox.root.resolve(strict=False)
    base = SANDBOX_BASE.resolve(strict=False)
    try:
        relative = resolved.relative_to(base)
    except ValueError as exc:
        raise SandboxError(
            f'refusing to remove a root outside the sandbox base: {resolved}'
        ) from exc
    if len(relative.parts) != 1 or relative.name != sandbox.run_id:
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
    if Path(payload.get('canonical_path', '')) != resolved:
        raise SandboxError(
            'sandbox sentinel names a different canonical path; refusing to '
            f'remove {resolved}'
        )
    return resolved


def remove(sandbox: Sandbox) -> None:
    """Remove one sandbox after re-validating its sentinel.

    Errors are ignored during the walk but the result is checked: on Windows a
    process still holding a store under the home makes the removal silently
    partial, and a caller told nothing would leave that debris — and whatever
    is holding it — unreported on the operator's machine.
    """
    root = _trusted_root(sandbox)
    shutil.rmtree(root, ignore_errors=True)
    if root.exists():
        survivors = sorted(str(p.relative_to(root)) for p in root.rglob('*'))
        raise SandboxError(
            f'sandbox was not fully removed: {root} still holds '
            f'{len(survivors)} entries ({survivors[:5]}); a live child may '
            'still be holding them open'
        )


def interpreter_report(sandbox: Sandbox) -> dict[str, object]:
    """Prove the installed package, not the checkout, is what imports."""
    probe = (
        'import json, sys, daecore, importlib.metadata as md; '
        'print(json.dumps({'
        '"package_root": daecore.__file__, '
        '"version": md.version("daecore"), '
        '"sys_path": sys.path, '
        '"executable": sys.executable}))'
    )
    done = subprocess.run(
        [str(sandbox.venv_python), '-c', probe],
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
    'assert_no_ambient_leak',
    'child_env',
    'create',
    'interpreter_report',
    'port_in_use',
    'remove',
    'repository_root',
    'shadow_free',
]
