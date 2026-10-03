"""Template rendering — hybrid `{{...}}` / `${...}` substitution.

Render-time parameters use `{{name}}` (resolved at install). Host-time
parameters use `${VAR}` (untouched by render; resolved by the host
runtime — e.g. Claude expands `${CLAUDE_PROJECT_DIR}`).

See the setup rendering contract for parameter classes and authorities.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shlex
import shutil
import sys
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import unquote, urlparse

from daecore.agent_use.constitution import render_constitution
from daecore.paths import relay_script_path


@dataclass(frozen=True)
class RenderParams:
    """Render-time parameter set.

    Built by `build_render_params(...)` from a `SetupConfig` plus
    environment introspection.
    """

    daecore_version: str
    daemon_port: int
    codex_approval_mode: str
    mcp_command: str
    mcp_json_args: str
    daecore_command: str

    @cached_property
    def _mapping(self) -> dict[str, str]:
        """Return the flat string mapping the renderer needs.

        Path values use forward slashes so substitution into JSON templates
        produces valid JSON on Windows (backslashes are invalid escape
        sequences in JSON strings). Windows accepts forward slashes as path
        separators, so the rendered paths remain executable.
        """
        def _fwd(p: str) -> str:
            return p.replace('\\', '/')

        return {
            'daecore_version': self.daecore_version,
            'daemon_port': str(self.daemon_port),
            'codex_approval_mode': self.codex_approval_mode,
            'mcp_command': _fwd(self.mcp_command),
            'mcp_json_args': self.mcp_json_args,
            'daecore_command': _fwd(self.daecore_command),
            'authoring_relay_path': json.dumps(str(relay_script_path())),
            'codex_authoring_command': json.dumps(_authoring_hook_command('codex')),
            'claude_authoring_command': json.dumps(_authoring_hook_command('claude')),
            'continuity_constitution': render_constitution(),
            'constitution_json': json.dumps(
                render_constitution(), ensure_ascii=False,
            ),
        }

    def as_mapping(self) -> dict[str, str]:
        """Return an isolated render mapping without recomputing policy variants."""
        return dict(self._mapping)


def _authoring_hook_command(host: str) -> str:
    """Use the same stable, native-free relay without loading the product CLI.

    A Windows command hook can be launched through cmd, PowerShell or bash.
    Encode only the literal invocation so spaces and shell metacharacters in
    installation paths cannot be reinterpreted by an outer host shell.
    """
    python = Path(_base_python_executable() or sys.executable)
    if python.name.lower() == 'pythonw.exe':
        python = python.with_name('python.exe')  # Hooks require stdin/stdout.
    # A rollback can publish a relay predating hook mode while this host still
    # has its new setup entry. Loading it as a module avoids starting the old
    # relay pump, and an absent entrypoint simply leaves attribution declared.
    bootstrap = (
        "import runpy,sys; from pathlib import Path; "
        "p=Path(sys.argv[1]); "
        "f=runpy.run_path(str(p)).get('authoring_hook_main') if p.is_file() else None; "
        "f(sys.argv[2]) if callable(f) else print('{}')"
    )
    args = [str(python), '-I', '-c', bootstrap, str(relay_script_path()), host]
    if sys.platform == 'win32':
        script = '& ' + ' '.join("'" + value.replace("'", "''") + "'" for value in args)
        encoded = base64.b64encode(script.encode('utf-16le')).decode('ascii')
        return 'powershell.exe -NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand ' + encoded
    return shlex.join(args)


def build_render_params(
    *,
    daecore_version: str,
    daemon_port: int = 7424,
    codex_approval_mode: str = 'approve',
) -> RenderParams:
    """Resolve render-time parameters from runtime + caller-provided values.

    `codex_approval_mode` is the Daecore-config value (`SetupConfig.
    codex_approval_mode`, `[setup.codex] approval_mode` in daecore.toml)
    rendered into every Daecore tool block in the Codex config.toml
    template. The default here mirrors `SetupConfig`'s own default so a
    caller that omits it (e.g. a test building params directly) still
    renders Codex's own interactive-approval default rather than an
    unrelated placeholder value.
    """
    python = _mcp_python_executable(sys.executable)
    mcp_command, mcp_args = _mcp_invocation(python)
    mcp_json_args = _args_literal(mcp_args)
    return RenderParams(
        daecore_version=daecore_version,
        daemon_port=daemon_port,
        codex_approval_mode=codex_approval_mode,
        mcp_command=mcp_command,
        mcp_json_args=mcp_json_args,
        daecore_command=_daecore_cli_command(),
    )


def _mcp_python_executable(executable: str) -> str:
    """Return the Python executable setup should render into MCP configs.

    On Windows, ``python.exe`` is a console executable. MCP stdio bridges are
    intentionally long-lived for the host session, so rendering ``python.exe``
    can leave a visible terminal window open under GUI-launched hosts.
    Use only a base ``pythonw.exe``: the venv GUI redirector can show an error
    dialog before Python runs. A host cannot supply our no-window flags.
    Non-Windows runtimes keep ``sys.executable``.
    """
    if sys.platform != 'win32':
        return executable

    path = Path(executable)
    from daecore.relay import venv_base_python

    if path.parent.name.lower() == 'scripts' or (path.parent.parent / 'pyvenv.cfg').exists():
        base = venv_base_python(path.parent.parent)
        if base is None:
            raise RuntimeError('Cannot configure the MCP relay: repair the venv base interpreter in pyvenv.cfg.')
        path = base
    pythonw = path.with_name('pythonw.exe')
    if pythonw.is_file():
        return str(pythonw.resolve())
    raise RuntimeError('Cannot configure the MCP relay: the base pythonw.exe is unavailable; repair the Python installation.')


def _base_python_executable() -> str | None:
    """Return an interpreter OUTSIDE the active venv, if one is resolvable.

    The MCP relay must launch from a STABLE NON-VENV interpreter: the detached
    updater's ``stop_venv_processes`` force-kills every process whose
    ExecutablePath lives under the venv root, so a venv-launched relay is swept
    mid-update and the host does not auto-reconnect. The venv's base interpreter
    (``sys._base_executable`` / ``base_prefix``) lives outside the venv, so it
    survives the sweep -- the detached updater already runs under that
    interpreter successfully.

    Returns None when the runtime is not a venv (base == prefix) or the base
    interpreter cannot be located. Windows rendering still requires a base
    windowless interpreter; only POSIX may fall back to a package launcher.
    """
    base_prefix = getattr(sys, 'base_prefix', sys.prefix)
    if Path(base_prefix).resolve() == Path(sys.prefix).resolve():
        return None  # not a venv -> no sweep to escape

    cand = getattr(sys, '_base_executable', None)
    if cand and Path(cand).is_file():
        return _mcp_python_executable(str(cand))

    name = 'python.exe' if sys.platform == 'win32' else 'python3'
    fallback = Path(base_prefix) / ('' if sys.platform == 'win32' else 'bin') / name
    if fallback.is_file():
        return _mcp_python_executable(str(fallback))
    return None


def _mcp_invocation(python_executable: str) -> tuple[str, list[str]]:
    """Return the MCP relay command/args rendered into host configs.

    Preferred path: a STABLE NON-VENV interpreter running the native-free relay
    script by absolute path. The relay imports zero ``daecore`` and zero
    third-party packages, so (a) ``stop_venv_processes`` cannot sweep it (it runs
    outside the venv) and (b) it never file-locks a venv ``.pyd``, so
    ``pipx install --force`` can replace the venv during ``daecore update``
    without the host needing a manual ``/mcp`` reconnect.

    The relay is invoked by SCRIPT PATH (not ``-m daecore...``) precisely because
    the non-venv interpreter cannot import ``daecore`` -- the standalone script
    needs no package on the path. That path is the STABLE, version-independent
    ``relay_script_path()`` (``<home>/relay/mcp_relay.py``) -- NEVER the
    versioned runtime copy ``_resolve_relay_path`` locates, which the
    side-by-side updater's ordinary GC can sweep once that runtime is no
    longer current, leaving a wired host with a dangling script path ("cannot connect to Daecore MCP
    server"). ``_resolve_relay_path`` still decides WHETHER a relay ships in
    this runtime at all (the feature-detection gate below); once it says yes,
    the arg baked into the config is always the stable path. Runtime custody
    (``daecore.daemon.runtime.publish_relay``) publishes that stable copy:
    ``daecore setup`` before any host file references it, and the candidate's
    journaled update transaction before every runtime flip, restoring the
    predecessor copy when it rolls back.

    On POSIX, a non-venv install or unresolvable base interpreter falls back to
    the installed ``daecore-mcp`` console script, then the Python-module launcher.
    Windows requires the stable relay and base ``pythonw.exe``; a host cannot
    supply no-window flags for a console fallback.
    """
    relay = _resolve_relay_path()
    base_python = _base_python_executable()
    if sys.platform == 'win32':
        if relay is None:
            raise RuntimeError('Cannot configure a windowless MCP relay: repair the missing relay script.')
        return _mcp_python_executable(base_python or python_executable), [str(relay_script_path())]
    if relay is not None and base_python is not None:
        return base_python, [str(relay_script_path())]

    command = _console_script('daecore-mcp')
    if command:
        return command, []
    return python_executable, ['-m', 'daecore.scripts.mcp_launcher']


def _daecore_cli_command() -> str:
    """Return the installed Daecore CLI command rendered into daemon hooks
    (``DAECORE_CLI``).

    The rendered value is baked into host configs and compared against them
    on every later plan, so it must be a single spelling that is stable
    across runtime promotions AND across the contexts that can render it
    (pipx-stub CLI, daemon-side refreshes, source checkouts). Resolution:

    1. The pipx seed venv's ``daecore`` script — exact via the stub's
       ``DAECORE_SEED_VENV`` breadcrumb, else derived from the pipx layout
       around ``daecore`` on PATH. The seed script re-resolves
       ``runtime/current`` on every invocation (``_daecore_entry.py``), so
       it survives every flip, and canonicalising every context onto it
       keeps renders from flip-flopping between equivalent spellings.
    2. Venv-relative resolution — only when this process is NOT running
       under the managed ``runtime/`` root: a plain venv install's own
       script is stable, but a versioned ``runtime/daecore-<ver>/`` script
       is exactly what the side-by-side updater's ordinary GC later
       sweeps.
    3. The bare name, resolved by PATH at hook runtime.
    """
    stable = _stable_daecore_console_script()
    if stable:
        return stable
    if not _under_managed_runtime_root(Path(sys.executable)):
        venv_relative = _console_script('daecore')
        if venv_relative:
            return venv_relative
    return 'daecore'


def _stable_daecore_console_script() -> str | None:
    """Resolve ``DAECORE_CLI`` to the pipx seed's ``daecore`` script, if resolvable.

    ``DAECORE_SEED_VENV`` is set by the pipx entry stub (``_daecore_entry.py``)
    when it re-execs into a versioned runtime and is the exact answer. It is
    absent in every process the stub did not launch — the daemon (spawned
    with the runtime python directly), source checkouts, tests — so those
    contexts derive the same script structurally: ``daecore`` on PATH is the
    pipx bin shim, and pipx's documented layout puts the seed venv at
    ``<PIPX_HOME>/venvs/daecore`` beside ``<PIPX_HOME>/bin``. Both routes
    return the SAME path on a pipx-managed install; a PATH hit that lies
    under the managed ``runtime/`` root is rejected rather than baked.
    Returns None when no route resolves (non-pipx installs).
    """
    seed = os.environ.get('DAECORE_SEED_VENV', '').strip()
    if seed:
        script = _console_script_at(Path(seed), 'daecore')
        if script:
            return script
    on_path = shutil.which('daecore')
    if not on_path:
        return None
    shim = Path(on_path)
    if _under_managed_runtime_root(shim):
        return None
    # PIPX_HOME and PIPX_BIN_DIR are independent. Prefer the authoritative
    # home; the layout guess is harmless because the script must exist.
    pipx_home = os.environ.get('PIPX_HOME', '').strip()
    seed_root = (
        Path(pipx_home).expanduser() / 'venvs' / 'daecore'
        if pipx_home
        else shim.parent.parent / 'venvs' / 'daecore'
    )
    seed_script = _console_script_at(seed_root, 'daecore')
    return seed_script or str(shim)


def _under_managed_runtime_root(path: Path) -> bool:
    """True when ``path`` lives inside the side-by-side ``runtime/`` root.

    Anything under it is a versioned, GC-able venv that must never be baked
    into a host config.
    """
    from daecore.paths import home

    try:
        return path.resolve().is_relative_to((home() / 'runtime').resolve())
    except OSError:
        return False


def _console_script_at(venv_root: Path, name: str) -> str | None:
    """Resolve an installed console script under an EXPLICIT venv root.

    Sibling of ``_console_script`` (which always derives its root from
    ``sys.executable``) -- needed because the stable pipx seed is a
    DIFFERENT venv than the one this process is currently running under.
    """
    suffixes = ['.exe', '.cmd', '.bat', ''] if sys.platform == 'win32' else ['']
    scripts_dir = venv_root / ('Scripts' if sys.platform == 'win32' else 'bin')
    for suffix in suffixes:
        candidate = scripts_dir / f'{name}{suffix}'
        if candidate.is_file():
            return str(candidate)
    return None


def _console_script(name: str) -> str | None:
    """Resolve an installed console script, preferring the active runtime."""
    suffixes = ['.exe', '.cmd', '.bat', ''] if sys.platform == 'win32' else ['']
    scripts_dir = Path(sys.executable).resolve().parent
    for suffix in suffixes:
        candidate = scripts_dir / f'{name}{suffix}'
        if candidate.is_file():
            return str(candidate)
    return shutil.which(name)


def _args_literal(args: list[str]) -> str:
    """Render an argument list as JSON, which is also valid TOML syntax."""
    return json.dumps(args)


def references_stable_relay(rendered_text: str) -> bool:
    """True when `rendered_text` -- an already-rendered template body -- launches
    the MCP relay via the stable path (`relay_script_path()`).

    `_mcp_invocation` bakes `relay_script_path()` into `mcp_json_args` /
    `codex_args` only on the relay branch (a packaged relay script AND a
    resolvable non-venv base interpreter -- see its own docstring);
    otherwise it falls back to the console script or the `-m` launcher and
    the stable path never appears in rendered output. Building the needle
    with the same `json.dumps` escaping `_args_literal` uses means this
    matches byte-for-byte what got rendered, on both platforms, without
    re-deriving the branch condition from scratch. Lets a caller holding one
    already-built `PlanItem.template_text` ask "does this item's config
    launch the relay" precisely, without assuming which hosts happen to
    embed it -- `daecore.setup.cli` uses this to decide which planned writes
    a failed relay provisioning must block.
    """
    needle = json.dumps(str(relay_script_path()))
    return needle in rendered_text


def _resolve_relay_path() -> str | None:
    """Return absolute path to the native-free MCP relay script, or None.

    The relay (``daecore.relay``) is launched by a non-venv
    interpreter via this absolute SCRIPT PATH (not ``-m``), because that
    interpreter cannot import the ``daecore`` package. Resolution is runtime
    custody's rule for the relay hosts must launch (the selected runtime's,
    else the running package's), the same file setup publishes.

    Returns None (rather than raising) when the relay cannot be located so the
    caller falls back to the installed console script or module launcher.
    """
    from daecore.daemon import runtime

    try:
        return str(runtime.selected_relay_source())
    except runtime.RuntimeCustodyError:
        return None


def editable_project_location(dist_name: str = 'daecore') -> Path | None:
    """Return editable project path for the active install, if any."""
    try:
        dist = distribution(dist_name)
    except PackageNotFoundError:
        return None
    text = dist.read_text('direct_url.json')
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    dir_info = data.get('dir_info')
    if not isinstance(dir_info, dict) or not dir_info.get('editable'):
        return None
    url = data.get('url')
    if not isinstance(url, str):
        return None
    parsed = urlparse(url)
    if parsed.scheme != 'file':
        return None
    path = unquote(parsed.path)
    if parsed.netloc:
        path = f"//{parsed.netloc}{path}"
    if sys.platform == 'win32' and path.startswith('/') and len(path) >= 3 and path[2] == ':':
        path = path[1:]
    return Path(path)


def source_tree_project_location(package_name: str = 'daecore') -> Path | None:
    """Return the project root when the package is imported from `<repo>/src`."""
    try:
        module = import_module(package_name)
    except ModuleNotFoundError:
        return None
    module_file = getattr(module, '__file__', None)
    if not module_file:
        return None
    package_dir = Path(module_file).resolve().parent
    src_dir = package_dir.parent
    root = src_dir.parent
    if src_dir.name != 'src':
        return None
    if not (root / 'pyproject.toml').is_file():
        return None
    expected = root / 'src' / package_name
    try:
        if expected.resolve() != package_dir:
            return None
    except OSError:
        return None
    return root


def runtime_project_location(dist_name: str = 'daecore') -> Path | None:
    """Return the live project root for editable or source-backed runtimes."""
    return editable_project_location(dist_name) or source_tree_project_location(dist_name)


# {{name}} render placeholder, distinct from ${VAR} host-time references.
_RENDER_RE = re.compile(r'\{\{\s*(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\}\}')


def render(template: str, params: RenderParams) -> str:
    """Substitute the setup template's declared ``{{name}}`` placeholders."""
    mapping = params.as_mapping()

    def repl(match: re.Match[str]) -> str:
        name = match.group('name')
        if name not in mapping:
            return match.group(0)  # leave unknown placeholders intact
        return mapping[name]

    return _RENDER_RE.sub(repl, template)
