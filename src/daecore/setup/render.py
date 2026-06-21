"""Template rendering — hybrid `{{...}}` / `${...}` substitution.

Render-time parameters use `{{name}}` (resolved at install). Host-time
parameters use `${VAR}` (untouched by render; resolved by the host
runtime — e.g. Claude expands `${CLAUDE_PROJECT_DIR}`).

See the setup rendering contract for parameter classes and authorities.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import dataclass
from importlib import import_module, resources
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import unquote, urlparse

from daecore.config.schema import DEFAULT_EMBED_MODEL, DEFAULT_RERANKER_MODEL


@dataclass(frozen=True)
class RenderParams:
    """Render-time parameter set.

    Built by `build_render_params(...)` from a `SetupConfig` plus
    environment introspection.
    """

    python_executable: str
    launcher_path: str
    config_path: str
    daecore_version: str
    daemon_port: int
    daemon_bind_host: str
    embed_model: str
    reranker_model: str
    lora_onnx_dir: str
    lora_reranker_dir: str
    codex_command: str
    codex_args: str
    mcp_command: str
    mcp_json_args: str
    daecore_command: str
    daecore_root: str = ''

    def as_mapping(self) -> dict[str, str]:
        """Return the flat string mapping the renderer needs.

        Path values use forward slashes so substitution into JSON templates
        produces valid JSON on Windows (backslashes are invalid escape
        sequences in JSON strings). Windows accepts forward slashes as path
        separators, so the rendered paths remain executable.
        """
        def _fwd(p: str) -> str:
            return p.replace('\\', '/')

        return {
            'python_executable': _fwd(self.python_executable),
            'launcher_path': _fwd(self.launcher_path),
            'config_path': _fwd(self.config_path),
            'daecore_version': self.daecore_version,
            'daemon_port': str(self.daemon_port),
            'daemon_bind_host': self.daemon_bind_host,
            'embed_model': self.embed_model,
            'reranker_model': self.reranker_model,
            'lora_onnx_dir': _fwd(self.lora_onnx_dir),
            'lora_reranker_dir': _fwd(self.lora_reranker_dir),
            'codex_command': _fwd(self.codex_command),
            'codex_args': self.codex_args,
            'mcp_command': _fwd(self.mcp_command),
            'mcp_json_args': self.mcp_json_args,
            'daecore_command': _fwd(self.daecore_command),
            'daecore_root': _fwd(self.daecore_root),
        }


def build_render_params(
    *,
    daecore_version: str,
    daemon_port: int = 7424,
    daemon_bind_host: str = '127.0.0.1',
    embed_model: str = DEFAULT_EMBED_MODEL,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    lora_onnx_dir: str = '',
    lora_reranker_dir: str = '',
    config_path: str = '',
    daecore_root: str = '',
) -> RenderParams:
    """Resolve render-time parameters from runtime + caller-provided values."""
    python = _mcp_python_executable(sys.executable)
    launcher = _resolve_launcher_path()
    mcp_command, mcp_args = _mcp_invocation(python)
    codex_args = _args_literal(mcp_args)
    mcp_json_args = _args_literal(mcp_args)
    return RenderParams(
        python_executable=python,
        launcher_path=launcher,
        config_path=config_path,
        daecore_version=daecore_version,
        daemon_port=daemon_port,
        daemon_bind_host=daemon_bind_host,
        embed_model=embed_model,
        reranker_model=reranker_model,
        lora_onnx_dir=lora_onnx_dir,
        lora_reranker_dir=lora_reranker_dir,
        codex_command=mcp_command,
        codex_args=codex_args,
        mcp_command=mcp_command,
        mcp_json_args=mcp_json_args,
        daecore_command=_daecore_cli_command(),
        daecore_root=daecore_root,
    )


def _mcp_python_executable(executable: str) -> str:
    """Return the Python executable setup should render into MCP configs.

    On Windows, ``python.exe`` is a console executable. MCP stdio bridges are
    intentionally long-lived for the host session, so rendering ``python.exe``
    can leave a visible terminal window open under GUI-launched hosts. The
    sibling ``pythonw.exe`` keeps the same environment semantics without
    opening a console window. Non-Windows runtimes keep ``sys.executable``.
    """
    if sys.platform != 'win32':
        return executable

    path = Path(executable)
    if path.name.lower() != 'python.exe':
        return executable

    pythonw = path.with_name('pythonw.exe')
    if pythonw.is_file():
        return str(pythonw)
    return executable


def _base_python_executable() -> str | None:
    """Return an interpreter OUTSIDE the active venv, if one is resolvable.

    The MCP relay must launch from a STABLE NON-VENV interpreter: the detached
    updater's ``stop_venv_processes`` force-kills every process whose
    ExecutablePath lives under the venv root, so a venv-launched relay is swept
    mid-update and the host does not auto-reconnect. The venv's base interpreter
    (``sys._base_executable`` / ``base_prefix``) lives outside the venv, so it
    survives the sweep. Mirrors ``update_commands._base_python`` -- the detached
    updater already runs under that interpreter successfully.

    Returns None when the runtime is not a venv (base == prefix) or the base
    interpreter cannot be located; the caller then falls back to the venv
    launcher (correct on non-venv installs, where there is no sweep to dodge).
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
    needs no package on the path.

    Fallback (non-venv install, or base interpreter unresolvable): the installed
    ``daecore-mcp`` console script, then the Python-module launcher. Those re-lock
    the native backend but there is no sweep to dodge in a non-venv install.
    """
    relay = _resolve_relay_path()
    base_python = _base_python_executable()
    if relay is not None and base_python is not None:
        return base_python, [relay]

    command = _console_script('daecore-mcp')
    if command:
        return command, []
    return python_executable, ['-m', 'daecore.scripts.mcp_launcher']


def _codex_mcp_invocation(python_executable: str) -> tuple[str, str]:
    """Return command/args rendered into Codex config.toml."""
    command, args = _mcp_invocation(python_executable)
    return command, _args_literal(args)


def _daecore_cli_command() -> str:
    """Return the installed Daecore CLI command rendered into daemon hooks."""
    return _console_script('daecore') or 'daecore'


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


def _resolve_launcher_path() -> str:
    """Return absolute path to the MCP auto-spawn launcher script.

    Resolution order: `daecore.scripts.mcp_launcher` package resource
    (wheel install) first, then the legacy `daecore.scripts/...` path
    for older installs, finally the source-tree
    `<repo>/scripts/mcp_launcher.py` for dev checkouts.

    Returned string is OS-native. Raises `FileNotFoundError` if all
    three locations miss — this is fatal because Codex config.toml
    will be unusable without an absolute path baked in at install time.
    """
    for module_name in ('daecore.scripts', 'daecore'):
        try:
            ref = resources.files(module_name).joinpath(
                'mcp_launcher.py' if module_name == 'daecore.scripts'
                else 'scripts/mcp_launcher.py'
            )
            if ref.is_file():
                return str(Path(str(ref)).resolve())
        except (ModuleNotFoundError, AttributeError, FileNotFoundError):
            continue

    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / 'scripts' / 'mcp_launcher.py'
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        'Could not locate mcp_launcher.py — not in package data, not in source tree.',
    )


def _resolve_relay_path() -> str | None:
    """Return absolute path to the native-free MCP relay script, or None.

    The relay (``daecore.scripts.mcp_relay``) is launched by a non-venv
    interpreter via this absolute SCRIPT PATH (not ``-m``), because that
    interpreter cannot import the ``daecore`` package. Mirrors
    ``_resolve_launcher_path``'s package-data-then-source-tree resolution.

    Returns None (rather than raising) when the relay cannot be located so the
    caller falls back to the venv launcher — the relay path is an enhancement,
    not a hard install prerequisite like the Codex launcher path.
    """
    try:
        ref = resources.files('daecore.scripts').joinpath('mcp_relay.py')
        if ref.is_file():
            return str(Path(str(ref)).resolve())
    except (ModuleNotFoundError, AttributeError, FileNotFoundError):
        pass

    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / 'src' / 'daecore' / 'scripts' / 'mcp_relay.py'
        if candidate.is_file():
            return str(candidate)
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
    """Substitute `{{name}}` placeholders; leave `${VAR}` references intact."""
    mapping = params.as_mapping()

    def repl(match: re.Match[str]) -> str:
        name = match.group('name')
        if name not in mapping:
            return match.group(0)  # leave unknown placeholders intact
        return mapping[name]

    return _RENDER_RE.sub(repl, template)
