"""Template rendering — hybrid `{{...}}` / `${...}` substitution.

Render-time parameters use `{{name}}` (resolved at install). Host-time
parameters use `${VAR}` (untouched by render; resolved by the host
runtime — e.g. Claude expands `${CLAUDE_PROJECT_DIR}`).

See the setup rendering contract for parameter classes and authorities.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import unquote, urlparse

from daecore.agent_use.constitution import render_constitution
from daecore.agent_use.features import CORE_FEATURES, AgentFeatures
from daecore.config import SetupConfig
from daecore.relay_payload import RelayCommand
from daecore.relay_support.spawn_broker import find_executable


class RelayConfigurationError(RuntimeError):
    """Setup cannot produce a usable host connection for this installation."""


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
    features: AgentFeatures = CORE_FEATURES
    native_selection: RelayCommand | None = None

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

        command = _fwd(self.mcp_command)
        args = json.loads(self.mcp_json_args)
        daemon_port = str(self.daemon_port)
        cli = _fwd(self.daecore_command)
        entry = {'command': command, 'args': args,
                 'env': {'DAECORE_CLI': cli, 'DAECORE_DAEMON_PORT': daemon_port}}
        return {
            'daecore_version': self.daecore_version,
            'daemon_port': daemon_port,
            'codex_approval_mode': self.codex_approval_mode,
            'mcp_command': command,
            'mcp_json_args': self.mcp_json_args,
            'mcp_json_command': json.dumps([command, *args], ensure_ascii=False),
            'mcp_entry_json': json.dumps(entry, ensure_ascii=False, indent=2),
            'daecore_command': cli,
            'continuity_constitution': render_constitution(),
            'constitution_json': json.dumps(
                render_constitution(), ensure_ascii=False,
            ),
        }

    def as_mapping(self) -> dict[str, str]:
        """Return an isolated render mapping without recomputing policy variants."""
        return dict(self._mapping)


def build_render_params(
    *,
    daecore_version: str,
    daemon_port: int = SetupConfig.daemon_port,
    codex_approval_mode: str = SetupConfig.codex_approval_mode,
    features: AgentFeatures | None = None,
) -> RenderParams:
    """Resolve render-time parameters from runtime + caller-provided values.

    `codex_approval_mode` is the Daecore-config value (`SetupConfig.
    codex_approval_mode`, `[setup.codex] approval_mode` in daecore.toml)
    rendered into every Daecore tool block in the Codex config.toml
    template. Omitted values use `SetupConfig`'s catalogue defaults.
    """
    from daecore.classifier.installation import installed
    from daecore.daemon import runtime

    features = features if features is not None else AgentFeatures(classifier_installed=installed())
    try:
        selection = runtime.selected_native_relay()
    except runtime.RuntimeCustodyError as exc:
        raise RelayConfigurationError(f'Cannot verify the agent connection. Run daecore update. {exc}') from exc
    # Renderers can preview a registration before activation. Applying one
    # requires an independently verified selection in the approved plan.
    mcp_command, *mcp_args = selection.command if selection else runtime.native_relay_command()
    mcp_json_args = json.dumps(mcp_args)
    return RenderParams(
        daecore_version=daecore_version,
        daemon_port=daemon_port,
        codex_approval_mode=codex_approval_mode,
        mcp_command=mcp_command,
        mcp_json_args=mcp_json_args,
        daecore_command=_daecore_cli_command(),
        features=features,
        native_selection=selection,
    )


def _daecore_cli_command() -> str:
    """Return the installed Daecore CLI command rendered into daemon hooks
    (``DAECORE_CLI``).

    The rendered value is baked into host configs and compared against them
    on every later plan, so it must be a single spelling that is stable
    across runtime promotions AND across the contexts that can render it
    (tool launcher, daemon-side refreshes, source checkouts). Resolution:

    1. The uv/pipx seed's ``daecore`` script — exact via the validated
       ``DAECORE_SEED_VENV`` breadcrumb, else resolved from the PATH
       launcher's interpreter and installer receipt. The seed re-resolves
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
    """Resolve a persistent tool launcher without assuming installer directories.

    The validated handoff wins over PATH, so invoking a chosen installer's
    command explicitly can switch host bindings despite an older PATH entry.
    A managed runtime path is never baked into host files: ordinary runtime
    cleanup would remove it. Other installation layouts keep their PATH command.
    """
    from daecore.daemon.runtime import recorded_seed_venv, seed_launcher_from_path

    seed = recorded_seed_venv()
    if seed:
        script = _console_script_at(Path(seed), 'daecore')
        if script:
            return script
    on_path = find_executable('daecore')
    if not on_path:
        return None
    shim = Path(on_path)
    if _under_managed_runtime_root(shim):
        return None
    seed_script = seed_launcher_from_path(shim)
    return str(seed_script or shim)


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
    return find_executable(name)


def references_stable_relay(rendered_text: str) -> bool:
    """Both the registrations and the manual connection guide carry the private directory."""
    from daecore.daemon import runtime

    return json.dumps(runtime.native_relay_command()[-1]) in rendered_text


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
        if name == 'agent_capability_summary':
            from daecore.agent_use.capabilities import (
                build_adoption_snapshot,
                render_compact_capability_summary,
            )

            return render_compact_capability_summary(build_adoption_snapshot(features=params.features))
        if name not in mapping:
            return match.group(0)  # leave unknown placeholders intact
        return mapping[name]

    return _RENDER_RE.sub(repl, template)
