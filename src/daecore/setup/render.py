"""Template rendering — hybrid `{{...}}` / `${...}` substitution.

Render-time parameters use `{{name}}` (resolved at install). Host-time
parameters use `${VAR}` (untouched by render; resolved by the host
runtime — e.g. Claude expands `${CLAUDE_PROJECT_DIR}`).

See design pin §4 for the parameter classes and their authorities.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from importlib import resources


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
            'daecore_root': _fwd(self.daecore_root),
        }


def build_render_params(
    *,
    daecore_version: str,
    daemon_port: int = 7424,
    daemon_bind_host: str = '127.0.0.1',
    embed_model: str = 'BAAI/bge-base-en-v1.5',
    reranker_model: str = 'jinaai/jina-reranker-v1-turbo-en',
    lora_onnx_dir: str = '',
    lora_reranker_dir: str = '',
    config_path: str = '',
    daecore_root: str = '',
) -> RenderParams:
    """Resolve render-time parameters from runtime + caller-provided values."""
    python = sys.executable
    launcher = _resolve_launcher_path()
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
        daecore_root=daecore_root,
    )


def _resolve_launcher_path() -> str:
    """Return absolute path to the MCP auto-spawn launcher script.

    Resolution order:
    1. `daecore.scripts.daecore_mcp_launcher` package resource (wheel install).
    2. Legacy `daecore.scripts/...` path (older installs).
    3. Source-tree `<repo>/scripts/daecore_mcp_launcher.py` for dev checkouts.

    Returned string is OS-native. Raises `FileNotFoundError` if all
    three locations miss — this is fatal because Codex config.toml
    will be unusable without an absolute path baked in at install time.
    """
    for module_name in ('daecore.scripts', 'daecore'):
        try:
            ref = resources.files(module_name).joinpath(
                'daecore_mcp_launcher.py' if module_name == 'daecore.scripts'
                else 'scripts/daecore_mcp_launcher.py'
            )
            if ref.is_file():
                return str(Path(str(ref)).resolve())
        except (ModuleNotFoundError, AttributeError, FileNotFoundError):
            continue

    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / 'scripts' / 'daecore_mcp_launcher.py'
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        'Could not locate daecore_mcp_launcher.py — not in package data, not in source tree.',
    )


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
