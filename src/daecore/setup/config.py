"""Adopter setup config — `[setup.*]` blocks in `daecore.toml`.

The adopter's `daecore.toml` may carry a `[setup.daemon]` block. When the
file is absent or the block is missing, defaults ship with the package so
fresh installs work without forcing the adopter to author a config.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

# Codex renders one `approval_mode` value into every Daecore MCP tool block
# (`setup/templates/codex/config.toml.patch`). Closed set: Codex itself only
# recognizes these two approval modes for an MCP tool entry.
VALID_CODEX_APPROVAL_MODES = frozenset({'approve', 'auto'})


@dataclass(frozen=True)
class SetupConfig:
    """Parsed `[setup.*]` block from `daecore.toml`, with defaults applied."""

    daemon_port: int = 7424
    daemon_bind_host: str = '127.0.0.1'
    # `[setup.codex] approval_mode` — rendered into every Daecore tool block in
    # the Codex config.toml template. Default 'approve' matches Codex's own
    # interactive-approval default. This is the ONLY way to change it: the
    # rendered block is Daecore-owned, and `daecore setup` / `daecore update`
    # force-converge it back to whatever this config resolves to on every run,
    # discarding any direct hand-edit inside the owned block.
    codex_approval_mode: str = 'approve'


def load_setup_config(path: Path | None = None) -> SetupConfig:
    """Read setup config and return a ``SetupConfig`` with defaults filled.

    An explicit ``path`` is read alone. Without one, the user-global
    ``<system-home>/daecore.toml`` is the base and ``./daecore.toml`` is a
    leaf-key workspace overlay within ``[setup.*]`` tables. Missing files fall
    through to packaged defaults.
    """
    if path is not None:
        data = _read_optional_config(path)
        setup_section = data.get('setup', {}) if isinstance(data, dict) else {}
        return _build_setup_config(setup_section, approval_source=path)

    from daecore.paths import home

    global_path = home() / 'daecore.toml'
    workspace_path = Path.cwd() / 'daecore.toml'
    global_data = _read_optional_config(global_path)
    workspace_data = _read_optional_config(workspace_path)
    global_setup = global_data.get('setup', {}) if isinstance(global_data, dict) else {}
    workspace_setup = (
        workspace_data.get('setup', {}) if isinstance(workspace_data, dict) else {}
    )
    setup_section = _merge_leaf_keys(global_setup, workspace_setup)
    if _has_setup_leaf(workspace_setup, 'codex', 'approval_mode'):
        approval_source = workspace_path
    elif _has_setup_leaf(global_setup, 'codex', 'approval_mode'):
        approval_source = global_path
    else:
        approval_source = workspace_path
    return _build_setup_config(setup_section, approval_source=approval_source)


def _read_optional_config(target: Path) -> dict:
    """Parse ``target`` when present, naming that file on TOML errors."""
    if not target.exists():
        return {}

    raw = target.read_bytes()
    try:
        data = tomllib.loads(raw.decode('utf-8'))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(
            f'Failed to parse {target}: {exc}',
        ) from exc
    return data


def _merge_leaf_keys(base: dict, overlay: dict) -> dict:
    """Recursively merge mappings so workspace leaves replace global leaves."""
    merged = dict(base)
    for key, overlay_value in overlay.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(overlay_value, dict):
            merged[key] = _merge_leaf_keys(base_value, overlay_value)
        else:
            merged[key] = overlay_value
    return merged


def _has_setup_leaf(setup_section: dict, table: str, key: str) -> bool:
    section = setup_section.get(table, {})
    return isinstance(section, dict) and key in section


def _build_setup_config(setup_section: dict, *, approval_source: Path) -> SetupConfig:
    """Validate a merged setup mapping and apply packaged defaults."""
    daemon_section = setup_section.get('daemon', {})
    codex_section = setup_section.get('codex', {})
    codex_approval_mode = str(codex_section.get('approval_mode', 'approve'))
    if codex_approval_mode not in VALID_CODEX_APPROVAL_MODES:
        raise ValueError(
            f'{approval_source}: [setup.codex].approval_mode must be one of '
            f'{sorted(VALID_CODEX_APPROVAL_MODES)} (got {codex_approval_mode!r})',
        )
    return SetupConfig(
        daemon_port=int(daemon_section.get('port', 7424)),
        daemon_bind_host=str(daemon_section.get('bind_host', '127.0.0.1')),
        codex_approval_mode=codex_approval_mode,
    )
