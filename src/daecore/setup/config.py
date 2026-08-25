"""Setup-plane values from the installation configuration authority."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Codex renders one `approval_mode` value into every Daecore MCP tool block
# (`setup/templates/codex/config.toml.patch`). Closed set: Codex itself only
# recognizes these two approval modes for an MCP tool entry.
VALID_CODEX_APPROVAL_MODES = frozenset({'approve', 'auto'})


@dataclass(frozen=True)
class SetupConfig:
    """Parsed authority ``[setup.*]`` block, with defaults applied."""

    daemon_port: int = 7424
    daemon_bind_host: str = '127.0.0.1'
    # `[setup.codex] approval_mode` — rendered into every Daecore tool block in
    # the Codex config.toml template. Default 'approve' matches Codex's own
    # interactive-approval default. This is the ONLY way to change it: the
    # rendered block is Daecore-owned, and `daecore setup` / `daecore update`
    # force-converge it back to whatever this config resolves to on every run,
    # discarding any direct hand-edit inside the owned block.
    codex_approval_mode: str = 'approve'


def load_setup_config() -> SetupConfig:
    """Resolve ``[setup.*]`` through the configuration authority loader.

    This intentionally exposes no alternate path argument. Tests and isolated
    installations select a different authority with ``DAECORE_HOME``; setup
    must reject the same invalid document as indexing, status, and the daemon.
    """
    from daecore.config.authority import validate_authority_document
    from daecore.config.loader import _load_authority_or_template
    from daecore.workspace.registry import load_registry

    document = _load_authority_or_template()
    validate_authority_document(document, load_registry())
    return _build_setup_config(
        document.raw.get('setup') or {},
        approval_source=document.path or Path('daecore.toml'),
    )


def _build_setup_config(setup_section: dict, *, approval_source: Path) -> SetupConfig:
    """Validate an authority setup mapping and apply packaged defaults."""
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
