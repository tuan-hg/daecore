"""Setup-plane values from the installation configuration authority."""
from __future__ import annotations

from pathlib import Path

from daecore.config import SetupConfig


def load_setup_config() -> SetupConfig:
    """Resolve ``[setup.*]`` through the configuration authority loader.

    This intentionally exposes no alternate path argument. Tests and isolated
    installations select a different authority with ``DAECORE_HOME``; setup
    must reject the same invalid document as indexing, status, and the daemon.
    """
    from daecore.config import build_setup_config, load_authority, validate_authority_document
    from daecore.workspace.registry import load_registry

    document = load_authority('ordinary')
    validate_authority_document(document, load_registry())
    return build_setup_config(
        document.raw.get('setup') or {},
        approval_source=document.path or Path('daecore.toml'),
    )
