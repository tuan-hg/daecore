"""Setup-plane values from the installation configuration authority."""
from __future__ import annotations

from pathlib import Path

from daecore.config import SetupConfig


def load_setup_config(purpose: str = 'ordinary') -> SetupConfig:
    """Resolve ``[setup.*]`` through the configuration authority loader.

    This intentionally exposes no alternate path argument. Tests and isolated
    installations select a different authority with ``DAECORE_HOME``. Readers
    such as the daemon endpoint take the last accepted copy of an invalid
    file; setup's host-writing plan passes ``'exact'`` and refuses it instead,
    so host files never take an older copy's values.
    """
    from daecore.config import build_setup_config, load_authority

    document = load_authority(purpose)
    return build_setup_config(
        document.raw.get('setup') or {},
        approval_source=document.path or Path('daecore.toml'),
    )
