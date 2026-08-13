"""Shared helpers for Daecore CLI command modules."""
from __future__ import annotations

# `_load_daemon_config` lives in `daecore.config` (not
# here) so `daecore.server._get_config` can import them WITHOUT pulling in the
# heavy `daecore.cli` package (which would risk an import cycle at server load).
# Re-exported here for the CLI call-sites that already import from this module.
from daecore.config import (
    _load_daemon_boot_state,
    _load_daemon_config,
)

__all__ = [
    '_load_config',
    '_load_daemon_boot_state',
    '_load_daemon_config',
]


def _load_config(args):
    # The configuration authority is the single source; the retired
    # `--config`/`$DAECORE_CONFIG` selectors no longer influence resolution.
    # The args parameter stays so every command handler keeps one signature.
    del args
    from daecore.config import load_config
    return load_config()
