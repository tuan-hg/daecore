"""Shared helpers for Daecore CLI command modules."""
from __future__ import annotations

# `_load_daemon_config` / `_read_index_embedder` live in `daecore.config` (not
# here) so `daecore.server._get_config` can import them WITHOUT pulling in the
# heavy `daecore.cli` package (which would risk an import cycle at server load).
# Re-exported here for the CLI call-sites that already import from this module.
from daecore.config import _load_daemon_config, _read_index_embedder

__all__ = ['_load_config', '_load_daemon_config', '_read_index_embedder']


def _load_config(args):
    from daecore.config import load_config
    return load_config(getattr(args, 'config', None))
