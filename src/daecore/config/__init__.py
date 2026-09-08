"""Public configuration models and the installation-authority loader."""
from daecore.config.loader import (
    _load_daemon_boot_state,
    _load_daemon_config,
    load_config,
)
from daecore.config.schema import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANKER_MODEL,
    Config,
    ConfigError,
    DaemonConfig,
    LiveReindexConfig,
    McpConfig,
    PostureConfig,
    SourceConfig,
)

__all__ = [
    # schema
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_RERANKER_MODEL",
    "Config",
    "ConfigError",
    "DaemonConfig",
    "LiveReindexConfig",
    "McpConfig",
    "PostureConfig",
    "SourceConfig",
    # loader
    "load_config",
    "_load_daemon_boot_state",
    "_load_daemon_config",
]
