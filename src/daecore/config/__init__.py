"""Public configuration models and the installation-authority loader."""
from daecore.config.loader import (
    _load_daemon_boot_state,
    _load_daemon_config,
    load_config,
)
from daecore.config.schema import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_FUSION_ALPHA,
    DEFAULT_FUSION_MODE,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RRF_K,
    VALID_FUSION_MODES,
    Config,
    ConfigError,
    CrossWorkspaceConfig,
    DaemonConfig,
    FusionConfig,
    InduceClassifierConfig,
    InduceConfig,
    LiveReindexConfig,
    McpConfig,
    SourceConfig,
    UpdateConfig,
)

__all__ = [
    # schema
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_FUSION_ALPHA",
    "DEFAULT_FUSION_MODE",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_RRF_K",
    "VALID_FUSION_MODES",
    "Config",
    "ConfigError",
    "CrossWorkspaceConfig",
    "DaemonConfig",
    "FusionConfig",
    "InduceClassifierConfig",
    "InduceConfig",
    "LiveReindexConfig",
    "McpConfig",
    "SourceConfig",
    "UpdateConfig",
    # loader
    "load_config",
    "_load_daemon_boot_state",
    "_load_daemon_config",
]
