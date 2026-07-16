"""daecore.config — public surface re-exported from sub-modules.

Importers using ``from daecore.config import X`` or ``from daecore import config``
continue to work unchanged after the split into schema and loader modules.
"""
from daecore.config.loader import (
    _companion_paths_probe,
    _load_daemon_config,
    _read_index_embedder,
    load_config,
)
from daecore.config.schema import (
    CONFIG_SCHEMA_VERSION,
    DEFAULT_EMBED_MODEL,
    DEFAULT_FUSION_ALPHA,
    DEFAULT_FUSION_MODE,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RRF_K,
    VALID_FUSION_MODES,
    VALID_GRAPH_REF_TYPES,
    Config,
    ConfigError,
    CrossWorkspaceConfig,
    DaemonConfig,
    FusionConfig,
    GraphConfig,
    GraphPattern,
    InduceClassifierConfig,
    InduceConfig,
    LiveReindexConfig,
    McpConfig,
    SecurityConfig,
    SourceConfig,
    UpdateConfig,
)

__all__ = [
    # schema
    "CONFIG_SCHEMA_VERSION",
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_FUSION_ALPHA",
    "DEFAULT_FUSION_MODE",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_RRF_K",
    "VALID_FUSION_MODES",
    "VALID_GRAPH_REF_TYPES",
    "Config",
    "ConfigError",
    "CrossWorkspaceConfig",
    "DaemonConfig",
    "FusionConfig",
    "GraphConfig",
    "GraphPattern",
    "InduceClassifierConfig",
    "InduceConfig",
    "LiveReindexConfig",
    "McpConfig",
    "SecurityConfig",
    "SourceConfig",
    "UpdateConfig",
    # loader
    "load_config",
    "_companion_paths_probe",
    "_load_daemon_config",
    "_read_index_embedder",
]
