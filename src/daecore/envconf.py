"""Declarative ``DAECORE_*`` env-var registry.

Every env var Daecore reads must appear in :data:`REGISTRY`. The doctor
``_check_environment`` walks ``os.environ`` and warns on any
``DAECORE_*`` key not in the registry — typos like
``DAECORE_RERANK_MOD=cross-encoder`` would otherwise be silently ignored.

Type coercion (str → int/bool/float/Path) lives here; callers go
through :func:`get` and receive a typed value. Defaults live alongside
the spec so every consumer reads the same fallback.

Public surface:
  - :class:`EnvVar` — one registry entry.
  - :class:`OwnerCategory` — enum of allowed owner tags.
  - :class:`EnvCategory` — audience for the environment reference.
  - :class:`EnvironmentValueError` — an invalid boolean value.
  - :data:`REGISTRY` — read-only ``MappingProxyType`` over the entries.
  - :func:`get` — typed read of one var.
  - :func:`unknown_env_vars` — list ``DAECORE_*`` keys present but unregistered.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

# === Owner taxonomy ===

class OwnerCategory(str, Enum):
    """Functional owner of a registry entry.

    Free-string ownership would let a typo (``"sercurity"``) silently
    create an 11th category; the enum surfaces typos in code review.
    """

    PATHS = 'paths'
    CONFIG = 'config'
    SEARCH = 'search'
    DAEMON = 'daemon'
    UI = 'ui'
    OBSERVABILITY = 'observability'
    MEMORY = 'memory'
    SERVER = 'server'
    SECURITY = 'security'
    SETUP = 'setup'


# === Coercion ===

def _coerce(raw: str, type_: type) -> Any:
    if type_ is str:
        return raw
    if type_ is int:
        return int(raw)
    if type_ is float:
        return float(raw)
    if type_ is Path:
        return Path(raw).expanduser()
    raise ValueError(f'unsupported envconf type: {type_}')


# === Schema ===

class EnvCategory(str, Enum):
    EVERYDAY = 'Everyday'
    TROUBLESHOOTING = 'Troubleshooting'
    INTERNAL = 'Internal'
    TEST = 'Test'


class EnvironmentValueError(ValueError):
    """An environment value cannot be used without guessing the intended choice."""


@dataclass(frozen=True)
class EnvVar:
    """One registry entry.

    ``default`` of ``None`` means "no default — caller's burden". For
    typed defaults (``int``, ``bool``, etc.) the default value is type-
    checked at dataclass construction so a typo like
    ``EnvVar('X', int, 'abc', ...)`` fails at module-load time instead
    of at the first :func:`get` call.
    """

    name: str
    type_: type
    default: Any
    description: str
    owner: OwnerCategory
    category: EnvCategory = EnvCategory.TROUBLESHOOTING

    def __post_init__(self) -> None:
        if self.default is None:
            return  # None is the explicit "no default" sentinel
        # ``bool`` is a subclass of ``int`` in Python, so the isinstance
        # check accepts a bool for an int-typed field. That's a known
        # quirk — the registry has no entries where that ambiguity
        # actually matters.
        if not isinstance(self.default, self.type_):
            raise TypeError(
                f'EnvVar({self.name!r}): default {self.default!r} is not a {self.type_.__name__}'
            )


# === Registry ===
#
# Single dense table keyed by env-var name. Entries are sorted by owner
# block so a grep on a category finds them adjacent. Adding an entry is
# a single-line change; the OwnerCategory enum gate prevents a typo'd
# category from silently growing the taxonomy.

_REGISTRY: dict[str, EnvVar] = {
    # === Paths ===
    'DAECORE_HOME': EnvVar(
        'DAECORE_HOME', Path, None,
        'Override for ~/.daecore', OwnerCategory.PATHS,
        category=EnvCategory.EVERYDAY,
    ),
    'DAECORE_MODELS_HOME': EnvVar(
        'DAECORE_MODELS_HOME', Path, None,
        'Override for the model-asset directory', OwnerCategory.PATHS,
        category=EnvCategory.EVERYDAY,
    ),
    'DAECORE_MODELS_READ_ONLY': EnvVar(
        'DAECORE_MODELS_READ_ONLY', bool, False,
        'Refuse to stage or modify model bundles', OwnerCategory.PATHS,
    ),
    # === Config / index ===
    # The retired selector/override vars (DAECORE_CONFIG, DAECORE_INDEX,
    # DAECORE_EMBED_MODEL, DAECORE_RERANKER,
    # DAECORE_LORA_ONNX_DIR, DAECORE_LORA_RERANKER_DIR,
    # DAECORE_CLASSIFIER_DIR, DAECORE_ALLOW_ARBITRARY_MODELS, and the retired
    # bundle-registry/adaptive-custom-reranker knobs) are deliberately
    # absent: configuration has exactly one home — the installation's
    # authority file — and DAECORE_HOME selects isolated installations
    # wholesale. A shell still exporting one surfaces in doctor's
    # unknown-env check as ignored.
    'DAECORE_SERVE_HANDOFF': EnvVar(
        'DAECORE_SERVE_HANDOFF', str, None,
        'Set by an outdated installation on the serve successor it spawned '
        'from runtime/current, so a successor that still diverges refuses '
        'instead of hopping again (loop breaker; process plumbing, not an '
        'operator knob)',
        OwnerCategory.DAEMON,
        category=EnvCategory.INTERNAL,
    ),
    'DAECORE_SPAWN_OUTCOME': EnvVar(
        'DAECORE_SPAWN_OUTCOME', Path, None,
        'Private per-attempt result channel from serve to its spawner',
        OwnerCategory.DAEMON,
        category=EnvCategory.INTERNAL,
    ),
    'DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH': EnvVar(
        'DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH', str, None,
        'Developer escape hatch for deliberately serving an old installation; '
        'a stale daemon can read/write retired artifact formats. Also set to 1 '
        'by product launchers when selection uses the committed update target '
        'or newest intact runtime instead of runtime/current: retained serve '
        'guards must serve that validated fallback without handing back to the '
        'rejected pointer. Current guards still select and refuse broken '
        'managed state before consulting this marker',
        OwnerCategory.DAEMON,
        category=EnvCategory.INTERNAL,
    ),
    'DAECORE_SEED_VENV': EnvVar(
        'DAECORE_SEED_VENV', Path, None,
        'Set by the entry stub on the redirected child: the pipx seed venv '
        'this invocation came through, read by seed-drift detection '
        '(process plumbing, not an operator knob)',
        OwnerCategory.DAEMON,
        category=EnvCategory.INTERNAL,
    ),
    'DAECORE_INSTALL_TRANSACTION_ID': EnvVar(
        'DAECORE_INSTALL_TRANSACTION_ID', str, None,
        'Exact completed full-uninstall transaction temporarily passed by an '
        'approved install to its readiness daemon child; consumed before the '
        'daemon enters its long-lived environment (process plumbing, not an '
        'operator knob)',
        OwnerCategory.DAEMON,
        category=EnvCategory.INTERNAL,
    ),
    'DAECORE_CLI': EnvVar(
        'DAECORE_CLI', Path, None,
        'Absolute path to the stable `daecore` console script. Rendered into '
        'the MCP host env as the native-free relay\'s cold-start fallback when '
        'neither the sandboxed runtime/current interpreter nor a prior '
        'pidfile interpreter is available',
        OwnerCategory.DAEMON,
        category=EnvCategory.INTERNAL,
    ),
    'DAECORE_UPDATE_CONVERGENCE': EnvVar(
        'DAECORE_UPDATE_CONVERGENCE', str, None,
        'Set only on candidate-runtime children launched by a live update. '
        'The disabled-command gate also requires a live update-lock owner, so '
        'this marker alone grants nothing (process plumbing, not an operator knob)',
        OwnerCategory.DAEMON,
        category=EnvCategory.INTERNAL,
    ),
    'DAECORE_WMI_SPAWN_COMMAND': EnvVar(
        'DAECORE_WMI_SPAWN_COMMAND', str, None,
        'Carries one already-rendered daemon command into the short-lived '
        'Windows WMI broker child (process plumbing, not an operator knob)',
        OwnerCategory.DAEMON,
        category=EnvCategory.INTERNAL,
    ),
    'DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME': EnvVar(
        'DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', bool, False,
        'Allow setup to render MCP host configs from an editable/source runtime',
        OwnerCategory.SETUP,
        category=EnvCategory.INTERNAL,
    ),
    'DAECORE_ALLOW_EMPTY_REBUILD': EnvVar(
        'DAECORE_ALLOW_EMPTY_REBUILD', bool, False,
        'Allow `daecore refresh` to produce an empty index',
        OwnerCategory.CONFIG,
    ),
    'DAECORE_ARTIFACT_PRUNE_DISABLED': EnvVar(
        'DAECORE_ARTIFACT_PRUNE_DISABLED', bool, False,
        'Emergency override that disables the daily artifact-hygiene task, '
        'which otherwise always runs',
        OwnerCategory.DAEMON,
    ),

    # === Embedder / reranker / search ===
    'DAECORE_RERANK_MODE': EnvVar(
        'DAECORE_RERANK_MODE', str, 'replace',
        'Rerank mode: replace (default; cross-encoder reorder) | off (disable)',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_ORT_INTRA_OP_THREADS': EnvVar(
        'DAECORE_ORT_INTRA_OP_THREADS', int, 0,
        'Intra-op thread cap for resident ONNX sessions; 0 = auto (min(4, cpu_count))',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_SEARCH_THREADS': EnvVar(
        'DAECORE_SEARCH_THREADS', int, 0,
        'Worker threads for the native sign-code sweep; 0 = auto (half the physical cores, at least one)',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_SEARCH_CACHE_MB': EnvVar(
        'DAECORE_SEARCH_CACHE_MB', int, 0,
        'Search cache envelope in MiB; 0 = derive from host memory with a 1,536 MiB floor',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_SEARCH_PRELOAD': EnvVar(
        'DAECORE_SEARCH_PRELOAD', bool, True,
        'Warm sign codes, the keyword reader and resident vector rows in the background after the '
        'daemon starts, so the first recall does not pay their load',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_EMBED_BATCH_SIZE': EnvVar(
        'DAECORE_EMBED_BATCH_SIZE', int, 64,
        'Embedder batch size', OwnerCategory.SEARCH,
    ),
    'DAECORE_REFRESH_PRIORITY_WAIT_SEC': EnvVar(
        'DAECORE_REFRESH_PRIORITY_WAIT_SEC', int, 180,
        'How long a manual refresh waits for an automatic build to yield the '
        'generation lifecycle. The manual run holds a priority fence: the '
        'in-flight automatic build cancels at its next durable batch boundary '
        '(its candidate work is preserved) and the daemon defers new '
        'automatic index mutation until the manual run finishes. 0 = fail '
        'fast on a held lease (the pre-fence behavior).',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_INGEST_MAX_RAM_PCT': EnvVar(
        'DAECORE_INGEST_MAX_RAM_PCT', int, 95,
        'System-RAM percent at/above which ingest slows down — a last-resort '
        'guard against a 100%-RAM freeze, NOT a comfort margin. Below it the '
        'build runs at full batch (GPU fully utilized); at/above it the embed '
        'batch shrinks to claw back headroom. 0 or 100+ disables (also a no-op '
        'without psutil).', OwnerCategory.SEARCH,
    ),
    'DAECORE_RESIDENCY': EnvVar(
        'DAECORE_RESIDENCY', str, 'auto',
        'Force the build residency mode: auto (default; decide from probed '
        'memory) | coresident | sequential | cpu | offline. This overrides '
        'planning; every native batch still passes live admission.',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RESIDENCY_PROBE': EnvVar(
        'DAECORE_RESIDENCY_PROBE', str, 'auto',
        'Memory probes for model admission and build planning: auto (default; '
        'probe VRAM/RAM) | off (no memory probes; attempt one row on the selected device).',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RAM_RESERVE_MB': EnvVar(
        'DAECORE_RAM_RESERVE_MB', int, 0,
        'Additional host RAM headroom (MiB) beyond measured external use and its '
        '60-second peak, for all model admission. 0 adds no fixed reserve.',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_WARMUP_SKIP_REBUILD': EnvVar(
        'DAECORE_WARMUP_SKIP_REBUILD', bool, False,
        'Skip rebuild during warmup (debug)', OwnerCategory.SEARCH,
    ),

    # === Profiling / observability ===
    'DAECORE_PROFILE_WARMUP': EnvVar(
        'DAECORE_PROFILE_WARMUP', bool, False,
        'Emit warmup profile events', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_PROFILE_BUILD': EnvVar(
        'DAECORE_PROFILE_BUILD', bool, False,
        'Emit index-build stage profile events', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_PROFILE_RECALL': EnvVar(
        'DAECORE_PROFILE_RECALL', bool, False,
        'Emit per-recall profile events', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_PROFILE_LOG_PATH': EnvVar(
        'DAECORE_PROFILE_LOG_PATH', Path, None,
        'Override profile.log path', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_DISABLE_PROFILE_FILE': EnvVar(
        'DAECORE_DISABLE_PROFILE_FILE', bool, False,
        'Suppress profile.log writes', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_QUERY_LOG_PATH': EnvVar(
        'DAECORE_QUERY_LOG_PATH', Path, None,
        'Override queries.jsonl path', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_REINDEX_LOG_PATH': EnvVar(
        'DAECORE_REINDEX_LOG_PATH', Path, None,
        'Override reindex_events.jsonl path', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_LIVE_REINDEX_DEBUG': EnvVar(
        'DAECORE_LIVE_REINDEX_DEBUG', bool, False,
        'Verbose live-reindex tracing', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_CRASHPOINT': EnvVar(
        'DAECORE_CRASHPOINT', str, '',
        'Name of one durability boundary at which this process should die '
        'immediately, with no cleanup, so a recovery drill can observe what '
        'survives. Empty (the default) leaves every boundary inert; only a '
        'drill that owns the child process sets it',
        OwnerCategory.OBSERVABILITY,
        category=EnvCategory.TEST,
    ),

    # === Server / MCP ===
    'DAECORE_AUTO_REFRESH_ON_STALE': EnvVar(
        'DAECORE_AUTO_REFRESH_ON_STALE', bool, False,
        'Auto-trigger refresh when a read path detects a stale index',
        OwnerCategory.SERVER,
    ),
    'DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC': EnvVar(
        'DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', float, 5.0,
        'Grace after an MCP tool or CLI retrieval deadline before the daemon '
        'exits if its worker is still running; 0 exits immediately, and a value above '
        '999985 is capped there',
        OwnerCategory.SERVER,
    ),

    # === Daemon ===
    'DAECORE_DAEMON_MODE': EnvVar(
        'DAECORE_DAEMON_MODE', str, 'auto',
        'Daemon mode: auto | off | force', OwnerCategory.DAEMON,
    ),
    'DAECORE_DAEMON_URL': EnvVar(
        'DAECORE_DAEMON_URL', str, None,
        'Connect to an explicit daemon URL; never authorises local auto-spawn',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_DAEMON_PORT': EnvVar(
        'DAECORE_DAEMON_PORT', int, 7424,
        'Daemon HTTP port', OwnerCategory.DAEMON,
    ),
    'DAECORE_SPAWN_TIMEOUT': EnvVar(
        'DAECORE_SPAWN_TIMEOUT', float, 60.0,
        'Daemon spawn /health probe timeout (sec); ONNX cold start can take '
        '30-60s on first daemon spawn, so 15s was insufficient',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_LAUNCHER_SPAWN_BUDGET_SEC': EnvVar(
        'DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', float, 30.0,
        'Budget for host connector auto-spawn and CLI search preparation '
        '(start, identity and attachment)',
        OwnerCategory.DAEMON,
    ),

    # === Security ===
    'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': EnvVar(
        'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', bool, False,
        'Explicitly allow machine-derived encryption key fallback for development only.',
        OwnerCategory.SECURITY,
        category=EnvCategory.TEST,
    ),
}


# Read-only view: tests and downstream code can't mutate the
# registry without raising TypeError; mutation must go through
# _REGISTRY (private) which signals "do not touch from outside the
# module".
REGISTRY: Mapping[str, EnvVar] = MappingProxyType(_REGISTRY)


# === Public API ===

def get(name: str, default: Any = None) -> Any:
    """Type-coerced env-var read going through the registry.

    Raises ``KeyError`` if ``name`` is not registered. Boolean values accept
    only 1/0/true/false, ignoring case and surrounding whitespace; any other
    supplied value raises ``EnvironmentValueError`` without echoing its contents.
    """
    spec = REGISTRY[name]
    raw = os.environ.get(name)
    if raw is None:
        return spec.default if default is None else default
    if spec.type_ is bool:
        value = raw.strip().lower()
        if value not in ('1', '0', 'true', 'false'):
            raise EnvironmentValueError(
                f'{name} must be 1, 0, true or false; unset it to use the default'
            )
        return value in ('1', 'true')
    if raw.strip() == '':
        return spec.default if default is None else default
    return _coerce(raw, spec.type_)


def unknown_env_vars() -> list[str]:
    """Return ``DAECORE_*`` env vars present in os.environ but not registered."""
    return sorted(k for k in os.environ if k.startswith('DAECORE_') and k not in REGISTRY)


__all__ = [
    'EnvVar',
    'EnvCategory',
    'EnvironmentValueError',
    'OwnerCategory',
    'REGISTRY',
    'get',
    'unknown_env_vars',
]
