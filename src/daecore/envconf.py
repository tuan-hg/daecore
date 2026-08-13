"""Declarative ``DAECORE_*`` env-var registry.

Every env var Daecore reads must appear in :data:`REGISTRY`. The doctor
``_check_environment`` walks ``os.environ`` and warns on any
``DAECORE_*`` key not in the registry — typos like
``DAECORE_RERANK_MOD=cross-encoder`` would otherwise be silently ignored.

Type coercion (str → int/bool/float/Path/list) lives here; callers go
through :func:`get` and receive a typed value. Defaults live alongside
the spec so every consumer reads the same fallback.

Public surface:
  - :class:`EnvVar` — one registry entry.
  - :class:`OwnerCategory` — enum of allowed owner tags.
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
    SCANNER = 'scanner'
    UI = 'ui'
    OBSERVABILITY = 'observability'
    MEMORY = 'memory'
    SERVER = 'server'
    SECURITY = 'security'
    SETUP = 'setup'
    SALIENCE = 'salience'


# === Coercion ===

def _bool(raw: str) -> bool:
    return raw.strip().lower() in ('1', 'true', 'yes', 'on')


def _coerce(raw: str, type_: type) -> Any:
    if type_ is str:
        return raw
    if type_ is int:
        return int(raw)
    if type_ is float:
        return float(raw)
    if type_ is bool:
        return _bool(raw)
    if type_ is Path:
        return Path(raw).expanduser()
    if type_ is list:
        # Convention: comma-separated str list. No list[int] / list[Path]
        # Typed lists would need explicit (list, int)-tuple
        # registry encoding, not a coercion-side change.
        return [s.strip() for s in raw.split(',') if s.strip()]
    raise ValueError(f'unsupported envconf type: {type_}')


# === Schema ===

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
    documented: bool = True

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
    ),
    'DAECORE_MODELS_HOME': EnvVar(
        'DAECORE_MODELS_HOME', Path, None,
        'Override for the model-asset directory', OwnerCategory.PATHS,
    ),
    'DAECORE_MODELS_READ_ONLY': EnvVar(
        'DAECORE_MODELS_READ_ONLY', bool, False,
        'Refuse to stage or modify model bundles', OwnerCategory.PATHS,
    ),
    # === Config / index ===
    'DAECORE_CONFIG': EnvVar(
        'DAECORE_CONFIG', Path, None,
        'Path to daecore.toml (overrides repo-walk search)',
        OwnerCategory.CONFIG,
    ),
    'DAECORE_REEXEC': EnvVar(
        'DAECORE_REEXEC', str, None,
        'Set by the entry stub on the redirected child so it runs the CLI '
        'directly instead of redirecting again (loop breaker; process '
        'plumbing, not an operator knob)',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_SERVE_HANDOFF': EnvVar(
        'DAECORE_SERVE_HANDOFF', str, None,
        'Set by an outdated installation on the serve successor it spawned '
        'from runtime/current, so a successor that still diverges refuses '
        'instead of hopping again (loop breaker; process plumbing, not an '
        'operator knob)',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH': EnvVar(
        'DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH', str, None,
        'Escape hatch: let `daecore serve` bind even when this installation '
        'is not the promoted runtime (the gate otherwise hands the port to '
        'runtime/current). For deliberate testing of an old install only — '
        'a stale daemon can read/write retired artifact formats',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_SEED_VENV': EnvVar(
        'DAECORE_SEED_VENV', Path, None,
        'Set by the entry stub on the redirected child: the pipx seed venv '
        'this invocation came through, read by seed-drift detection '
        '(process plumbing, not an operator knob)',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_INSTALL_TRANSACTION_ID': EnvVar(
        'DAECORE_INSTALL_TRANSACTION_ID', str, None,
        'Exact completed full-uninstall transaction temporarily passed by an '
        'approved install to its readiness daemon child; consumed before the '
        'daemon enters its long-lived environment (process plumbing, not an '
        'operator knob)',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_CLI': EnvVar(
        'DAECORE_CLI', Path, None,
        'Absolute path to the venv `daecore` console script. Rendered into the '
        'MCP host env so the native-free relay (which imports no daecore and '
        'cannot resolve the venv interpreter) can cold-start the daemon via '
        '`daecore serve` without importing the package',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_INDEX': EnvVar(
        'DAECORE_INDEX', Path, None,
        'SQLite index path (overrides [storage] path)',
        OwnerCategory.CONFIG,
    ),
    'DAECORE_MEMORY_HOME': EnvVar(
        'DAECORE_MEMORY_HOME', Path, None,
        'Override for memory store root',
        OwnerCategory.CONFIG,
    ),
    'DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME': EnvVar(
        'DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', bool, False,
        'Allow setup to render MCP host configs from an editable/source runtime',
        OwnerCategory.SETUP,
    ),
    'DAECORE_REFRESH_WORKSPACE_ID': EnvVar(
        'DAECORE_REFRESH_WORKSPACE_ID', str, '',
        'Restrict an install-spawned cold refresh to its approved workspace id '
        '(process plumbing, not an operator knob)',
        OwnerCategory.SETUP,
    ),
    'DAECORE_INSTALL_CONFIG_FINGERPRINT': EnvVar(
        'DAECORE_INSTALL_CONFIG_FINGERPRINT', str, '',
        'Restrict an install-spawned cold warm/refresh process to the exact '
        'approved model and source configuration (process plumbing, not an '
        'operator knob)',
        OwnerCategory.SETUP,
    ),
    'DAECORE_ALLOW_OUTSIDE_REPO': EnvVar(
        'DAECORE_ALLOW_OUTSIDE_REPO', bool, False,
        'Allow daecore.toml sources outside the repo root',
        OwnerCategory.CONFIG,
    ),
    'DAECORE_ALLOW_EMPTY_REBUILD': EnvVar(
        'DAECORE_ALLOW_EMPTY_REBUILD', bool, False,
        'Allow `daecore refresh` to produce an empty index',
        OwnerCategory.CONFIG,
    ),
    'DAECORE_ARTIFACT_PRUNE_DISABLED': EnvVar(
        'DAECORE_ARTIFACT_PRUNE_DISABLED', bool, False,
        'Disable the daily artifact-hygiene prune scheduler task',
        OwnerCategory.DAEMON,
    ),

    # === Embedder / reranker / search ===
    'DAECORE_EMBED_MODEL': EnvVar(
        'DAECORE_EMBED_MODEL', str, None,
        'Embedder model ID (env overrides daecore.toml when set)',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RERANKER': EnvVar(
        'DAECORE_RERANKER', str, None,
        'Reranker model ID (env overrides daecore.toml when set)',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RERANK_MODE': EnvVar(
        'DAECORE_RERANK_MODE', str, 'replace',
        'Rerank mode: replace (default; cross-encoder reorder) | off (disable)',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RERANK_CAP': EnvVar(
        'DAECORE_RERANK_CAP', int, 0,
        'Cross-encoder score-depth override (eval / escape hatch), clamped '
        'to the hard 50-pair production ceiling. Positive values lower the '
        'depth; 0 (default) selects the ceiling. No value can exceed 50',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RERANK_KEYWORD_CAP': EnvVar(
        'DAECORE_RERANK_KEYWORD_CAP', int, 10,
        'Max keyword-shape rerank docs, clamped to the hard 50-pair ceiling '
        '(0 selects the ceiling); evaluated operating point',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RERANK_KEYWORD_MODE': EnvVar(
        'DAECORE_RERANK_KEYWORD_MODE', str, 'cap',
        'Keyword-shape rerank gate: skip | cap | off; cap preserves the '
        'rerank lane keyword MRR lift while bounding fused-order disruption',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RERANK_GPU_THRESHOLD': EnvVar(
        'DAECORE_RERANK_GPU_THRESHOLD', int, 85,
        'GPU utilization percentage that sends custom adaptive rerankers to CPU; '
        '0 disables adaptive routing',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_DENSE_EXACT_MAX_ROWS': EnvVar(
        'DAECORE_DENSE_EXACT_MAX_ROWS', int, 50_000,
        'Largest corpus the dense lane will scan exactly when a caller asks '
        'for a pool wider than sqlite-vec\'s 4096 KNN cap (0 = no bound; '
        'negative or invalid values read as this default, never as no-bound). '
        'The scan is linear in corpus size (~13us/row) and one query can run '
        'up to 4 scans (2 query variants x 2 lanes), so the default bounds '
        'worst-case dense time to ~2.6s; past it the lane truncates to the '
        'cap and reports a dense_pool_truncated degradation instead of '
        'stalling every recall',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_OCI_RANK_MODE': EnvVar(
        'DAECORE_OCI_RANK_MODE', str, '',
        'Coordinate-conditioned ranking over the fused pool: "" (unset / on) '
        '| off | shadow | on; shadow computes per-row feature layers for '
        'telemetry without reordering',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RERANK_STICKY_CPU_SECONDS': EnvVar(
        'DAECORE_RERANK_STICKY_CPU_SECONDS', int, 60,
        'Seconds a custom adaptive reranker remains on CPU after GPU saturation',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RERANK_DECISION_CACHE_SEC': EnvVar(
        'DAECORE_RERANK_DECISION_CACHE_SEC', int, 10,
        'Seconds a custom adaptive reranker caches its GPU/CPU route decision',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RERANK_FUNCWORD_THRESHOLD': EnvVar(
        'DAECORE_RERANK_FUNCWORD_THRESHOLD', float, 0.20,
        'Function-word ratio at/above which a query classifies as question-'
        'shape; 0.20 sits between keyword extracts (~6%) and full questions '
        '(~30%) measured on internal keyword vs question query samples',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_DISABLE_RERANKER': EnvVar(
        'DAECORE_DISABLE_RERANKER', bool, False,
        'Hard-disable reranker entirely', OwnerCategory.SEARCH,
    ),
    'DAECORE_PARAPHRASE_ROUTE': EnvVar(
        'DAECORE_PARAPHRASE_ROUTE', bool, True,
        'Enable paraphrase router (default ON)', OwnerCategory.SEARCH,
    ),
    'DAECORE_RECALL_LOCAL_BOOST': EnvVar(
        'DAECORE_RECALL_LOCAL_BOOST', float, 0.5,
        'Additive rank-pseudo-score boost applied to active-workspace (local) '
        'rows under the "global" cross-workspace posture, in normalized rank '
        'space (each row scores (len-index)/len in (0,1]); 0.5 lifts a local '
        'row by half the full rank span. Conservative entry value; eval-tuned. '
        '0 disables the boost (pure relevance).',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RECALL_FOREIGN_FLOOR': EnvVar(
        'DAECORE_RECALL_FOREIGN_FLOOR', float, -1.0,
        'Dense-cosine floor a FOREIGN-workspace row must clear to be admitted '
        'under the "global" posture; local rows are floor-exempt. -1.0 (default) '
        'means "use the embedder-calibrated early-exit floor" (_dense_thresholds_for). '
        'Any value in [0,1] overrides with an explicit floor. Eval-tuned.',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_ADAPTIVE_TOPK': EnvVar(
        'DAECORE_ADAPTIVE_TOPK', str, 'on',
        'Adaptive retrieval expansion: on | off', OwnerCategory.SEARCH,
    ),
    'DAECORE_USE_GPU': EnvVar(
        'DAECORE_USE_GPU', str, '',
        'Provider override: "" (auto) | cuda | dml | directml | cpu | off',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_ORT_INTRA_OP_THREADS': EnvVar(
        'DAECORE_ORT_INTRA_OP_THREADS', int, 0,
        'Intra-op thread cap for resident ONNX sessions; 0 = auto (min(4, cpu_count))',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_EMBED_BATCH_SIZE': EnvVar(
        'DAECORE_EMBED_BATCH_SIZE', int, 64,
        'Embedder batch size', OwnerCategory.SEARCH,
    ),
    'DAECORE_DML_EMBED_BATCH': EnvVar(
        'DAECORE_DML_EMBED_BATCH', int, 0,
        'Max embed batch on DirectML, where the gte-modernbert seq-512 attention '
        '(batch x seq x seq) OOMs a small GPU with no recovery — a DML OOM kills '
        'the session, so this caps to AVOID the OOM, never retries it. 0 (default) '
        '= auto: derive the cap from detected VRAM (8GB-class -> 16, the '
        'measured-safe max where batch 24 already spills ~7x slower; larger GPUs '
        'scale up conservatively). >0 = pin the cap explicitly (per-machine '
        'tuning). <0 = disable the cap (advanced/non-OOM hardware). CPU/CUDA '
        'ignore it.',
        OwnerCategory.SEARCH,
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
        'memory) | coresident | sequential | cpu | offline. A forced mode is '
        'honored verbatim and may overcommit available memory.',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RESIDENCY_PROBE': EnvVar(
        'DAECORE_RESIDENCY_PROBE', str, 'auto',
        'Memory probe for the residency decision: auto (default; probe VRAM/RAM) '
        '| off (kill switch — force an all-unknown snapshot, no GPU/psutil probe).',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_VRAM_RESERVE_MB': EnvVar(
        'DAECORE_VRAM_RESERVE_MB', int, 0,
        'VRAM (MiB) held back from residency fit checks. 0 (default) = auto: '
        'max(1024, 10% of total). >0 pins the reserve explicitly and wins even '
        'below the auto floor.',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RAM_RESERVE_MB': EnvVar(
        'DAECORE_RAM_RESERVE_MB', int, 0,
        'Host RAM (MiB) held back from residency fit checks. 0 (default) = auto '
        '(2048). >0 pins the reserve explicitly.',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_RESULT_CACHE': EnvVar(
        'DAECORE_RESULT_CACHE', bool, True,
        'Enable in-memory recall result cache', OwnerCategory.SEARCH,
    ),
    'DAECORE_WARMUP_SKIP_REBUILD': EnvVar(
        'DAECORE_WARMUP_SKIP_REBUILD', bool, False,
        'Skip rebuild during warmup (debug)', OwnerCategory.SEARCH,
    ),
    'DAECORE_EAGER_LOAD': EnvVar(
        'DAECORE_EAGER_LOAD', bool, True,
        'Initialize and prime recall models during background daemon startup '
        'instead of charging first use; sessions remain warm for the daemon '
        'lifetime. Set to false to use lazy loading',
        OwnerCategory.SEARCH,
    ),

    # === LoRA bundles (opt-in; modules dormant) ===
    'DAECORE_LORA_ONNX_DIR': EnvVar(
        'DAECORE_LORA_ONNX_DIR', Path, None,
        'Local LoRA embedder bundle directory (opt-in)',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_LORA_RERANKER_DIR': EnvVar(
        'DAECORE_LORA_RERANKER_DIR', Path, None,
        'Local LoRA reranker bundle directory (opt-in)',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_COMPREHENSION_CLASSIFIER_DIR': EnvVar(
        'DAECORE_COMPREHENSION_CLASSIFIER_DIR', Path, None,
        'Comprehension-classifier model directory (opt-in). When unset or '
        'missing, facet stamping is deterministic-only (frontmatter/override '
        'seeds) and free-form remember() stamps observation',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_BUNDLE_CACHE': EnvVar(
        'DAECORE_BUNDLE_CACHE', Path, None,
        'Override bundle download cache dir', OwnerCategory.SEARCH,
    ),
    'DAECORE_BUNDLE_REGISTRY_OWNER': EnvVar(
        'DAECORE_BUNDLE_REGISTRY_OWNER', str, 'tuan-hg',
        'GitHub namespace for bundle distribution', OwnerCategory.SEARCH,
    ),
    'DAECORE_BUNDLE_REGISTRY_REPO': EnvVar(
        'DAECORE_BUNDLE_REGISTRY_REPO', str, 'daecore',
        'GitHub repo name for bundle distribution', OwnerCategory.SEARCH,
    ),
    'DAECORE_ALLOW_ARBITRARY_BUNDLES': EnvVar(
        'DAECORE_ALLOW_ARBITRARY_BUNDLES', bool, False,
        'Disable bundle namespace allow-list (UNSAFE)',
        OwnerCategory.SEARCH,
    ),
    'DAECORE_ALLOW_ARBITRARY_MODELS': EnvVar(
        'DAECORE_ALLOW_ARBITRARY_MODELS', bool, False,
        'Allow non-fastembed, non-LoRA model IDs', OwnerCategory.SEARCH,
    ),
    'DAECORE_ALLOW_EMBEDDER_MISMATCH': EnvVar(
        'DAECORE_ALLOW_EMBEDDER_MISMATCH', bool, False,
        'Allow embedder mismatch vs index signature',
        OwnerCategory.SEARCH,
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
    'DAECORE_QUERY_LOG': EnvVar(
        'DAECORE_QUERY_LOG', bool, True,
        'Enable query log writes', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_QUERY_LOG_PATH': EnvVar(
        'DAECORE_QUERY_LOG_PATH', Path, None,
        'Override queries.jsonl path', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_REINDEX_LOG_PATH': EnvVar(
        'DAECORE_REINDEX_LOG_PATH', Path, None,
        'Override reindex.jsonl path', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_SALIENCE_LOG': EnvVar(
        'DAECORE_SALIENCE_LOG', bool, True,
        'Enable Salience fire/nudge/skip decision-audit log writes',
        OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_SALIENCE_LOG_PATH': EnvVar(
        'DAECORE_SALIENCE_LOG_PATH', Path, None,
        'Override salience_decisions.jsonl path', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_NEAR_DUP_SHADOW': EnvVar(
        'DAECORE_NEAR_DUP_SHADOW', str, 'metadata',
        'Shadow capture of write-time near-duplicate gate decisions: '
        '"off"/"0" disables, "metadata" (default) records content-free '
        'evidence rows so the suppression rate accrues, "full" additionally '
        'captures the suppressed candidate wording verbatim for a labeling '
        'campaign — an explicit opt-in because the sink is plaintext outside '
        'the encrypted store. Unrecognized values read as "metadata". Capture '
        'is observation only and never changes what the gate does',
        OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_NEAR_DUP_SHADOW_PATH': EnvVar(
        'DAECORE_NEAR_DUP_SHADOW_PATH', Path, None,
        'Override near_dup_shadow.jsonl path', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_NEAR_DUP_SHADOW_MAX_BYTES': EnvVar(
        'DAECORE_NEAR_DUP_SHADOW_MAX_BYTES', int, 67_108_864,
        'Byte cap for near_dup_shadow.jsonl. At the cap capture saturates '
        '(new rows drop, surfaced on stderr and in the report) rather than '
        'rotating away old evidence. <= 0 removes the bound',
        OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_EVAL_CANDIDATES': EnvVar(
        'DAECORE_EVAL_CANDIDATES', bool, True,
        'Enable eval-candidate mining', OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_EVAL_CANDIDATES_PATH': EnvVar(
        'DAECORE_EVAL_CANDIDATES_PATH', Path, None,
        'Override eval_candidates.jsonl path',
        OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_EVAL_CANDIDATE_LOW_SCORE': EnvVar(
        'DAECORE_EVAL_CANDIDATE_LOW_SCORE', float, 0.45,
        'Score below which a candidate is flagged as weak-recall',
        OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_EVAL_CANDIDATE_AMBIGUITY_CEILING': EnvVar(
        'DAECORE_EVAL_CANDIDATE_AMBIGUITY_CEILING', float, 0.05,
        'Max top-2 score delta to flag as ambiguous result',
        OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_EVAL_CANDIDATE_AMBIGUITY_DELTA': EnvVar(
        'DAECORE_EVAL_CANDIDATE_AMBIGUITY_DELTA', float, 0.02,
        'Min absolute score required between top-1 and top-2 to mark non-ambiguous',
        OwnerCategory.OBSERVABILITY,
    ),
    'DAECORE_EVAL_CANDIDATE_UNDERFILLED_FLOOR': EnvVar(
        'DAECORE_EVAL_CANDIDATE_UNDERFILLED_FLOOR', int, 3,
        'Minimum chunk count below which the response is flagged underfilled',
        OwnerCategory.OBSERVABILITY,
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
        documented=False,
    ),

    # === UI banner ===
    'DAECORE_BANNER': EnvVar(
        'DAECORE_BANNER', bool, True,
        'Show CLI banner on subcommand boot', OwnerCategory.UI,
    ),
    'DAECORE_BANNER_STYLE': EnvVar(
        'DAECORE_BANNER_STYLE', str, 'minimal',
        'Banner style: minimal | classic | none', OwnerCategory.UI,
    ),

    # === Server / MCP ===
    'DAECORE_MCP_ALLOW_REFRESH': EnvVar(
        'DAECORE_MCP_ALLOW_REFRESH', bool, False,
        'Allow the MCP refresh_archive tool to mutate',
        OwnerCategory.SERVER,
    ),
    'DAECORE_AUTO_REFRESH_ON_STALE': EnvVar(
        'DAECORE_AUTO_REFRESH_ON_STALE', bool, False,
        'Auto-trigger refresh when a read path detects a stale index',
        OwnerCategory.SERVER,
    ),
    'DAECORE_MCP_RATE_LIMIT_PER_MIN': EnvVar(
        'DAECORE_MCP_RATE_LIMIT_PER_MIN', int, 60,
        'Per-client per-tool MCP call cap over a rolling minute',
        OwnerCategory.SERVER,
    ),
    'DAECORE_MCP_TOOL_TIMEOUT_SEC': EnvVar(
        'DAECORE_MCP_TOOL_TIMEOUT_SEC', float, 30.0,
        'Native per-tool MCP execution timeout in seconds; 0 disables',
        OwnerCategory.SERVER,
    ),

    # === Daemon ===
    'DAECORE_DAEMON_MODE': EnvVar(
        'DAECORE_DAEMON_MODE', str, 'auto',
        'Daemon mode: auto | off | force', OwnerCategory.DAEMON,
    ),
    'DAECORE_DAEMON_URL': EnvVar(
        'DAECORE_DAEMON_URL', str, None,
        'Override daemon URL for client connections',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_DAEMON_PORT': EnvVar(
        'DAECORE_DAEMON_PORT', int, 7424,
        'Daemon HTTP port', OwnerCategory.DAEMON,
    ),
    'DAECORE_SPAWN_TIMEOUT': EnvVar(
        'DAECORE_SPAWN_TIMEOUT', int, 60,
        'Daemon spawn /health probe timeout (sec); ONNX cold start can take '
        '30-60s on first daemon spawn, so 15s was insufficient',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_LAUNCHER_SPAWN_BUDGET_SEC': EnvVar(
        'DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', float, 30.0,
        'Overall daemon auto-spawn budget before the launcher gives up',
        OwnerCategory.DAEMON,
    ),
    'DAECORE_IDLE_TIMEOUT_SEC': EnvVar(
        'DAECORE_IDLE_TIMEOUT_SEC', int, 28800,
        'Idle seconds before daemon auto-shutdown (default 28800 = 8h, matching '
        'the CLI/hook default); 0 disables', OwnerCategory.DAEMON,
    ),
    'DAECORE_UPDATE_CHECK': EnvVar(
        'DAECORE_UPDATE_CHECK', bool, True,
        'Allow passive stable-release checks and notices; set to 0 to disable. '
        'Explicit daecore update always checks live.', OwnerCategory.DAEMON,
    ),

    # === Salience ===
    'DAECORE_SALIENCE_ENABLED': EnvVar(
        'DAECORE_SALIENCE_ENABLED', bool, True,
        'Enable the Salience efferent firing engine + /salience/evaluate route',
        OwnerCategory.SALIENCE,
    ),
    'DAECORE_ADVISORY_TOKEN_BUDGET': EnvVar(
        'DAECORE_ADVISORY_TOKEN_BUDGET', int, 15000,
        'Per-session advisory token budget for pre-attentive Salience reminders',
        OwnerCategory.SALIENCE,
    ),
    'DAECORE_NUDGE_COOLDOWN_SECONDS': EnvVar(
        'DAECORE_NUDGE_COOLDOWN_SECONDS', int, 0,
        'Frequency cap (seconds) on the generic "utilize Daecore" adoption '
        'nudge; 0 disables nudging',
        OwnerCategory.SALIENCE,
    ),

    # === Security ===
    'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': EnvVar(
        'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', bool, False,
        'Explicitly allow machine-derived encryption key fallback for development only.',
        OwnerCategory.SECURITY,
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

    Raises ``KeyError`` if ``name`` is not registered.
    """
    spec = REGISTRY[name]
    raw = os.environ.get(name)
    if raw is None or raw.strip() == '':
        return spec.default if default is None else default
    return _coerce(raw, spec.type_)


def unknown_env_vars() -> list[str]:
    """Return ``DAECORE_*`` env vars present in os.environ but not registered."""
    return sorted(k for k in os.environ if k.startswith('DAECORE_') and k not in REGISTRY)


__all__ = [
    'EnvVar',
    'OwnerCategory',
    'REGISTRY',
    'get',
    'unknown_env_vars',
]
