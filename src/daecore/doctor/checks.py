"""Doctor diagnostic checks.

Each ``_check_*`` function inspects one slice of install + workspace state
and returns a :class:`DoctorFinding` carrying ``(name, status, message,
payload)`` where ``status`` is one of ``OK``, ``WARN``, ``FAIL``, ``SKIP``,
or ``INFO``. The optional ``payload`` field carries structured data for
downstream reconciliation without regex-parsing the English message.
Checks are pure read-only inspectors
of disk + process state. Remediations live in
:mod:`daecore.doctor.remediation` and are keyed by the same ``name`` so
``daecore doctor --fix`` can route findings to fixers.

Public surface:
  - :func:`run_all_checks` — run every check in the registry; returns
    ``(checks, memory_stats)`` for the orchestrator to consume.
  - :func:`find_check` — look up a single check function by its
    registered name (used by ``--fix`` retry paths).
  - :data:`CHECK_REGISTRY` — ordered ``(name, callable)`` pairs.
  - :func:`status_summary`, :func:`report`, :func:`safe_run_check`,
    :func:`run_fix` — rendering + dispatch helpers used by ``cmd_doctor``.

The ``_check_*`` functions stay underscored: callers go through
:func:`run_all_checks` or :data:`CHECK_REGISTRY` rather than naming the
individual checks. Test files that need to exercise one check in
isolation may import the underscored symbol directly; that is an
explicit test-only hook, not a public API.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore import envconf, term
from daecore.daemon.identity import runtime_fingerprint
from daecore.doctor.setup_drift import HOOK_TARGETS, collect_setup_sentinel_issues
from daecore.doctor.signals import DoctorFinding, EncStoreFailure
from daecore.inference.accelerator import (
    accelerator_notice,
    choose_runtime_install,
    detect_accelerator_status,
    format_runtime_install_hint,
)
from daecore.paths import home
from daecore.setup.fs_probe import probe_daecore_home, read_virtualization_ack

# === Individual checks ===

try:
    import watchdog as _watchdog  # noqa: F401
    _WATCHDOG_AVAILABLE = True
except ImportError:
    _WATCHDOG_AVAILABLE = False


def _check_python() -> DoctorFinding:
    import sys as _s
    v = _s.version_info
    if (v.major, v.minor) < (3, 12):
        return DoctorFinding('python', 'FAIL', f'{v.major}.{v.minor} — daecore requires Python ≥ 3.12')
    return DoctorFinding('python', 'OK', f'{v.major}.{v.minor}.{v.micro}')


def _check_runtime_install_isolation() -> DoctorFinding:
    """Warn when the active runtime is editable/source-backed."""
    from daecore.setup.render import runtime_project_location

    source_backed = runtime_project_location()
    if source_backed is None:
        return DoctorFinding('runtime-install', 'OK', 'non-editable Daecore package runtime')
    return DoctorFinding(
        'runtime-install',
        'WARN',
        f'active Daecore package is editable/source-backed at {source_backed}. MCP host configs '
        'created from this interpreter use live source code; install a '
        'non-editable wheel/pipx runtime for normal daemon use, or pass '
        '--allow-editable-runtime only for deliberate Daecore development.',
    )


def _check_fs_virtualization() -> DoctorFinding:
    """Surface virtualized-filesystem risk and permanent acknowledgements."""
    acknowledgement = read_virtualization_ack()
    finding = probe_daecore_home()
    if acknowledgement is not None:
        kind = str(acknowledgement.get('kind') or 'unknown')
        path = str(acknowledgement.get('path') or 'unknown path')
        action_hint = str(
            acknowledgement.get('action_hint')
            or 'Move DAECORE_HOME to a local-only path.'
        )
        return DoctorFinding(
            'fs-virtualization',
            'WARN',
            'fs_virtualization_acknowledged: install was forced under '
            f'{kind} at {path}. {action_hint}',
        )
    if finding is not None:
        return DoctorFinding(
            'fs-virtualization',
            'FAIL',
            'Daecore home is under a known virtualized filesystem. '
            f'{finding.detail} Re-run install after moving DAECORE_HOME, '
            'or pass --force-virtualized-fs to acknowledge data-integrity risk. '
            f'{finding.action_hint}',
        )
    return DoctorFinding(
        'fs-virtualization',
        'OK',
        'Daecore home is not under a known virtualized filesystem.',
    )


def _check_runtime_current() -> DoctorFinding:
    """Report on ``runtime/current`` health via :mod:`daecore.daemon.runtime`.

    Outcomes:

    - ``OK`` when no pointer exists (auto-update not configured — normal
      on fresh installs).
    - ``OK`` when the pointer resolves to an existing target.
    - ``FAIL`` when the pointer exists but the target is gone (BROKEN).
      The registered remediation calls ``runtime.find_repair_target`` +
      ``runtime.flip_to`` to repoint to the newest valid candidate.
    """
    from daecore.daemon import runtime
    h = runtime.health()
    if h.state == runtime.RuntimeState.BROKEN:
        msg = f'pointer → {h.current_target} (target missing)'
        if h.has_repair_target:
            msg += '; repair target available'
        return DoctorFinding('runtime-current', 'FAIL', msg)
    if h.current_target is None:
        return DoctorFinding('runtime-current', 'OK', 'no runtime pointer (auto-update not configured)')
    return DoctorFinding('runtime-current', 'OK', f'pointer → {h.current_target}')


def _check_sqlite_vec() -> DoctorFinding:
    try:
        import sqlite_vec  # noqa: F401
    except ImportError as e:
        return DoctorFinding('sqlite-vec', 'FAIL', f'import failed ({e}); reinstall daecore')
    return DoctorFinding('sqlite-vec', 'OK', 'importable')


def _check_embedder_cache(config) -> DoctorFinding:
    """Best-effort: check if the configured embedder is locally cached."""
    name = config.embedder_model
    # `daecore/...` is a local LoRA bundle — check the ONNX dir env or default.
    if name.startswith('daecore/'):
        bundle_dir = envconf.get('DAECORE_LORA_ONNX_DIR')
        if not bundle_dir:
            try:
                from daecore.inference.lora_embedder import DEFAULT_ONNX_DIR
                bundle_dir = str(DEFAULT_ONNX_DIR)
            except Exception:
                return DoctorFinding('embedder', 'WARN', f'{name} (LoRA path unresolvable; set DAECORE_LORA_ONNX_DIR)')
        bundle_path = Path(bundle_dir)
        if not bundle_path.exists():
            return DoctorFinding('embedder', 'FAIL', f'{name} bundle missing at {bundle_path}')
        return DoctorFinding('embedder', 'OK', f'{name} bundle at {bundle_path}')
    # Hugging Face / fastembed model — heuristic across both cache roots.
    candidates = _model_cache_candidates(name)
    for c in candidates:
        if c.exists():
            return DoctorFinding('embedder', 'OK', f'{name} cached at {c}')
    return DoctorFinding(
        'embedder', 'WARN',
        f'{name} not found in local model caches — run `daecore setup` to pre-download',
    )


def _check_reranker_cache(config) -> DoctorFinding:
    name = config.reranker_model
    if name.startswith('daecore/'):
        # Explicit bring-your-own bundle path wins; trust the operator's dir.
        bundle_dir = envconf.get('DAECORE_LORA_RERANKER_DIR')
        if bundle_dir:
            if not Path(bundle_dir).exists():
                return DoctorFinding('reranker', 'FAIL', f'{name} bundle missing at {bundle_dir}')
            return DoctorFinding('reranker', 'OK', f'{name} at {bundle_dir}')
        # No env override: probe the AUTO-STAGED bundle dir the runtime resolves
        # via `make_reranker`, so a correctly download-on-demand-staged default
        # reranker reports OK instead of a spurious "set DAECORE_LORA_RERANKER_DIR"
        # WARN. Only WARN when the bundle is genuinely not staged yet.
        try:
            from daecore.inference.lora_reranker import (
                RERANK_BUNDLE_SPECS,
                _bundle_dir_for_model_id,
                _bundle_staged_ok,
            )
            staged_dir = _bundle_dir_for_model_id(name)
            spec = RERANK_BUNDLE_SPECS.get(name)
        except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
            return DoctorFinding(
                'reranker', 'WARN',
                f'{name} (bundle path unresolvable: {type(exc).__name__}; '
                'set DAECORE_LORA_RERANKER_DIR)',
            )
        if spec is not None and _bundle_staged_ok(staged_dir, spec):
            return DoctorFinding('reranker', 'OK', f'{name} staged at {staged_dir}')
        if spec is None:
            # Unknown daecore/ id with no env override: a bring-your-own bundle
            # that hasn't been placed on disk.
            return DoctorFinding(
                'reranker', 'WARN',
                f'{name} (unknown bundle id; set DAECORE_LORA_RERANKER_DIR)',
            )
        return DoctorFinding(
            'reranker', 'WARN',
            f'{name} not staged at {staged_dir} — run `daecore warm`',
        )
    for candidate in _model_cache_candidates(name):
        if candidate.exists():
            return DoctorFinding('reranker', 'OK', f'{name} cached at {candidate}')
    return DoctorFinding(
        'reranker', 'WARN',
        f'{name} not found in local model caches — run `daecore setup`',
    )


def _check_classifier_cache(config) -> DoctorFinding:
    """Surface the comprehension-classifier staging state.

    The classifier is opt-in and fail-soft: when neither an explicit
    ``DAECORE_COMPREHENSION_CLASSIFIER_DIR`` nor a staged bundle resolves, facet
    stamping degrades silently to deterministic/observation mode. That silent
    degradation is exactly the latent leak this check exists to catch.

    Outcomes:
      - OK         — an env-override dir or a staged bundle resolves.
      - ACTIVATION — the feature is APPLICABLE (an index exists, so facet
                     stamping is meaningful) but the bundle is not staged. Loud
                     (exit-1) so an install that never warmed the classifier
                     cannot read as success. Run ``daecore warm``.
      - WARN       — applicable but mis-configured (env override points at a
                     non-directory): a config error, not plain inactivity.
      - SKIP       — not applicable yet (no index built), so stamping has
                     nothing to stamp; staying loud here would be false noise.
    """
    from daecore.inference import comprehension_classifier as cc

    override = envconf.get('DAECORE_COMPREHENSION_CLASSIFIER_DIR')
    if override:
        path = Path(str(override))
        if path.is_dir():
            return DoctorFinding('classifier', 'OK', f'classifier dir at {path} (env override)')
        return DoctorFinding(
            'classifier', 'WARN',
            f'DAECORE_COMPREHENSION_CLASSIFIER_DIR={path} is not a directory — '
            'facet stamping degraded to deterministic/observation',
        )
    staged = cc._classifier_bundle_dir()
    if cc._classifier_staged_ok(staged, cc.CLASSIFIER_BUNDLE):
        return DoctorFinding('classifier', 'OK', f'comprehension classifier staged at {staged}')
    # Applicability predicate: the classifier only matters once there is an
    # index to stamp facets onto. On a fresh install with no index yet, an
    # unstaged classifier is not an inactive-applicable feature — it is a
    # not-yet-applicable one, so SKIP rather than fire loud.
    index_applicable = False
    try:
        index_applicable = Path(config.index_path).exists()
    except Exception:  # noqa: BLE001 — config shape guard; default to not-applicable
        index_applicable = False
    if not index_applicable:
        return DoctorFinding(
            'classifier', 'SKIP',
            'comprehension classifier not staged and no index built yet — '
            'facet stamping not applicable until `daecore refresh`',
        )
    return DoctorFinding(
        'classifier', 'ACTIVATION',
        'comprehension classifier not staged — facet stamping degraded to '
        'deterministic/observation; run `daecore warm` to activate it',
    )


def _model_cache_candidates(name: str) -> list[Path]:
    # Single source of truth lives in the low-level warm helper; doctor consumes
    # it so the probe can't drift between the health check and the warm-skip.
    from daecore.inference.warm import model_cache_candidates
    return model_cache_candidates(name)


def _check_admission_prototypes(config) -> DoctorFinding:
    """Surface the health of the corpus-admission Stage-2 prototype axis: the
    in-wheel knowledge-vs-junk exemplar set (``data/admission_prototypes.jsonl``,
    loaded via ``admission_prototypes.load_prototypes()``) and its fingerprint-
    keyed embedded-vector cache under ``<home>/admission/prototype_cache/``.

    This covers only the STATIC prototype artifact and its embedder-global
    vector cache -- both available without a live index. The per-workspace
    admission-decision cache and an uncertain-band-rate signal need real
    per-workspace history to measure against and are a separate, later check.

    Outcomes:
      - FAIL -- the in-wheel prototype set fails to load, or loads with an
        empty knowledge or junk class. ``ProtoScorer`` requires at least one
        exemplar of each class and raises on first use in that state, so
        Stage-2 would be broken for every workspace until the package data
        is repaired.
      - WARN -- a thin-but-nonzero class (fewer than the ``mean_top3`` mode's
        own nearest-neighbor count, degrading that mode to mean-of-all), the
        vector cache has not been created yet (normal on a fresh install, or
        a workspace that has never run a real Stage-2 embed pass -- the
        cache is built lazily on first use), or the cache file is present but
        corrupt/unparseable (``ProtoScorer`` treats the same failure shapes
        as a cache miss and silently re-embeds + overwrites on the next
        Stage-2 pass, so this self-heals rather than staying broken).
      - OK -- the prototype set loads with both classes populated, and the
        vector cache (when present) parses with non-empty vectors.
    """
    from daecore.admission_prototypes import _MEAN_TOP_K, ProtoScorer, load_prototypes

    try:
        prototypes = load_prototypes()
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'admission-prototypes', 'FAIL',
            f'in-wheel prototype set failed to load ({type(exc).__name__}: {exc}) — '
            'Stage-2 admission fails open on every uncertain file (no confident '
            'exclude) until the daecore package data is repaired (reinstall daecore).',
        )

    n_knowledge = sum(1 for p in prototypes if p.label == 'knowledge')
    n_junk = sum(1 for p in prototypes if p.label == 'junk')
    counts_detail = f'{n_knowledge} knowledge / {n_junk} junk exemplars'

    if n_knowledge == 0 or n_junk == 0:
        return DoctorFinding(
            'admission-prototypes', 'FAIL',
            f'prototype set has {counts_detail} — scoring requires at least one '
            'exemplar of each class and raises on first use; Stage-2 is broken '
            'until data/admission_prototypes.jsonl is repaired.',
        )

    warnings: list[str] = []
    if n_knowledge < _MEAN_TOP_K or n_junk < _MEAN_TOP_K:
        warnings.append(
            f'prototype set is thin ({counts_detail}); fewer than the mean_top3 '
            f"mode's own k={_MEAN_TOP_K} in a class degrades that mode to "
            'mean-of-all (harmless for the default nearest mode) — verify '
            'data/admission_prototypes.jsonl was not truncated'
        )

    # Pure path/fingerprint computation below -- constructing a ProtoScorer
    # never embeds (that happens lazily inside .score_batch/._ensure_loaded,
    # neither of which this check calls), so this cannot itself trigger the
    # embed pass it exists to report on.
    def _unused_embed_fn(_texts):
        raise AssertionError('admission-prototypes doctor check must never embed')

    scorer = ProtoScorer(
        embed_fn=_unused_embed_fn,
        embedder_fingerprint=config.embedder_model,
        prototypes=prototypes,
    )
    cache_path = scorer._cache_path()
    cache_detail = f'vector cache warm at {cache_path}'

    if not cache_path.exists():
        warnings.append(
            f'vector cache not yet created at {cache_path} — built lazily on the '
            'first Stage-2 embed pass for a workspace using the discovery cascade; '
            'run `daecore refresh` (or `daecore discover`) there to warm it'
        )
    else:
        try:
            raw = json.loads(cache_path.read_text(encoding='utf-8'))
            know_vecs, junk_vecs = raw['knowledge_vectors'], raw['junk_vectors']
            if not know_vecs or not junk_vecs:
                raise ValueError('empty knowledge_vectors or junk_vectors')
        except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
            # `ProtoScorer._read_cache` treats these same failure shapes as a
            # cache miss and silently re-embeds + overwrites on the next
            # Stage-2 pass -- self-healing, so this WARNs rather than FAILs
            # (same tier as "not yet created").
            warnings.append(
                f'vector cache at {cache_path} is corrupt/unparseable '
                f'({type(exc).__name__}: {exc}); self-heals on the next Stage-2 pass'
            )
        else:
            cache_detail = (
                f'vector cache warm at {cache_path} '
                f'({len(know_vecs)} knowledge / {len(junk_vecs)} junk vectors)'
            )

    if warnings:
        return DoctorFinding(
            'admission-prototypes', 'WARN', f'{counts_detail}; ' + '; '.join(warnings),
        )
    return DoctorFinding('admission-prototypes', 'OK', f'{counts_detail}; {cache_detail}')


def _check_index(config) -> DoctorFinding:
    p = Path(config.index_path)
    if not p.exists():
        return DoctorFinding('index', 'WARN', f'{p} does not exist — run `daecore refresh` to build it')
    try:
        size_mb = p.stat().st_size / (1024 * 1024)
    except OSError as e:
        return DoctorFinding('index', 'FAIL', f'cannot stat {p}: {e}')
    return DoctorFinding('index', 'OK', f'{p} ({size_mb:.1f} MB)')


def _check_schema(config) -> DoctorFinding:
    from daecore import storage
    p = Path(config.index_path)
    if not p.exists():
        return DoctorFinding('schema', 'SKIP', 'no index yet')
    try:
        conn = storage.open_db(str(p))
    except Exception as e:
        return DoctorFinding('schema', 'FAIL', f'open_db failed: {e}')
    try:
        try:
            stored_version = storage.get_meta(conn, 'schema_version')
        except Exception as e:
            return DoctorFinding('schema', 'FAIL', f'meta read failed: {e}')
        chunks = storage.get_chunk_count(conn)
        # Fail-closed: if daecore.storage stops exposing SCHEMA_VERSION as a
        # module-level constant the check has nothing to compare against.
        # Default-to-stored would silently always pass; surface the bug.
        if not hasattr(storage, 'SCHEMA_VERSION'):
            return DoctorFinding(
                'schema', 'FAIL',
                'daecore.storage missing SCHEMA_VERSION — package corruption?',
            )
        expected = str(storage.SCHEMA_VERSION)
        if stored_version is None:
            return DoctorFinding('schema', 'FAIL', 'no schema_version recorded — corrupt index')
        if stored_version != expected:
            return DoctorFinding(
                'schema', 'FAIL',
                f'index schema_version={stored_version}, package expects {expected} '
                f'— run `daecore refresh` to rebuild',
            )
        return DoctorFinding('schema', 'OK', f'v{stored_version} ({chunks} chunks)')
    finally:
        conn.close()


def _check_embed_geometry(config) -> DoctorFinding:
    """Flag when the built index's dense embedding geometry no longer matches
    the configured effective sequence budget (``max_seq_len``).

    A change to the retrieval clamp (e.g. ``DENSE_SEQUENCE_BUDGET`` 512->1024)
    re-geometries every dense vector, but the embedder model id AND dim are
    unchanged -- so neither the index's ``embedder_model`` / ``embedder_dim``
    meta nor the warm-rebuild cache (``_read_existing_embeddings``, which keys on
    model-id/dim) observes it. ``Config.index_signature()`` folds the resolved
    clamp into ``daecore_meta.config_hash``, so a clamp change flips the stored
    config_hash; this check surfaces that drift and points at the efficient
    remediation: ``daecore refresh --reembed-only`` re-embeds every chunk at
    the new clamp WITHOUT re-walking the corpus. A plain ``daecore refresh``
    also re-embeds the affected chunks once it detects the drift, but it
    re-walks/re-parses/re-classifies first, so it is heavier.

    The stored config_hash covers the whole index-affecting config, so this WARN
    also lights up on a source / override / induce change -- the wording names
    both actions (reembed for a geometry-only change, plain refresh otherwise).

    Outcomes:
      - SKIP -- no index yet, or the index predates the config_hash meta
        (legacy; the ``schema`` / ``index`` checks cover that), or no comparable
        signature could be computed.
      - OK   -- the stored config signature matches the current config, so the
        index geometry is current at the reported effective budget.
      - WARN -- the stored config signature is stale; if the sequence budget
        changed, unchanged chunks retain the old truncation geometry until a
        reembed.
    """
    from daecore import storage
    from daecore.config.schema import _effective_embedder_max_seq

    budget = _effective_embedder_max_seq(config.embedder_model)
    p = Path(config.index_path)
    if not p.exists():
        return DoctorFinding(
            'embed-geometry', 'SKIP',
            f'no index yet — configured dense budget is {budget} tokens',
        )
    try:
        conn = storage.open_db(str(p))
    except Exception as e:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding('embed-geometry', 'SKIP', f'open_db failed: {e}')
    try:
        stored_hash = storage.get_meta(conn, 'config_hash')
    except Exception as e:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding('embed-geometry', 'SKIP', f'config_hash read failed: {e}')
    finally:
        conn.close()
    # A falsy stored hash is a legacy/degenerate index (pre-config_hash, or a
    # global build with no registered workspace). Not this check's job — the
    # `schema`/`index` checks own that surface, so stay quiet here.
    if not stored_hash:
        return DoctorFinding(
            'embed-geometry', 'SKIP',
            f'index has no config_hash yet — reembed to stamp it (budget {budget} tokens)',
        )
    try:
        expected = (
            config.registry_signature
            if config.is_global and config.registry_signature
            else config.index_signature()
        )
    except Exception as e:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding('embed-geometry', 'SKIP', f'signature compute failed: {e}')
    if not expected:
        return DoctorFinding(
            'embed-geometry', 'SKIP',
            f'no comparable config signature (dense budget {budget} tokens)',
        )
    if stored_hash == expected:
        return DoctorFinding(
            'embed-geometry', 'OK',
            f'index geometry current (dense budget {budget} tokens)',
        )
    return DoctorFinding(
        'embed-geometry', 'WARN',
        f'index config signature is stale (built under {stored_hash}, current is '
        f'{expected}); if the dense sequence budget changed, `daecore refresh '
        f'--reembed-only` is the fastest fix — it re-embeds every chunk at '
        f'{budget} tokens without re-walking the corpus. A plain `daecore refresh` '
        f'also re-embeds on geometry drift, but re-walks/parses/classifies first, '
        f'so it is heavier. For a non-geometry source/config change, a plain '
        f'`daecore refresh` is sufficient.',
    )


def _check_config(config) -> DoctorFinding:
    if config.config_path is None:
        # A missing daecore.toml is the canonical out-of-the-box state:
        # the package default supplies all necessary values and no file
        # is written at install time. Surfacing this as WARN would noise
        # up every fresh install — only a present-but-invalid toml
        # warrants operator attention.
        return DoctorFinding('config', 'OK', 'no daecore.toml — using package default')
    n_sources = len(config.sources)
    return DoctorFinding('config', 'OK', f'{config.config_path} ({n_sources} source[s])')


def _check_env_shadow(config) -> DoctorFinding:
    """Surface any env-var that's overriding the toml-declared model."""
    shadows = []
    env_embed = envconf.get('DAECORE_EMBED_MODEL')
    env_rerank = envconf.get('DAECORE_RERANKER')
    if env_embed:
        shadows.append(f'DAECORE_EMBED_MODEL={env_embed}')
    if env_rerank:
        shadows.append(f'DAECORE_RERANKER={env_rerank}')
    if not shadows:
        return DoctorFinding('env-shadow', 'OK', 'no env-vars overriding toml')
    return DoctorFinding('env-shadow', 'WARN', '; '.join(shadows) + ' (env overrides toml)')


def _check_gpu() -> DoctorFinding:
    """Heuristic GPU-provider detection — informational, never fails."""
    status = detect_accelerator_status()
    if status.import_error:
        return DoctorFinding('gpu', 'WARN', f'onnxruntime not importable ({status.import_error})')
    if status.accelerated_providers:
        return DoctorFinding('gpu', 'OK', f'available: {list(status.accelerated_providers)}')
    plan = choose_runtime_install(status)
    if plan is not None:
        return DoctorFinding(
            'gpu',
            'WARN',
            'GPU hardware detected but ONNX Runtime is CPU-only; '
            f'{format_runtime_install_hint(plan)}',
        )
    notice = accelerator_notice(status)
    if notice:
        return DoctorFinding('gpu', 'WARN', notice)
    return DoctorFinding(
        'gpu',
        'WARN',
        'CPU-only ONNX Runtime. Install onnxruntime-directml or onnxruntime-gpu '
        'for cold-refresh speedup when this machine has a compatible GPU.',
    )


def _check_source_quality(config) -> DoctorFinding:
    """Per-source post-refresh quality audit.

    For every ``[[sources]]`` block in ``daecore.toml``, surface anomalies
    that suggest the parser misfired or the auto-detect picked the wrong
    arm:

      - chunk_count == 0          → FAIL  (parser produced no output)
      - >80% chunks <50 chars     → WARN  (parser fragmenting or stub content)
      - chunk_count == 1          → WARN  (parser collapsed everything; likely shape mismatch)
      - parser_trace.band LOW/ABSTAIN → WARN  (shape detector was not confident;
                                              file dispatched to safe-superset)
      - facet-suppressed source w/ NULL content_types → WARN  (source-routed tool
                                              suppressed but chunks unstamped, so
                                              unreachable via its facet tool)
      - >10% chunks oversized + unsplit → WARN  (a bullet/record longer than
                                              MAX_SECTION_CHARS not run through the
                                              body splitter — truncates silently
                                              at the embedder window)

    Skipped silently when the config has no ``[[sources]]`` (default-template
    install) or when the index doesn't exist yet (``daecore refresh`` not run).
    """
    p = Path(config.index_path)
    if not p.exists():
        return DoctorFinding('source-quality', 'SKIP', 'no index')
    if not config.sources:
        return DoctorFinding('source-quality', 'SKIP', 'no [[sources]] in config')

    from daecore import storage
    try:
        conn = storage.open_db(str(p))
    except Exception as e:
        return DoctorFinding('source-quality', 'FAIL', f'open_db failed: {e}')

    try:
        cur = conn.cursor()
        try:
            rows = cur.execute(
                "SELECT source, COUNT(*) AS n, "
                "SUM(CASE WHEN length(content) < 50 THEN 1 ELSE 0 END) AS short_n "
                "FROM chunks GROUP BY source"
            ).fetchall()
        except Exception as e:
            return DoctorFinding('source-quality', 'FAIL', f'query failed: {e}')
        per_source = {row[0]: (row[1], row[2] or 0) for row in rows}

        # Shape-detection band arm: files whose detection verdict fell below the
        # confidence bar (parser_trace.band in LOW/ABSTAIN) were dispatched to
        # the safe-superset shape — surface them so the operator can review a
        # possibly mis-detected file. parser_trace is JSON in `metadata`;
        # NULL/absent band is excluded by the IN filter (pinned-parser chunks
        # have no parser_trace). Degrades to no-op if JSON1 is unavailable.
        low_abstain: dict[str, int] = {}
        try:
            for src_name, n_files in cur.execute(
                "SELECT source, COUNT(DISTINCT source_path) "
                "FROM chunks "
                "WHERE json_extract(metadata, '$.parser_trace.band') "
                "IN ('LOW', 'ABSTAIN') "
                "GROUP BY source"
            ).fetchall():
                low_abstain[src_name] = n_files
        except Exception:  # noqa: BLE001 — JSON1 missing / legacy index; arm is additive
            low_abstain = {}

        # Facet-suppression coverage arm: a source whose source-routed recall
        # tool is suppressed (decisions/rules/design source names, or trap
        # names/parsers) relies ENTIRELY on its facet tool, which matches on
        # `content_types`. Chunks left with NULL content_types (no override /
        # frontmatter AND no classifier — e.g. a partial warm where the
        # classifier bundle failed to download) are unreachable: no source tool,
        # no facet match. Surface them so the operator can add [[overrides]]
        # pins, `type:` frontmatter, or repair the classifier.
        from daecore.recall_policy import source_has_facet_recall
        suppressed = {s.name for s in config.sources if source_has_facet_recall(s)}
        stranded: dict[str, int] = {}
        if suppressed:
            try:
                for src_name, n in cur.execute(
                    "SELECT source, COUNT(*) FROM chunks "
                    "WHERE content_types IS NULL GROUP BY source"
                ).fetchall():
                    if src_name in suppressed and n:
                        stranded[src_name] = n
            except Exception:  # noqa: BLE001 — column missing / legacy index; arm is additive
                stranded = {}

        # Oversized-blob arm: a chunk longer than MAX_SECTION_CHARS that carries
        # no split-suffix is an unsplit blob that truncates at the embedder
        # window. The `sections` / plaintext paths split via `_split_long_body`
        # (section_path suffix `(part N/M)` / `part N/M` / `block N/M`), so this
        # targets the bullet / jsonl paths, where one oversized bullet or record
        # is NOT run through the splitter. Degrades to no-op on a legacy index
        # with no section_path column.
        from daecore.parsers.builtin import MAX_SECTION_CHARS
        oversized: dict[str, int] = {}
        try:
            for src_name, n_blob in cur.execute(
                "SELECT source, COUNT(*) FROM chunks "
                "WHERE length(content) > ? AND (section_path IS NULL OR ("
                "section_path NOT LIKE '%(part %/%' "
                "AND section_path NOT LIKE 'part %/%' "
                "AND section_path NOT LIKE 'block %/%')) "
                "GROUP BY source",
                (MAX_SECTION_CHARS,),
            ).fetchall():
                if n_blob:
                    oversized[src_name] = n_blob
        except Exception:  # noqa: BLE001 — section_path column missing / legacy index; arm is additive
            oversized = {}

        zero_chunks: list[str] = []
        short_dominant: list[str] = []
        single_chunk: list[str] = []
        for src in config.sources:
            n, short_n = per_source.get(src.name, (0, 0))
            if n == 0:
                zero_chunks.append(src.name)
                continue
            if n == 1:
                single_chunk.append(src.name)
                continue
            if short_n / n > 0.80:
                short_dominant.append(f'{src.name} ({100 * short_n // n}% short)')

        problems: list[str] = []
        if zero_chunks:
            problems.append(f"{len(zero_chunks)} zero-chunk: {', '.join(zero_chunks)}")
        if single_chunk:
            problems.append(f"{len(single_chunk)} single-chunk: {', '.join(single_chunk)}")
        if short_dominant:
            problems.append(f"{len(short_dominant)} short-dominant: {', '.join(short_dominant)}")
        if low_abstain:
            flagged = [
                f'{name} ({cnt} file{"" if cnt == 1 else "s"})'
                for name, cnt in sorted(low_abstain.items())
            ]
            problems.append(
                f"{len(low_abstain)} low-confidence shape detection: "
                f"{', '.join(flagged)}"
            )
        if stranded:
            flagged_s = [
                f'{name} ({n} chunk{"" if n == 1 else "s"})'
                for name, n in sorted(stranded.items())
            ]
            problems.append(
                f"{len(stranded)} facet-suppressed source(s) with unreachable "
                f"unstamped chunks (classifier missing? add [[overrides]] pins "
                f"or `type:` frontmatter): {', '.join(flagged_s)}"
            )
        blob_dominant = [
            f'{name} ({100 * n_blob // per_source[name][0]}% oversized)'
            for name, n_blob in sorted(oversized.items())
            if per_source.get(name, (0, 0))[0]
            and n_blob / per_source[name][0] > 0.10
        ]
        if blob_dominant:
            problems.append(
                f"{len(blob_dominant)} oversized-unsplit "
                f"(>{MAX_SECTION_CHARS}-char chunks, not split): "
                f"{', '.join(blob_dominant)}"
            )

        if zero_chunks:
            return DoctorFinding('source-quality', 'FAIL', '; '.join(problems))
        if problems:
            return DoctorFinding('source-quality', 'WARN', '; '.join(problems))
        return DoctorFinding(
            'source-quality', 'OK',
            f'{len(config.sources)} source(s) producing chunks',
        )
    finally:
        conn.close()


def _check_live_reindex(config) -> DoctorFinding:
    """Live reindex needs ``watchdog``; warn loudly if enabled-but-missing.

    Without this, ``[live_reindex] enabled = true`` silently degrades to
    "no auto-refresh" with only a stderr line at daecore-mcp boot. The
    user might not see that line until they wonder why edits aren't
    picked up.
    """
    if not config.live_reindex.enabled:
        return DoctorFinding('live-reindex', 'OK', 'disabled in [live_reindex]')
    if not _WATCHDOG_AVAILABLE:
        return DoctorFinding(
            'live-reindex',
            'INFO',
            '[live_reindex].enabled=true but `watchdog` not installed; '
            'live reindex is disabled until installed. Install with '
            '`pip install daecore[live]`.',
        )
    quiet = getattr(config.live_reindex, 'quiet_window_ms', '?')
    max_wait = getattr(config.live_reindex, 'max_wait_ms', '?')
    return DoctorFinding(
        'live-reindex',
        'OK',
        f'watchdog ready (quiet {quiet}ms, max-wait {max_wait}ms)',
    )


def _check_overlapping_sources(config) -> DoctorFinding:
    """Warn when two ``[[sources]]`` blocks resolve to overlapping files.

    Live-reindex uses first-match semantics on overlapping globs (the
    cheaper ``delta_update_for_file`` path); full ``refresh_archive``
    walks all sources and dedupes by chunk_id. The two paths diverge
    on overlap, so flagging it lets the user fix the config before
    drift surfaces as missing chunks. README documents the contract
    in the live-reindex section.
    """
    from daecore.parsers import expand_paths

    file_sets: list[tuple[str, set[Path]]] = []
    for source in config.sources:
        try:
            paths = {
                p.resolve()
                for p in expand_paths(
                    source.path,
                    source.path_glob,
                    source.glob,
                    source.recursive,
                    config.repo_root,
                    exclude_globs=source.exclude_globs,
                )
                if p.is_file()
            }
        except OSError:
            continue
        file_sets.append((source.name, paths))

    overlaps: list[str] = []
    for i, (name_a, set_a) in enumerate(file_sets):
        for name_b, set_b in file_sets[i + 1:]:
            shared = set_a & set_b
            if shared:
                # Show one example file so the user can grep their
                # config for the offending entry.
                example = next(iter(shared))
                overlaps.append(f'{name_a} ↔ {name_b} ({example.name})')

    if not overlaps:
        return DoctorFinding('source-globs', 'OK', f'{len(file_sets)} source(s); no overlaps')
    return DoctorFinding(
        'source-globs',
        'WARN',
        'overlapping sources (first-match on live-reindex): ' + '; '.join(overlaps[:3]),
    )


def _check_discovery_cascade_notice(config) -> DoctorFinding:
    """One-time notice: discovery cascade is defaulting AND has broadened the
    indexed corpus beyond a workspace's deliberately-declared ``[[sources]]``.

    ``[discovery] cascade`` defaults True (install-everything, see
    `DiscoveryConfig`): a ``daecore.toml`` written before the two-lane hybrid
    feature existed declares a narrow ``[[sources]]`` list with no
    ``[discovery]`` block at all, and the cascade silently sweeps the rest of
    the repo into the served corpus -- a least-privilege / data-exposure
    surprise for that operator. This check never changes the default or the
    indexing behavior; it only surfaces the choice so the operator makes it
    deliberately.

    Fires (INFO, non-blocking) only when ALL hold:
      1. ``config.sources`` is non-empty. ``config`` here is always the
         DECLARED-lane config: ``config.loader.load_config`` /
         ``_build_config`` never invoke the discovery-cascade merge (that
         only happens inside the indexer's build path, via
         ``retrieval.indexer._merge_discovery_lane``), so a non-empty
         ``sources`` IS the "deliberately declared" set -- it can never
         contain a cascade-synthesized entry. No re-parse of daecore.toml
         needed.
      2. ``not config.discovery.cascade_explicit`` -- the operator has not
         yet made an explicit ``[discovery] cascade = true|false`` choice.
         Setting either value counts as "operator decided" and self-silences
         this notice (see `DiscoveryConfig.cascade_explicit`).
      3. The last-built index actually contains chunks whose ``source`` is
         NOT one of the declared names -- empirical proof the cascade
         broadened the corpus, not just a config-shape guess.

    Detection for (3) deliberately avoids two fragile alternatives:
      - ``discovered_by`` (``admission.FileVerdict.discovered_by`` / the
        in-memory-only chunk key stamped at
        ``retrieval.indexer._stamp_chunks_from_plan``) is NEVER persisted:
        ``storage.insert_chunk``'s explicit column list has no such column
        and does not fold it into the ``metadata`` JSON blob either, so it
        cannot be queried back out of ``chunks``.
      - Re-running the admission cascade here (``_merge_discovery_lane`` /
        ``admission.classify_workspace``) would cost a full repo walk (plus
        a possible Stage-2 embed) on every ``daecore doctor`` invocation --
        every other check in this module is a cheap, pure read of already-
        persisted state, and this one stays consistent with that contract.

    Instead this reuses the exact `_check_source_quality` idiom (``SELECT
    source, COUNT(DISTINCT source_path) ... GROUP BY source``) against the
    LAST BUILT index and diffs the source names against the declared set --
    zero new persistence, zero full-repo re-walk. ``memory_class = 'corpus'``
    is required in the WHERE clause: a generated-memory row's ``source``
    defaults to the literal ``'memory'`` (``storage.upsert_memory_chunk``),
    which is never a declared ``[[sources]]`` name and would otherwise
    misfire this notice for any workspace with generated memory -- i.e.
    nearly every one.

    Known limitation (shared by every other config-vs-index doctor check,
    e.g. ``source-quality``): the built index can be stale relative to the
    CURRENT ``daecore.toml`` if ``daecore refresh`` hasn't re-run since a
    ``[[sources]]`` rename -- a stale source name could misread as
    cascade-discovered until the next refresh.

    Skipped when there are no declared ``[[sources]]`` (nothing to broaden
    beyond) or no index yet (nothing to inspect). Never FAILs: this is an
    advisory-only notice, and any DB-read problem here is already reported
    by the ``index`` / ``schema`` / ``source-quality`` checks, so this one
    degrades to SKIP rather than duplicate that signal as a second FAIL.
    """
    if not config.sources:
        return DoctorFinding('discovery-cascade-notice', 'SKIP', 'no [[sources]] declared')
    if getattr(config.discovery, 'cascade_explicit', False):
        return DoctorFinding(
            'discovery-cascade-notice', 'OK',
            'operator has explicitly set [discovery] cascade -- notice silenced',
        )
    p = Path(config.index_path)
    if not p.exists():
        return DoctorFinding('discovery-cascade-notice', 'SKIP', 'no index')

    from daecore import storage
    try:
        conn = storage.open_db(str(p))
    except Exception as e:  # noqa: BLE001 -- advisory-only; never FAIL (see docstring)
        return DoctorFinding('discovery-cascade-notice', 'SKIP', f'open_db failed: {e}')

    try:
        try:
            rows = conn.cursor().execute(
                "SELECT source, COUNT(DISTINCT source_path) FROM chunks "
                "WHERE memory_class = 'corpus' GROUP BY source"
            ).fetchall()
        except Exception as e:  # noqa: BLE001 -- advisory-only; never FAIL (see docstring)
            return DoctorFinding('discovery-cascade-notice', 'SKIP', f'query failed: {e}')

        declared_names = {s.name for s in config.sources}
        cascade_sources = {
            name: n_files for name, n_files in rows
            if n_files and name not in declared_names
        }
        if not cascade_sources:
            return DoctorFinding(
                'discovery-cascade-notice', 'OK',
                'cascade has not broadened the corpus beyond declared [[sources]]',
            )
        n_files = sum(cascade_sources.values())
        names = ', '.join(sorted(cascade_sources))
        return DoctorFinding(
            'discovery-cascade-notice', 'INFO',
            f'Discovery cascade is on by default and has indexed {n_files} '
            f'file{"" if n_files == 1 else "s"} beyond your declared [[sources]] '
            f'(non-declared source(s): {names}). If you scoped [[sources]] '
            f'deliberately: set `[discovery] cascade = false` to index only '
            f'declared sources, add paths to `.daecoreignore`, or set '
            f'`[discovery] cascade = true` to accept and silence this notice.',
        )
    finally:
        conn.close()


# WARN when the last ingest ran this many times slower per chunk than the best
# run under the same stack. The failure modes this catches are large (DirectML
# spill to CPU measured ~3-8x; CPU-provider fallback ~5.7x), so 3x clears
# machine-load noise while still firing on every known regression class.
_INGEST_PERF_WARN_FACTOR = 3.0


def _check_ingest_perf(config) -> DoctorFinding:
    """Ingest throughput watchdog: WARN when the last recorded ingest ran a
    multiple slower per chunk than the best run under the SAME
    embedder/provider/classifier stack (`daecore_meta.ingest_perf`, written by
    the build cores). Catches regressions that otherwise only show up as
    wall-clock pain — DirectML batches spilling to CPU after a window change,
    a GPU driver falling back to CPU, the RAM governor throttling every batch.
    Advisory-only: SKIPs on any read problem, never FAILs; the builder resets
    the baseline whenever the stack signature changes, so a deliberately
    bigger model never reads as a regression."""
    p = Path(config.index_path)
    if not p.exists():
        return DoctorFinding('ingest-perf', 'SKIP', 'no index')
    from daecore import storage
    try:
        conn = storage.open_db(str(p))
    except Exception as e:  # noqa: BLE001 -- advisory-only; never FAIL (see docstring)
        return DoctorFinding('ingest-perf', 'SKIP', f'open_db failed: {e}')
    try:
        # Key literal matches retrieval.indexer.INGEST_PERF_META (not imported:
        # doctor must not pull the indexer's model stack into its import graph).
        raw = storage.get_meta(conn, 'ingest_perf')
    except Exception as e:  # noqa: BLE001 -- advisory-only; never FAIL (see docstring)
        return DoctorFinding('ingest-perf', 'SKIP', f'meta read failed: {e}')
    finally:
        conn.close()
    if not raw:
        return DoctorFinding('ingest-perf', 'SKIP', 'no ingest telemetry recorded yet')
    try:
        rec = json.loads(raw)
        last = dict(rec.get('last') or {})
        best = dict(rec.get('best') or {})
    except (ValueError, TypeError, AttributeError):
        return DoctorFinding('ingest-perf', 'SKIP', 'unreadable ingest telemetry')
    slow = []
    for seg in ('embed', 'classify'):
        last_ms, best_ms = last.get(f'{seg}_ms'), best.get(f'{seg}_ms')
        if last_ms and best_ms and last_ms > _INGEST_PERF_WARN_FACTOR * best_ms:
            slow.append(f'{seg} {last_ms:.0f} ms/chunk (best {best_ms:.0f})')
    if slow:
        return DoctorFinding(
            'ingest-perf', 'WARN',
            f'last ingest ran >={_INGEST_PERF_WARN_FACTOR:.0f}x slower per chunk '
            f'than the best run under the same stack '
            f'({rec.get("sig", "?")}): {"; ".join(slow)}. Likely GPU batches '
            'spilling to CPU, a provider/driver fallback, or RAM-governor '
            'throttling — re-run the ingest and investigate if it persists.',
        )
    return DoctorFinding('ingest-perf', 'OK', 'ingest throughput within expected range')


def _check_sample_query(config) -> DoctorFinding:
    """Run one tiny query to confirm the searcher pipeline is wired."""
    p = Path(config.index_path)
    if not p.exists():
        return DoctorFinding('sample-query', 'SKIP', 'no index')
    from daecore import storage
    try:
        conn = storage.open_db(str(p))
        try:
            chunks = storage.get_chunk_count(conn)
        finally:
            conn.close()
    except Exception as e:
        return DoctorFinding('sample-query', 'FAIL', f'pre-query check failed: {e}')
    if chunks == 0:
        return DoctorFinding('sample-query', 'SKIP', 'index empty')
    # Skip the actual embedding+search to keep doctor fast (<1s typical).
    # `doctor` only needs to confirm the wiring is plausible; full
    # search rehearsal lives in `daecore search`.
    return DoctorFinding('sample-query', 'OK', f'{chunks} chunks ready')


# === Memory store helpers + checks ===


def _jsonl_summary(path: Path, count_fields: tuple[str, ...] = ()) -> dict:
    summary = {
        'path': str(path),
        'exists': path.exists(),
        'valid_lines': 0,
        'invalid_lines': 0,
        'read_error': None,
        'field_counts': {field: {} for field in count_fields},
    }
    if not path.exists():
        return summary

    try:
        with path.open('r', encoding='utf-8') as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    summary['invalid_lines'] += 1
                    continue
                if not isinstance(obj, dict):
                    summary['invalid_lines'] += 1
                    continue
                summary['valid_lines'] += 1
                for field in count_fields:
                    value = str(obj.get(field) or 'unknown')
                    counts = summary['field_counts'][field]
                    counts[value] = counts.get(value, 0) + 1
    except OSError as exc:
        summary['read_error'] = f'{type(exc).__name__}: {exc}'
    return summary


def _memory_stats(config) -> dict:
    stats = {
        'status': 'OK',
        'path': None,
        'exists': False,
        'records': 0,
        'active_records': 0,
        'events': 0,
        'edges': 0,
        'states': {},
        'tiers': {},
        'files': {},
        'issues': [],
    }
    try:
        from daecore.memory import MemoryStore
        store = MemoryStore(config)
    except Exception as exc:  # noqa: BLE001 — doctor should report, not crash.
        stats['status'] = 'FAIL'
        stats['issues'].append(f'memory store unavailable: {type(exc).__name__}: {exc}')
        return stats

    stats['path'] = str(store.memory_dir)
    stats['exists'] = store.memory_dir.exists()

    if getattr(store, 'backend_kind', None) == 'sqlcipher':
        return _sqlcipher_memory_stats(store, stats)

    files = {
        'records': _jsonl_summary(store.records_path, ('state', 'tier')),
        'events': _jsonl_summary(store.events_path),
        'edges': _jsonl_summary(store.edges_path),
    }
    stats['files'] = files
    stats['records'] = files['records']['valid_lines']
    stats['events'] = files['events']['valid_lines']
    stats['edges'] = files['edges']['valid_lines']
    stats['states'] = dict(sorted(files['records']['field_counts']['state'].items()))
    stats['tiers'] = dict(sorted(files['records']['field_counts']['tier'].items()))
    stats['active_records'] = stats['states'].get('active', 0)

    for label, file_stats in files.items():
        read_error = file_stats.get('read_error')
        if read_error:
            stats['issues'].append(f'{label}.jsonl read failed: {read_error}')
        invalid = file_stats.get('invalid_lines', 0)
        if invalid:
            stats['issues'].append(f'{label}.jsonl has {invalid} invalid JSONL line(s)')

    if any('read failed' in issue for issue in stats['issues']):
        stats['status'] = 'FAIL'
    elif stats['issues']:
        stats['status'] = 'WARN'
    return stats


def _counter_field(values, attr: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in values:
        value = getattr(item, attr, None)
        key = str(getattr(value, 'value', value) or 'unknown')
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _virtual_table_summary(path: Path | None, rows: int) -> dict:
    return {
        'path': str(path) if path is not None else None,
        'exists': bool(path and path.exists()),
        'valid_lines': rows,
        'invalid_lines': 0,
        'read_error': None,
        'field_counts': {},
    }


def _sqlcipher_memory_stats(store, stats: dict) -> dict:
    """Populate doctor memory stats from SQLCipher rows instead of JSONL stubs."""
    try:
        records = store.list_records(include_inactive=True)
        events = store.list_events()
        edges = store.list_edges()
    except Exception as exc:  # noqa: BLE001 — doctor should report, not crash.
        stats['status'] = 'FAIL'
        stats['issues'].append(
            f'sqlcipher memory store read failed: {type(exc).__name__}: {exc}',
        )
        return stats

    backend = store.backend
    store_path = getattr(backend, 'store_path', None)
    stats['backend'] = 'sqlcipher'
    stats['store_file'] = str(store_path) if store_path is not None else None
    stats['files'] = {
        'store': _virtual_table_summary(store_path, 1 if store_path and store_path.exists() else 0),
        'records': _virtual_table_summary(store_path, len(records)),
        'events': _virtual_table_summary(store_path, len(events)),
        'edges': _virtual_table_summary(store_path, len(edges)),
    }
    stats['records'] = len(records)
    stats['events'] = len(events)
    stats['edges'] = len(edges)
    stats['states'] = _counter_field(records, 'state')
    stats['tiers'] = _counter_field(records, 'tier')
    stats['active_records'] = stats['states'].get('active', 0)
    return stats


def _format_count_map(counts: dict) -> str:
    if not counts:
        return 'none'
    return ', '.join(f'{key}={value}' for key, value in sorted(counts.items()))


def _check_memory_store_from_stats(stats: dict) -> DoctorFinding:
    path = stats.get('path') or 'unavailable'
    msg = (
        f"{path} ({stats['records']} records, {stats['active_records']} active; "
        f"{stats['events']} events; {stats['edges']} edges; "
        f"states: {_format_count_map(stats['states'])}; "
        f"tiers: {_format_count_map(stats['tiers'])})"
    )
    issues = stats.get('issues') or []
    if issues:
        msg += '; ' + '; '.join(str(issue) for issue in issues)
    return DoctorFinding('memory-store', str(stats['status']), msg)


def _check_memory_store(config) -> DoctorFinding:
    return _check_memory_store_from_stats(_memory_stats(config))


# === Setup-layer drift checks (read-only) ===
#
# These four checks surface drift between the canonical Daecore setup
# templates and what is actually installed on the consumer's machine.
# Each returns a :class:`DoctorFinding` consumed by the orchestrator.
# Remediations are wired through :mod:`daecore.doctor.remediation`.
#
# Status semantics:
#   OK   — no drift
#   WARN — drift detected, manual intervention suggested
#   FAIL — drift detected AND state is operationally broken (e.g.,
#          memory store from a newer Daecore version than this runtime
#          can read)
#   SKIP — check is not applicable (e.g., memory store absent)


def _check_setup_split_scope(project_root: Path) -> DoctorFinding:
    """WARN when a chain dispatcher references daecore hooks that live user-scope.

    A project's ``.claude/hooks/chains/*`` dispatcher references hook
    files by name. If the user installed daecore user-scope (default)
    AND a dispatcher entry still names a project-scope daecore hook,
    the dispatcher won't find it — "everything says installed, nothing
    fires." Detect that exact mismatch (not merely the directory layout)
    so the WARN clears once the operator scrubs stale dispatcher refs.
    """
    user_hooks_dir = Path.home() / '.claude' / 'hooks'
    user_hooks_present = any(
        (user_hooks_dir / target.subdir / target.filename).exists()
        for target in HOOK_TARGETS
    )
    project_chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if not (user_hooks_present and project_chains_dir.is_dir()):
        return DoctorFinding('setup-split-scope', 'OK', 'no scope mismatch detected')

    # Hook stems without `.js` so the search matches both `'../sub/name'`
    # and `'../sub/name.js'` dispatcher import patterns.  Map stem → sub so
    # the predicate can verify the dispatcher reference would actually fail
    # to resolve (project-scope hook file absent) before flagging — a
    # dispatcher reference with a working project-scope file in place is a
    # dual-install, not a split-scope mismatch.
    hook_stem_to_sub = {
        target.filename.removesuffix('.js'): target.subdir for target in HOOK_TARGETS
    }
    stale_targets: list[str] = []
    try:
        dispatcher_files = sorted(project_chains_dir.glob('*.js'))
    except OSError:
        dispatcher_files = []
    for dispatcher in dispatcher_files:
        try:
            text = dispatcher.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        for stem, sub in hook_stem_to_sub.items():
            if stem not in text:
                continue
            project_hook = project_root / '.claude' / 'hooks' / sub / f'{stem}.js'
            if project_hook.exists():
                continue  # dispatcher reference resolves at project-scope
            stale_targets.append(f'{dispatcher.name} -> {stem}')
            break  # one stale reference per dispatcher is enough to flag

    if stale_targets:
        sample = ', '.join(stale_targets[:3])
        return DoctorFinding(
            'setup-split-scope', 'WARN',
            f'user-scope daecore hooks at {user_hooks_dir} but project chain '
            f'dispatcher still references project-scope paths ({sample}). '
            f'Remove stale dispatcher refs before relying on user-scope hooks, '
            f'or `daecore setup --scope project` to keep hooks project-scope '
            f'so the dispatcher reaches them.',
        )
    return DoctorFinding('setup-split-scope', 'OK', 'no scope mismatch detected')


def _check_setup_sentinel_orphans(project_root: Path) -> DoctorFinding:
    """WARN per Daecore-owned target file that lacks the ``_daecore_owned`` sentinel.

    A sentinel-missing file at an install target path is a silent-fail
    surface: the install engine has no way to detect such a file needs
    upgrading because it cannot recognise it as Daecore-owned. Scan
    both user-scope and project-scope install targets across pre- and
    post-rename naming.
    """
    issues = collect_setup_sentinel_issues(project_root)
    if not issues:
        return DoctorFinding('setup-sentinel-orphans', 'OK', 'no orphan hook files')
    rel = ', '.join(f'{issue.path}: {issue.detail}' for issue in issues[:3])
    suffix = f' (+{len(issues) - 3} more)' if len(issues) > 3 else ''
    return DoctorFinding(
        'setup-sentinel-orphans', 'WARN',
        f'{len(issues)} hook file(s) have invalid Daecore sentinel state: '
        f'{rel}{suffix}. Back up + delete or repair, then re-run `daecore setup` '
        f'(``--fix`` will automate this).',
    )


def _check_setup_ledger_writer() -> DoctorFinding:
    """Surface the adoption-ledger silent-fail class.

    States:
        OK     — ``~/.daecore/adoption-ledger.jsonl`` exists and has entries.
        WARN   — Stop hook installed but lacks ``appendLedger``; ledger
                 writes will silently no-op.
        WARN   — Stop hook code is current but ledger file empty/missing
                 (no Stop boundary fired yet, or hook chain not wired).
        SKIP   — No Stop hook installed at any known target path.
    """
    ledger = home() / 'adoption-ledger.jsonl'
    stop_hook = Path.home() / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
    if not stop_hook.exists():
        stop_hook = None  # type: ignore[assignment]
    if stop_hook is None:
        return DoctorFinding('setup-ledger-writer', 'SKIP', 'no user-scope Stop hook installed')
    try:
        hook_src = stop_hook.read_text(encoding='utf-8')
    except OSError as exc:
        return DoctorFinding('setup-ledger-writer', 'WARN', f'could not read {stop_hook}: {exc}')
    has_writer = 'appendLedger' in hook_src or 'adoption-ledger.jsonl' in hook_src
    if not has_writer:
        return DoctorFinding(
            'setup-ledger-writer', 'WARN',
            f'{stop_hook} lacks ledger-writing code. '
            f'Re-run `daecore setup --refresh-templates` to refresh.',
        )
    if not ledger.exists():
        return DoctorFinding(
            'setup-ledger-writer', 'WARN',
            f'Stop hook is current but {ledger} has not been created. '
            f'The hook fires on Stop boundaries — confirm the hook chain '
            f'dispatcher is wired and fire one Claude Code Stop event.',
        )
    try:
        line_count = sum(1 for _ in ledger.open(encoding='utf-8'))
    except OSError as exc:
        return DoctorFinding('setup-ledger-writer', 'WARN', f'could not read {ledger}: {exc}')
    if line_count == 0:
        return DoctorFinding(
            'setup-ledger-writer', 'WARN',
            f'{ledger} exists but is empty.',
        )
    return DoctorFinding('setup-ledger-writer', 'OK', f'{ledger} ({line_count} entries)')


def _ecs_schema_version_probe(home_root: Path) -> DoctorFinding | None:
    """Probe ``encrypted_schema_version`` on every ``<home>/projects/*/store.enc``.

    Returns:
      - ``None`` when ECS is active but no encrypted stores exist yet
        (the caller falls through to the JSONL probe).
      - A ``SKIP`` finding when the keystore returns a weaker tier than
        needed to derive per-project keys (conservative: never let an
        unreachable keystore manifest as a drift WARN).
      - A ``WARN`` finding when one or more stores carry a version that
        differs from the runtime constant.
      - An ``OK`` finding when every encrypted store matches.
    """
    projects_dir = home_root / 'projects'
    if not projects_dir.exists():
        return None
    enc_stores = sorted(
        p / 'store.enc'
        for p in projects_dir.iterdir()
        if p.is_dir() and (p / 'store.enc').exists()
    )
    if not enc_stores:
        return None
    try:
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.storage.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
        )
        from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
    except ImportError as exc:
        return DoctorFinding(
            'setup-schema-version', 'SKIP',
            f'encrypted-store dependency unavailable: {exc}',
        )
    try:
        verdict = _keystore.resolve_key(config=None, encryption_required=False)
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'setup-schema-version', 'SKIP',
            f'cannot resolve master key for ECS schema probe: {exc}',
        )
    # Conservative: same rule as page-checksum-mismatch — weaker tier or
    # missing key means the right per-project key cannot be derived, so
    # the probe is skipped rather than spuriously WARN'd.
    if (
        verdict.key is None
        or verdict.backend is _keystore.KeystoreBackend.MACHINE_DERIVED
        or verdict.backend is _keystore.KeystoreBackend.UNAVAILABLE
    ):
        return DoctorFinding(
            'setup-schema-version', 'SKIP',
            'ECS schema-version probe skipped: keystore returned weaker '
            'tier than required to derive per-project key',
        )
    master_key = verdict.key
    drift: list[tuple[str, str]] = []  # (project_id, found_version)
    probe_errors: list[str] = []
    for store_path in enc_stores:
        project_id = store_path.parent.name
        try:
            project_key = derive_project_key(master_key, project_id)
            conn = open_encrypted_db(store_path, project_key)
        except (EncryptedDbUnavailable, ValueError, TypeError) as exc:
            probe_errors.append(f'{project_id} ({type(exc).__name__})')
            continue
        try:
            row = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'",
            ).fetchone()
        except Exception as exc:  # noqa: BLE001 — table might be missing
            probe_errors.append(f'{project_id} (meta read raised {type(exc).__name__})')
            row = None
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        if row is None:
            # Pre-meta-table store; treat as drift only when there is no
            # row, since the runtime always stamps the row on open.
            drift.append((project_id, 'missing'))
            continue
        # sqlcipher3 rows index either by name or by position; normalize.
        found_raw = row[0] if not hasattr(row, 'keys') else row['value']
        if str(found_raw) != str(ENCRYPTED_SCHEMA_VERSION):
            drift.append((project_id, str(found_raw)))
    if drift:
        affected_ids = tuple(pid for pid, _v in drift)
        first = '; '.join(f'{p}={v}' for p, v in drift[:3])
        return DoctorFinding(
            'setup-schema-version', 'WARN',
            f'{len(drift)} encrypted store(s) report encrypted_schema_version '
            f'!= {ENCRYPTED_SCHEMA_VERSION}: {first}'
            f'{" (+more)" if len(drift) > 3 else ""}. Newer runtime may be '
            f'needed, or the store may pre-date the current schema stamp.',
            payload=EncStoreFailure(
                failure_mode='ecs_schema_version_drift',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=affected_ids,
                detail=(
                    f'runtime ENCRYPTED_SCHEMA_VERSION={ENCRYPTED_SCHEMA_VERSION}; '
                    f'drifting: {first}'
                ),
            ),
        )
    if probe_errors:
        return DoctorFinding(
            'setup-schema-version', 'WARN',
            f'{len(probe_errors)} encrypted store(s) could not be probed for '
            f'encrypted_schema_version: {", ".join(probe_errors[:5])}',
        )
    return DoctorFinding(
        'setup-schema-version', 'OK',
        f'{len(enc_stores)} encrypted store(s) at '
        f'encrypted_schema_version={ENCRYPTED_SCHEMA_VERSION}',
    )


def _check_setup_schema_version(config) -> DoctorFinding:
    """FAIL if the memory store is from a newer Daecore than this runtime supports.

    Read-only counterpart to the install-time schema-version auto-detect.
    The actual refusal-to-install happens in ``daecore install``; this
    check surfaces the same drift in ``daecore doctor`` output so a user
    who notices the install error can confirm it via ``doctor``.

    Encrypted-store awareness: when ``<home>/.daecore_ecs_enabled`` is
    present the canonical store is ``<home>/projects/*/store.enc``
    rather than ``records.jsonl``. Enumerate each encrypted store and
    compare its ``daecore_meta.encrypted_schema_version`` row against the
    runtime's ``ENCRYPTED_SCHEMA_VERSION`` constant. Drift is surfaced as
    WARN (either direction — newer-than-runtime or stale-on-disk) with
    the affected project ids in the payload so remediation can scope its
    action. The JSONL check still runs after the encrypted-store pass so
    mixed-state homes mid-migration do not silently degrade.
    """
    try:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION
    except ImportError as exc:
        return DoctorFinding(
            'setup-schema-version', 'FAIL',
            f'cannot import MEMORY_SCHEMA_VERSION: {exc}',
        )
    home_root = home()
    # === ECS branch ===
    # ECS-active homes route the schema-version probe through the
    # encrypted stores. The JSONL branch below still runs afterwards in
    # case the home is mid-migration and a stale records.jsonl is also
    # present.
    try:
        from daecore.memory.store import ECS_MARKER_FILENAME
    except ImportError:
        ECS_MARKER_FILENAME = '.daecore_ecs_enabled'
    ecs_marker = home_root / ECS_MARKER_FILENAME
    if ecs_marker.exists():
        ecs_finding = _ecs_schema_version_probe(home_root)
        if ecs_finding is not None:
            return ecs_finding
        # ECS active but no encrypted stores yet; fall through to JSONL.
    records_path = home_root / 'memory' / 'records.jsonl'
    if not records_path.exists():
        return DoctorFinding('setup-schema-version', 'SKIP', 'no memory store on disk')
    try:
        with records_path.open(encoding='utf-8') as fh:
            first_line = fh.readline().strip()
    except OSError as exc:
        return DoctorFinding('setup-schema-version', 'WARN', f'could not read {records_path}: {exc}')
    if not first_line:
        return DoctorFinding('setup-schema-version', 'SKIP', 'memory store empty')
    try:
        record = json.loads(first_line)
    except json.JSONDecodeError as exc:
        return DoctorFinding(
            'setup-schema-version', 'WARN',
            f'first record at {records_path} is not valid JSON: {exc}',
        )
    found_version = record.get('schema_version')
    if found_version is None:
        return DoctorFinding(
            'setup-schema-version', 'WARN',
            f'no schema_version field in first record at {records_path} '
            f'(pre-versioned store; auto-migration will fill on next write)',
        )
    try:
        found_int = int(found_version)
    except (TypeError, ValueError):
        return DoctorFinding(
            'setup-schema-version', 'WARN',
            f'schema_version {found_version!r} is not an integer',
        )
    if found_int > MEMORY_SCHEMA_VERSION:
        return DoctorFinding(
            'setup-schema-version', 'FAIL',
            f'memory store schema_version={found_int} is newer than this '
            f'runtime supports (max={MEMORY_SCHEMA_VERSION}). Upgrade '
            f'`daecore` to a version that supports this store, or remove '
            f'{records_path.parent} to reset.',
        )
    return DoctorFinding(
        'setup-schema-version', 'OK',
        f'schema_version={found_int} (max supported={MEMORY_SCHEMA_VERSION})',
    )


def _check_bi_temporal_skew(config) -> DoctorFinding:
    """Surface ``bi_temporal_skew_detected`` when a restored record predates observation.

    Engine.remember() flags the CREATED-event metadata with
    ``bi_temporal_skew_detected = True`` whenever a caller-supplied
    ``valid_at`` is earlier than the locally resolved ``observed_at``
    (the multi-axis schema clock-skew rule). Cross-machine snapshot restores are the common
    cause: the source's wall clock differs from the local clock, so the
    durable source-truth ``valid_at`` predates this machine's
    ``observed_at`` ledger. The condition is operator-review-only — the
    paired ``REMEDIATION_REGISTRY`` entry classifies it as UNFIXABLE
    because only a human can decide whether the imported timestamps are
    correct.

    The check key uses snake_case (``bi_temporal_skew_detected``) to
    mirror the schema signal identifier rather than the doctor-side
    kebab-case naming convention; the matching ``REMEDIATION_REGISTRY``
    key already follows the same convention.
    """
    try:
        from daecore.memory import MemoryStore
        store = MemoryStore(config)
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'bi_temporal_skew_detected', 'SKIP',
            f'memory store unavailable: {type(exc).__name__}: {exc}',
        )

    from daecore.doctor.remediation import has_bi_temporal_skew_detected

    if has_bi_temporal_skew_detected(store):
        return DoctorFinding(
            'bi_temporal_skew_detected', 'WARN',
            'Source-provided valid_at predates local observed_at on one or '
            'more records; cross-machine restore likely. Operator review '
            'recommended — verify the imported timestamps are correct.',
        )
    return DoctorFinding(
        'bi_temporal_skew_detected', 'OK',
        'no bi-temporal skew detected on restored records',
    )


# === Event-log + scope + audit-rate + scanner ===


_EVENT_HISTORY_ACTIONABLE_WINDOW = timedelta(minutes=30)


def _path_mtime_utc(path: Path) -> datetime | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC)
    except OSError:
        return None


# Error-event suppression policy for default ``daecore doctor`` output.
#
# Latching faults fire once and never re-emit on their own (the watcher thread
# dies and stays dead; an auto-update install fails and the daemon stays on the
# old version). An unresolved one therefore means "still broken" and must stay
# visible until a matching recovery event proves it resolved — with no age
# cutoff. Recovery is matched within the same log by append order: a recovery
# counts only when it follows the error, so a re-failure after a recovery
# (error -> recovery -> error) stays visible.
#
# Transient faults re-emit while the condition persists, so the most recent one
# always lands inside the recency window when the problem is ongoing; an old
# isolated one is genuinely past and ages out. Unrecognised error kinds stay
# visible (fail toward over-surfacing) so a newly added latching fault is never
# silently aged out before it is classified here.
_LATCHING_RECOVERY: dict[str, frozenset[str]] = {
    'watcher_failed': frozenset({'watcher_started'}),
    'upgrade.install_failed': frozenset({'upgrade.installed'}),
}
_RECOVERY_KINDS: frozenset[str] = frozenset(
    kind for kinds in _LATCHING_RECOVERY.values() for kind in kinds
)
# Substring pre-filter for the full-log latching scan: only JSON-parse lines
# that could carry a latching error or its recovery, so scanning a high-volume
# log in full stays cheap.
_LATCHING_SCAN_TOKENS: tuple[str, ...] = tuple(set(_LATCHING_RECOVERY) | _RECOVERY_KINDS)
_TRANSIENT_ERROR_KINDS: frozenset[str] = frozenset({
    'mcp_tool_timed_out',
    'mcp_tool_config_error',
    'mcp_tool_busy',
    'mcp_connection_failed',
    'error',  # per-file reindex failure: re-fires on the next edit of the file
})


def _is_error_row(row: dict) -> bool:
    """True for an event-log row representing an error.

    Matches an explicit ``level == "error"`` or a bare ``error`` field — the
    reindex/watcher events carry the message there without a ``level``.
    """
    return str(row.get('level', '')).lower() == 'error' or 'error' in row


def _event_log_errors(n_lines: int = 500) -> list[dict]:
    """Return currently-actionable error records from the three event logs.

    Scans ``mcp_events.jsonl``, ``daemon_events.jsonl``, and
    ``reindex_events.jsonl``. Latching faults are resolved against the FULL log
    (they fire once and never re-emit, so an unresolved one must stay visible
    even when it sits beyond the tail window). Transient and unrecognised errors
    are taken from the last ``n_lines`` only — they re-fire while live, so recency
    captures them and the tail keeps high-volume logs cheap. See the
    suppression-policy note above. Raw logs retain full history for manual audit.
    """
    try:
        from daecore.observability.event_log import _DAEMON_EVENTS, _MCP_EVENTS, _REINDEX_EVENTS
    except ImportError:
        _MCP_EVENTS = 'mcp_events.jsonl'
        _DAEMON_EVENTS = 'daemon_events.jsonl'
        _REINDEX_EVENTS = 'reindex_events.jsonl'
    root = home()
    now = datetime.now(UTC)
    results: list[dict] = []
    for fname in (_MCP_EVENTS, _DAEMON_EVENTS, _REINDEX_EVENTS):
        path = root / fname
        if not path.exists():
            continue
        file_mtime = _path_mtime_utc(path)
        try:
            lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
        except OSError:
            continue
        results.extend(_unresolved_latching(lines, fname, file_mtime))
        results.extend(_unresolved_transient(lines[-n_lines:], fname, file_mtime, now=now))
    return results


def _unresolved_latching(lines: list[str], fname: str, file_mtime: datetime | None) -> list[dict]:
    """Latching faults from the FULL log, kept until a later recovery clears them.

    A latching fault (watcher death, failed auto-update install) fires once and
    never re-emits, so its record can sit arbitrarily far back; truncating to the
    tail before resolving latch state would drop a still-unresolved fault and
    report a false OK. The substring pre-filter keeps the full scan from
    JSON-parsing every line of a high-volume log. Recovery is matched by append
    order, so a re-failure after a recovery stays visible. Only the latest error
    per kind is surfaced — one signal per ongoing condition.
    """
    last_error: dict[str, tuple[int, dict]] = {}
    last_recovery_index: dict[str, int] = {}
    for index, raw in enumerate(lines):
        if not any(token in raw for token in _LATCHING_SCAN_TOKENS):
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        kind = row.get('kind')
        if not isinstance(kind, str):
            continue
        if kind in _LATCHING_RECOVERY:
            row['_file'] = fname
            if file_mtime is not None:
                row['_file_mtime'] = file_mtime
            last_error[kind] = (index, row)
        elif kind in _RECOVERY_KINDS:
            last_recovery_index[kind] = index
    unresolved: list[dict] = []
    for kind, (err_index, row) in last_error.items():
        recovered = any(
            last_recovery_index.get(recovery, -1) > err_index
            for recovery in _LATCHING_RECOVERY[kind]
        )
        if not recovered:
            unresolved.append(row)
    return unresolved


def _unresolved_transient(
    lines: list[str], fname: str, file_mtime: datetime | None, *, now: datetime,
) -> list[dict]:
    """Transient + unrecognised error rows from the tail window.

    Latching kinds are handled by :func:`_unresolved_latching` (full-log) and are
    skipped here to avoid double-reporting. Transient kinds are kept only inside
    the recency window; unrecognised error kinds always stay visible.
    """
    unresolved: list[dict] = []
    for raw in lines:
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or not _is_error_row(row):
            continue
        kind = row.get('kind') if isinstance(row.get('kind'), str) else None
        if kind in _LATCHING_RECOVERY:
            continue
        row['_file'] = fname
        if file_mtime is not None:
            row['_file_mtime'] = file_mtime
        if kind in _TRANSIENT_ERROR_KINDS:
            if _is_current_actionable_event(row, now=now):
                unresolved.append(row)
        else:
            unresolved.append(row)
    return unresolved


def _parse_event_datetime(value) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _is_current_actionable_event(
    row: dict,
    *,
    now: datetime | None = None,
    window: timedelta = _EVENT_HISTORY_ACTIONABLE_WINDOW,
) -> bool:
    """Return True when an event-log row is fresh enough for default doctor.

    Reindex events stamp ``ts`` rather than ``timestamp``; both are honored so a
    record ages by its own event time instead of the log file's mtime (which
    unrelated appends keep fresh). Missing or malformed timestamps fall back to
    the source file mtime — they stay visible when doctor cannot prove they are
    historical noise.
    """
    timestamp = _parse_event_datetime(row.get('timestamp') or row.get('ts'))
    current = now or datetime.now(UTC)
    if timestamp is None:
        fallback = row.get('_file_mtime')
        if isinstance(fallback, datetime):
            return fallback >= current - window
        fallback_timestamp = _parse_event_datetime(fallback)
        if fallback_timestamp is not None:
            return fallback_timestamp >= current - window
        return True
    return timestamp >= current - window


def _check_event_log_errors() -> DoctorFinding:
    """Healthy-silent event-log error check.

    Tails the three Daecore event logs and surfaces only errors that are still
    actionable: unresolved latching faults (kept until a recovery event) and
    recent transient faults. When none remain, returns OK with a minimal
    message (healthy = silent). Surfaced errors include their ``action_hint``
    when present. See ``_event_log_errors`` for the suppression policy.
    """
    errors = _event_log_errors()
    if not errors:
        return DoctorFinding('event-log-errors', 'OK', 'no errors currently in event logs')
    # Render a compact summary.
    lines = []
    for rec in errors[:10]:  # cap display at 10 to keep doctor readable
        kind = rec.get('kind', '?')
        ts = rec.get('timestamp') or rec.get('ts', '?')
        hint = rec.get('action_hint', '')
        msg = f"[{ts}] {kind}"
        if hint:
            msg += f" — {hint}"
        lines.append(msg)
    total = len(errors)
    tail = f" (+{total - 10} more)" if total > 10 else ""
    return DoctorFinding(
        'event-log-errors',
        'WARN',
        f"{total} error event(s){tail}: {'; '.join(lines[:3])}",
    )


def _scope_state_path() -> Path:
    """Path to the scope-mode state file used for first-transition gating."""
    from daecore.paths import home
    return home() / 'scope_state.json'


def _load_scope_state() -> dict:
    p = _scope_state_path()
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_scope_state(state: dict) -> None:
    p = _scope_state_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(state), encoding='utf-8')
    except OSError:
        pass


def _check_scope_default(config) -> DoctorFinding:
    """Surface ``scope_default_auto_flipped_to_strict`` on first strict transition.

    Fires INFO exactly once: when the current mode is strict + auto-detected
    AND the prior persisted mode was relaxed (or absent). Subsequent runs in
    steady-state strict return OK without noise.
    """
    scope = getattr(config, 'scope', None)
    if scope is None:
        return DoctorFinding('scope-default', 'SKIP', 'no scope config')
    mode = getattr(scope, 'mode', 'relaxed')
    auto = getattr(scope, '_auto_detected', False)

    state = _load_scope_state()
    prior_mode = state.get('mode')

    # Persist current mode for next run.
    _save_scope_state({'mode': mode})

    # Fire INFO only on the first relaxed → strict transition.
    if mode == 'strict' and auto and prior_mode == 'relaxed':
        return DoctorFinding(
            'scope-default',
            'INFO',
            'scope_default_auto_flipped_to_strict: ≥2 project scopes detected. '
            'recall_* now filters to current project only. '
            'Override with [scope] mode = "relaxed" or "all" in daecore.toml.',
        )
    return DoctorFinding('scope-default', 'OK', f'scope.mode={mode} (auto_detected={auto})')


def _check_cwd_workspace_absorbed(config) -> DoctorFinding:
    """Advisory INFO when the cwd workspace has not yet been absorbed.

    The shared ~/.daecore/index.db may be populated by other absorbed workspaces.
    When the current working directory's workspace has never been absorbed those
    checks will green-flag a healthy global store that does not contain THIS
    project. This check surfaces that gap as a non-blocking INFO so the operator
    knows to run `daecore absorb`.
    """
    from pathlib import Path as _Path

    from daecore.workspace import registry as _registry
    from daecore.workspace.identity import identify_workspace

    try:
        reg = _registry.load_registry()
    except ValueError:
        return DoctorFinding(
            'cwd-workspace-absorbed', 'SKIP', 'registry not loadable',
        )

    try:
        ident = identify_workspace(_Path(config.repo_root))
    except Exception:  # noqa: BLE001
        return DoctorFinding(
            'cwd-workspace-absorbed', 'SKIP', 'could not derive workspace identity',
        )

    entry = reg.get(ident.workspace_id)
    if entry is not None:
        return DoctorFinding(
            'cwd-workspace-absorbed',
            'OK',
            f'workspace {ident.workspace_id} ({ident.display_name}) is absorbed',
        )

    # Not registered -- optionally enrich with chunk count from the global index.
    chunk_count: int | None = None
    try:
        import sqlite3 as _sqlite3
        from daecore.paths import home as _home
        idx = _home() / 'index.db'
        if idx.exists():
            with _sqlite3.connect(str(idx), timeout=2) as _con:
                row = _con.execute(
                    'SELECT COUNT(*) FROM chunks WHERE workspace_id = ?',
                    (ident.workspace_id,),
                ).fetchone()
                if row is not None:
                    chunk_count = int(row[0])
    except Exception:  # noqa: BLE001
        pass

    suffix = (
        f' ({chunk_count} chunks already indexed)' if chunk_count else ''
    )
    return DoctorFinding(
        'cwd-workspace-absorbed',
        'INFO',
        'this workspace ('
        + ident.workspace_id
        + ' at '
        + str(config.repo_root)
        + ') is not absorbed into daecore'
        + suffix
        + ' -- run `daecore absorb` to index it.'
        ' The index/schema checks above reflect your OTHER absorbed workspaces,'
        ' not this directory.',
    )


def _check_read_audit_rate(n_lines: int = 1000) -> DoctorFinding:
    """Surface ``read_audit_rate_anomaly`` when any per-minute bucket exceeds 100 calls.

    Tails ``mcp_events.jsonl`` and counts ``read_audit`` events per minute over
    the current-actionable window. Any bucket with more than 100 events
    triggers INFO.
    """
    try:
        from daecore.observability.event_log import _MCP_EVENTS, _daecore_home
    except ImportError:
        return DoctorFinding('read-audit-rate', 'SKIP', 'observability module not available')

    path = _daecore_home() / _MCP_EVENTS
    if not path.exists():
        return DoctorFinding('read-audit-rate', 'OK', 'no mcp_events.jsonl')

    buckets: dict[str, int] = {}
    try:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError as exc:
        return DoctorFinding('read-audit-rate', 'SKIP', f'could not read mcp_events.jsonl: {exc}')

    file_mtime = _path_mtime_utc(path)
    now = datetime.now(UTC)
    for line in lines[-n_lines:]:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get('kind') != 'read_audit':
            continue
        if file_mtime is not None:
            obj['_file_mtime'] = file_mtime
        if not _is_current_actionable_event(obj, now=now):
            continue
        ts_str = obj.get('timestamp', '')
        if dt := _parse_event_datetime(ts_str):
            minute_key = dt.strftime('%Y-%m-%dT%H:%M')
        else:
            minute_key = 'unknown'
        buckets[minute_key] = buckets.get(minute_key, 0) + 1

    if not buckets:
        return DoctorFinding('read-audit-rate', 'OK', 'no current read_audit events')

    max_per_min = max(buckets.values())
    if max_per_min > 100:
        return DoctorFinding(
            'read-audit-rate',
            'INFO',
            f'read_audit_rate_anomaly: {max_per_min} read_audit calls in one minute '
            '(threshold=100). Possible agent loop or misconfigured recall.',
        )
    return DoctorFinding('read-audit-rate', 'OK', f'max read_audit rate: {max_per_min}/min')


def _check_mcp_rate_limit_anomaly(n_lines: int = 1000) -> DoctorFinding:
    """Warn when over-cap MCP events exceed 5% of current audited calls."""
    try:
        from daecore.observability.event_log import _MCP_EVENTS
    except ImportError:
        _MCP_EVENTS = 'mcp_events.jsonl'

    path = home() / _MCP_EVENTS
    if not path.exists():
        return DoctorFinding('mcp-rate-limit', 'OK', 'no mcp_events.jsonl')

    try:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError as exc:
        return DoctorFinding('mcp-rate-limit', 'SKIP', f'could not read mcp_events.jsonl: {exc}')

    total = 0
    rate_limited = 0
    file_mtime = _path_mtime_utc(path)
    now = datetime.now(UTC)
    for line in lines[-n_lines:]:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = obj.get('kind')
        if kind not in {'read_audit', 'rate_limited'}:
            continue
        if file_mtime is not None:
            obj['_file_mtime'] = file_mtime
        if not _is_current_actionable_event(obj, now=now):
            continue
        total += 1
        if kind == 'rate_limited':
            rate_limited += 1

    if total == 0:
        return DoctorFinding('mcp-rate-limit', 'OK', 'no current MCP read/rate-limit events')
    ratio = rate_limited / total
    if ratio > 0.05:
        cap = envconf.get('DAECORE_MCP_RATE_LIMIT_PER_MIN')
        return DoctorFinding(
            'mcp-rate-limit',
            'WARN',
            f'mcp_rate_limit_rate_anomaly: {rate_limited}/{total} recent MCP '
            f'events were rate_limited ({ratio:.1%}; threshold=5%). '
            'Possible runaway agent loop or a cap that is too low for the '
            f'current workload. Current cap={cap}/min; inspect '
            'mcp_events.jsonl, stop the retrying client, or tune '
            'DAECORE_MCP_RATE_LIMIT_PER_MIN.',
        )
    return DoctorFinding(
        'mcp-rate-limit',
        'OK',
        f'rate_limited events: {rate_limited}/{total} ({ratio:.1%})',
    )


def _check_unknown_env_vars() -> DoctorFinding:
    """Warn on ``DAECORE_*`` env vars not in the envconf registry.

    A typo (``DAECORE_RERANK_MOD=cross-encoder``) would otherwise be
    silently ignored. This check enumerates the registry and reports
    any ``DAECORE_*`` keys present in ``os.environ`` that the registry
    does not know about.

    Also surfaces deprecated-but-set entries — the user gets a single
    line per offending name with the deprecation date.
    """
    try:
        from daecore import envconf
    except ImportError:
        return DoctorFinding('env-vars', 'SKIP', 'envconf module not importable')

    unknown = envconf.unknown_env_vars()
    deprecated = envconf.deprecated_in_use()

    if not unknown and not deprecated:
        return DoctorFinding('env-vars', 'OK', 'all DAECORE_* env vars are registered')

    parts: list[str] = []
    if unknown:
        parts.append(f'unknown: {", ".join(unknown)}')
    if deprecated:
        parts.append(f'deprecated-in-use: {", ".join(deprecated)}')
    return DoctorFinding('env-vars', 'WARN', '; '.join(parts))


def _check_scanner_flagged() -> DoctorFinding:
    """Surface scanner state and per-source record counts.

    Three states:
      OK   — scanner imports, zero flagged, zero unavailable on disk
      WARN — scanner imports but flagged or unavailable counts > 0,
             OR scanner cannot be imported (current writes admit unscanned records)

    Key name ``scanner-flagged`` is the stable external surface.
    """
    try:
        from daecore.security.scanner import get_flagged_count
        scanner_available = True
        quarantine_count = get_flagged_count()
    except ImportError:
        scanner_available = False
        quarantine_count = 0

    try:
        from daecore.setup.install import _count_flagged_records, _count_unavailable_records
        remembered_flagged = _count_flagged_records()
        remembered_unavailable = _count_unavailable_records()
    except Exception:
        remembered_flagged = 0
        remembered_unavailable = 0

    if not scanner_available:
        return DoctorFinding(
            'scanner-flagged',
            'WARN',
            'Scanner module unavailable — current writes admit records UNSCANNED. '
            'Install daecore with security extras (`pip install daecore[security]`). '
            f'{remembered_unavailable} historical unscanned record(s) on disk. '
            'Run `daecore install --check-records` to review.',
        )

    total = quarantine_count + remembered_flagged + remembered_unavailable
    if total == 0:
        return DoctorFinding('scanner-flagged', 'OK', 'no quarantine tombstones, no flagged or unscanned records')
    return DoctorFinding(
        'scanner-flagged',
        'WARN',
        f'{quarantine_count} quarantine tombstone(s), '
        f'{remembered_flagged} flagged remembered record(s), '
        f'{remembered_unavailable} unscanned record(s). '
        'Review ~/.daecore/quarantine/ and run `daecore install --check-records`.',
    )


# === MCP-wiring health checks ===
#
# These three checks surface daemon pidfile consistency and .mcp.json
# path + template-hash drift — the exact failure modes that produce
# silent /mcp reconnect failures (-32000) without any clear operator
# signal.


def _check_daemon_pidfile() -> DoctorFinding:
    """Surface a bound-but-no-pidfile gap before it breaks MCP launchers.

    The launcher relies on ``daemon.pid`` to verify process ownership
    before proxying. A daemon that is TCP-bound but whose pidfile is
    missing or unparseable means the pidfile writer crashed or never ran.
    Launchers will refuse to proxy and ``/mcp`` reconnect will fail with
    -32000 until the daemon is restarted or ``DAECORE_DAEMON_URL`` is set
    explicitly to bypass the ownership check.
    """
    import socket

    try:
        from daecore import envconf as _envconf
        port = int(_envconf.get('DAECORE_DAEMON_PORT'))
    except Exception:
        port = 7424

    host = '127.0.0.1'
    try:
        with socket.create_connection((host, port), timeout=1.0):
            tcp_alive = True
    except OSError:
        tcp_alive = False

    pidfile = home() / 'daemon.pid'

    if not tcp_alive:
        return DoctorFinding('daemon-pidfile', 'OK', 'no daemon listening; pidfile state n/a')

    if not pidfile.exists():
        return DoctorFinding(
            'daemon-pidfile', 'WARN',
            f'daemon listening on {host}:{port} but {pidfile} is missing. '
            'MCP launchers cannot verify ownership and will refuse to proxy. '
            'Restart the daemon or set DAECORE_DAEMON_URL explicitly to bypass '
            'the ownership check.',
        )

    # Pidfile present — confirm it is parseable (both legacy int and JSON forms).
    try:
        raw = pidfile.read_text(encoding='utf-8').strip()
    except OSError as exc:
        return DoctorFinding(
            'daemon-pidfile', 'WARN',
            f'{pidfile} exists but cannot be read ({exc.__class__.__name__}: {exc}). '
            'Remove the file and restart the daemon.',
        )

    if not raw:
        return DoctorFinding(
            'daemon-pidfile', 'WARN',
            f'{pidfile} is empty. Remove the file and restart the daemon.',
        )

    # Try legacy bare-integer form first, then JSON form.
    recorded_pid: int | None = None
    try:
        recorded_pid = int(raw)
    except ValueError:
        pass

    if recorded_pid is None:
        try:
            data = json.loads(raw)
            recorded_pid = int(data.get('pid', 0))
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            return DoctorFinding(
                'daemon-pidfile', 'WARN',
                f'{pidfile} exists but is unparseable ({exc.__class__.__name__}). '
                'Remove the file and restart the daemon.',
            )

    return DoctorFinding('daemon-pidfile', 'OK', f'daemon.pid present (pid={recorded_pid})')


_HOST_ALIGN_MARKER_TTL_SEC = 24 * 3600  # 24h — generous enough to survive
# a manually-paced operator workflow without permanently silencing the
# WARN.


def _host_align_marker_fresh(current_fingerprint: str) -> bool:
    """Return True when ``daecore hosts align --apply`` ran recently.

    Used by ``daemon-health`` to auto-clear the stale-fingerprint WARN
    once the operator has aligned host configs. Stays conservative:
    requires the marker's fingerprint to match the current runtime
    fingerprint AND the marker to be within the TTL window.
    """
    try:
        from daecore.operations.host_align import read_align_marker
    except Exception:  # noqa: BLE001 - import errors degrade to "stale"
        return False
    marker = read_align_marker()
    if not isinstance(marker, dict):
        return False
    if marker.get("fingerprint") != current_fingerprint:
        return False
    epoch = marker.get("epoch")
    if not isinstance(epoch, int):
        return False
    age = int(time.time()) - epoch
    return 0 <= age <= _HOST_ALIGN_MARKER_TTL_SEC


def _check_daemon_http_health() -> DoctorFinding:
    """Probe the daemon's localhost /health endpoint, not just TCP/pidfile."""
    import socket
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    try:
        from daecore import envconf as _envconf
        port = int(_envconf.get('DAECORE_DAEMON_PORT'))
    except Exception:
        port = 7424

    host = '127.0.0.1'
    try:
        with socket.create_connection((host, port), timeout=1.0):
            pass
    except OSError:
        return DoctorFinding('daemon-health', 'OK', 'no daemon listening; /health n/a')

    request = Request(f'http://{host}:{port}/health', method='GET')
    try:
        with urlopen(request, timeout=2.0) as response:  # noqa: S310 - localhost daemon
            payload = json.loads(response.read(65536).decode('utf-8'))
    except (HTTPError, OSError, TimeoutError, URLError, ValueError) as exc:
        return DoctorFinding(
            'daemon-health',
            'WARN',
            f'daemon is listening on {host}:{port} but /health did not return '
            f'a Daecore health payload ({exc.__class__.__name__}: {exc}). '
            'The launcher will replace this daemon on the next MCP start; '
            'restart the MCP host if the current tool transport is already closed.',
        )
    if isinstance(payload, dict) and isinstance(payload.get('version'), str) and isinstance(payload.get('drain'), dict):
        current_fingerprint = runtime_fingerprint()
        daemon_fingerprint = payload.get('runtime_fingerprint')
        if daemon_fingerprint != current_fingerprint:
            marker_note = ''
            if _host_align_marker_fresh(current_fingerprint):
                marker_note = (
                    ' A current host-align marker is present, but the stale '
                    'daemon is still listening and must be stopped.'
                )
            # A running daemon serving the wrong runtime fingerprint is the
            # daemon's genuine APPLICABLE-but-DEGRADED case: the layer is live
            # but stale, so it must read loud (exit-1), not as a non-blocking
            # WARN. (A *cold* daemon stays OK above — it is lazily started by
            # the MCP launcher, so "not listening" during a standalone doctor
            # run is normal, not an inactive-applicable feature.)
            return DoctorFinding(
                'daemon-health',
                'ACTIVATION',
                'daemon /health responsive but stale runtime fingerprint detected. '
                'Run `daecore doctor --fix` or restart/reconnect the MCP host so '
                f'the launcher can replace the old daemon.{marker_note}',
            )
        return DoctorFinding('daemon-health', 'OK', f"/health responsive (version={payload.get('version')})")
    return DoctorFinding(
        'daemon-health',
        'WARN',
        f'daemon /health returned an unexpected payload shape: {type(payload).__name__}',
    )


def _check_mcp_json_paths(project_root: Path) -> DoctorFinding:
    """Verify ``.mcp.json`` command and script args resolve to files on disk.

    A stale ``.mcp.json`` (renamed launcher, moved venv) breaks MCP
    reconnect with cryptic JSON-RPC errors. This check surfaces the
    missing file before the operator encounters the launcher's
    ``can't find __main__`` trace.
    """
    mcp_json = project_root / '.mcp.json'
    if not mcp_json.exists():
        return DoctorFinding('mcp-json-paths', 'OK', 'no .mcp.json at project root')

    try:
        data = json.loads(mcp_json.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        return DoctorFinding(
            'mcp-json-paths', 'FAIL',
            f'{mcp_json} unparseable: {exc.__class__.__name__}: {exc}',
        )

    servers = data.get('mcpServers', {})
    if not isinstance(servers, dict):
        return DoctorFinding('mcp-json-paths', 'OK', f'no mcpServers object in {mcp_json.name}')

    missing: list[str] = []
    for server_name, spec in servers.items():
        if not isinstance(spec, dict):
            continue
        command = spec.get('command')
        if isinstance(command, str) and ('/' in command or '\\' in command):
            if not Path(command).expanduser().exists():
                missing.append(f'{server_name}.command: {command!r}')
        for i, arg in enumerate(spec.get('args', [])):
            if isinstance(arg, str) and arg.endswith(('.py', '.js', '.mjs')):
                if not Path(arg).expanduser().exists():
                    missing.append(f'{server_name}.args[{i}]: {arg!r}')

    if missing:
        return DoctorFinding(
            'mcp-json-paths', 'FAIL',
            f'{mcp_json} references missing files: {"; ".join(missing)}. '
            'Run `daecore setup --refresh-templates` to refresh the template.',
        )
    return DoctorFinding('mcp-json-paths', 'OK', f'all paths in {mcp_json.name} resolve')


def _check_mcp_json_template_hash(project_root: Path) -> DoctorFinding:
    """Detect template hash drift in ``.mcp.json``.

    When the daecore setup template changes (launcher renamed, env vars
    added), existing ``.mcp.json`` files become stale. The
    ``_daecore_setup_template_hash`` key records the hash of the template
    as it shipped. Comparing against the current bundled template exposes
    staleness so the operator can act before hitting -32000 at ``/mcp``
    reconnect time.
    """
    mcp_json = project_root / '.mcp.json'
    if not mcp_json.exists():
        # Applicability predicate: a missing .mcp.json is only an inactive-
        # applicable feature when a Claude-Code host is actually configured at
        # this root (a ``.claude`` dir is present). A bare directory with no
        # host wired has no MCP server to be absent — that stays OK.
        if (project_root / '.claude').is_dir():
            return DoctorFinding(
                'mcp-json-template-hash', 'ACTIVATION',
                'a Claude-Code host is configured here (.claude/) but no .mcp.json '
                'is present — the Daecore MCP server is not wired, so recall/remember '
                'tools are unavailable. Run `daecore install` to wire the MCP server.',
            )
        return DoctorFinding('mcp-json-template-hash', 'OK', 'no .mcp.json at project root')

    try:
        data = json.loads(mcp_json.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        # Covered by mcp-json-paths; avoid double-reporting.
        return DoctorFinding('mcp-json-template-hash', 'SKIP', '.mcp.json unparseable; see mcp-json-paths')

    recorded_template_hash = data.get('_daecore_setup_template_hash')
    if recorded_template_hash is None:
        return DoctorFinding(
            'mcp-json-template-hash', 'SKIP',
            'no setup hash recorded (legacy or non-daecore-managed .mcp.json)',
        )

    # Compute the expected template hash from the bundled patch template.
    try:
        from daecore.sentinel.hashing import compute_content_hash
        from daecore.sentinel.hashing import normalise_newlines
        from daecore.setup import template_root as _template_root

        tmpl_path = _template_root() / 'claude-code' / 'mcp.json.patch'
        expected_template_hash = compute_content_hash(normalise_newlines(
            tmpl_path.read_text(encoding='utf-8')
        ))
    except Exception as exc:  # noqa: BLE001 — fail-soft; don't break doctor
        return DoctorFinding(
            'mcp-json-template-hash', 'SKIP',
            f'could not compute expected template hash: {exc.__class__.__name__}: {exc}',
        )

    if recorded_template_hash != expected_template_hash:
        return DoctorFinding(
            'mcp-json-template-hash', 'WARN',
            f'.mcp.json template hash drift '
            f'(recorded={recorded_template_hash}, expected={expected_template_hash}). '
            'Run `daecore setup --refresh-templates` to refresh the daecore env block.',
        )

    # Template hash matches. Now check whether the daecore-owned section
    # has been hand-edited since install (content hash drift).
    recorded_content_hash = data.get('_daecore_setup_content_hash')
    if recorded_content_hash is not None:
        try:
            from daecore.setup.merge.json_patch import (
                _canonical_json,
                _collect_owned_payload,
            )
            owned = _collect_owned_payload(data)
            current_content_hash = compute_content_hash(_canonical_json(owned)) if owned else None
        except Exception:  # noqa: BLE001
            current_content_hash = None

        if current_content_hash is not None and recorded_content_hash != current_content_hash:
            return DoctorFinding(
                'mcp-json-template-hash', 'WARN',
                '.mcp.json daecore-owned section has been hand-edited since install '
                '(content hash drift). Run `daecore setup --check` to review the diff, '
                'then `--refresh-templates` to reset to the template or '
                '`--refresh-templates --force` to '
                're-stamp the hash while keeping your edits.',
            )

    return DoctorFinding(
        'mcp-json-template-hash', 'OK',
        f'.mcp.json matches current daecore setup template (hash={recorded_template_hash})',
    )


def _check_codex_cli_config_home(project_root: Path) -> DoctorFinding:
    """Detect the Codex CLI home mismatch that hides a good Daecore config.

    Daecore setup can write the correct ``[mcp_servers.daecore]`` block,
    but Codex will still show no tools if the launching environment points
    Codex at a different home. This check compares ``codex mcp list`` in
    the current environment with the same command under the config home
    Daecore manages.
    """
    import os as _os

    codex_home_env = _os.environ.get('CODEX_HOME')
    codex_home = Path(codex_home_env).expanduser() if codex_home_env else Path.home() / '.codex'
    codex_config = codex_home / 'config.toml'
    project_config = project_root / '.codex' / 'config.toml'

    has_daecore_config = (
        _codex_config_mentions_daecore(codex_config)
        or _codex_config_mentions_daecore(project_config)
    )
    if not has_daecore_config:
        return DoctorFinding('codex-cli-config-home', 'SKIP', 'no Daecore Codex config found')

    if codex_home_env:
        return DoctorFinding(
            'codex-cli-config-home',
            'OK',
            f'CODEX_HOME={codex_home}; Codex should read the Daecore config there',
        )

    rc, out, err = _run_codex_mcp_list()
    if rc is None:
        return DoctorFinding(
            'codex-cli-config-home',
            'WARN',
            f'Daecore Codex config exists at {codex_config}, but Codex CLI '
            f'could not be checked: {err}',
        )
    if rc == 0 and 'daecore' in out:
        return DoctorFinding('codex-cli-config-home', 'OK', 'Codex CLI lists Daecore without CODEX_HOME')

    override_env = dict(_os.environ)
    override_env['CODEX_HOME'] = str(codex_home)
    override_rc, override_out, override_err = _run_codex_mcp_list(env=override_env)
    if override_rc == 0 and 'daecore' in override_out:
        return DoctorFinding(
            'codex-cli-config-home',
            'WARN',
            f'Daecore config is present at {codex_config}, but current '
            f'`codex mcp list` does not see it. Set CODEX_HOME={codex_home} '
            f'in the environment that launches Codex, then restart Codex.',
        )

    detail = (err or out or '').strip()
    if override_err:
        detail = f'{detail}; with CODEX_HOME: {override_err}'.strip('; ')
    # Detect the space-in-home-path EPERM failure machine-agnostically: a shim
    # that splits the home path on the first space sees only the prefix (e.g.
    # `C:\Users\First` of `C:\Users\First Last`) and hits EPERM. Match that
    # truncated prefix for whatever the current user's home actually is.
    home = str(Path.home())
    home_prefix_before_space = home.split(' ', 1)[0] if ' ' in home else ''
    if (
        'EPERM' in detail
        and home_prefix_before_space
        and home_prefix_before_space in detail
    ):
        return DoctorFinding(
            'codex-cli-config-home',
            'WARN',
            f'Daecore Codex config exists at {codex_config}, but the `codex` '
            f'executable on PATH fails before reading MCP config. This usually '
            f'means a stale Windows shim or path-with-space home mismatch. Put '
            f'the correct Codex shim earlier on PATH, set CODEX_HOME={codex_home} '
            f'in the environment that launches Codex, then restart Codex.',
        )
    return DoctorFinding(
        'codex-cli-config-home',
        'WARN',
        f'Daecore Codex config exists at {codex_config}, but Codex CLI did '
        f'not list Daecore. Run `daecore setup --host codex --refresh-templates --yes` '
        f'and restart Codex. Detail: {detail[:240]}',
    )


def _codex_config_mentions_daecore(path: Path) -> bool:
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return False
    return (
        '[mcp_servers.daecore' in text
        or '_daecore_owned: codex.mcp_servers.daecore' in text
    )


def _run_codex_mcp_list(env: dict[str, str] | None = None) -> tuple[int | None, str, str]:
    import shutil
    import subprocess

    codex = shutil.which('codex')
    if not codex:
        return (None, '', 'codex executable not found on PATH')
    try:
        proc = subprocess.run(
            [codex, 'mcp', 'list'],
            capture_output=True,
            text=True,
            timeout=8,
            env=env,
            check=False,
        )
    except OSError as exc:
        return (None, '', f'{type(exc).__name__}: {exc}')
    except subprocess.TimeoutExpired:
        return (None, '', 'codex mcp list timed out after 8s')
    return (proc.returncode, proc.stdout, proc.stderr)


def _windows_path_remediation(bin_dir: str) -> str:
    """Registry-direct PATH persistence — deliberately NOT `pipx ensurepath`,
    which no-ops whenever the directory is already on the SESSION path."""
    return (
        f"Run in any current PowerShell, then open a NEW terminal: "
        f"$add = '{bin_dir}'; "
        f"$entries = ([Environment]::GetEnvironmentVariable('Path','User') "
        f"-split ';') | Where-Object {{ $_ }}; "
        f"if ($add -notin $entries) {{ "
        f"[Environment]::SetEnvironmentVariable('Path', "
        f"(($entries + $add) -join ';'), 'User') }}"
    )


def _persisted_windows_path_entries() -> set[str] | None:
    """User+machine PATH as PERSISTED in the registry (lowercased,
    %var%-expanded). None off-Windows or when the registry is unreadable.

    `shutil.which` consults only the SESSION PATH, which lies in exactly
    the failing case: an install script that prepends the bin dir
    in-session makes `pipx ensurepath` no-op ("already in PATH") without
    persisting anything — the running session works, and every FRESH
    shell reports "daecore is not recognized".
    """
    import os
    import sys

    if sys.platform != 'win32':
        return None
    try:
        import winreg
    except ImportError:
        return None
    entries: set[str] = set()
    for root, subkey in (
        (winreg.HKEY_CURRENT_USER, 'Environment'),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment',
        ),
    ):
        try:
            with winreg.OpenKey(root, subkey) as key:
                value, _kind = winreg.QueryValueEx(key, 'Path')
        except OSError:
            continue
        for part in str(value).split(';'):
            part = os.path.expandvars(part).strip().rstrip('\\').lower()
            if part:
                entries.add(part)
    return entries or None


def _check_daecore_on_path() -> DoctorFinding:
    """Verify the `daecore` shim is invokable from a FRESH shell.

    Two distinct failure shapes both end in "term 'daecore' is not
    recognized" for the operator:

    - Shim on disk but absent from the session PATH: the classic pipx
      ensurepath degradation (e.g. a space in the Windows profile path
      makes pipx warn and skip the PATH step).
    - Shim resolvable in THIS session but its directory never persisted
      to the user/machine PATH: an installer that prepends the dir
      in-session makes ``pipx ensurepath`` no-op as "already in PATH",
      so the current session works and only fresh shells break.

    Custom ``PIPX_BIN_DIR`` locations are honored when probing the disk.
    """
    import os
    import shutil
    import sys

    found = shutil.which('daecore')
    if found:
        bin_dir = str(Path(found).parent)
        persisted = _persisted_windows_path_entries()
        if persisted is not None and bin_dir.rstrip('\\').lower() not in persisted:
            return DoctorFinding(
                'daecore-on-path',
                'WARN',
                f'daecore resolves at {found} in THIS session, but {bin_dir} '
                f'is not on the persisted user/machine PATH — a fresh shell '
                f'will report "daecore is not recognized". '
                f'{_windows_path_remediation(bin_dir)}',
            )
        return DoctorFinding('daecore-on-path', 'OK', f'daecore shim on PATH at {found}')

    # Shim absent from session PATH. Where should it be?
    home = Path.home()
    exe_name = 'daecore.exe' if sys.platform == 'win32' else 'daecore'
    candidates = []
    pipx_bin = os.environ.get('PIPX_BIN_DIR')
    if pipx_bin:
        candidates.append(Path(pipx_bin) / exe_name)
    if sys.platform == 'win32':
        candidates += [
            home / '.local' / 'bin' / 'daecore.exe',
            home / 'AppData' / 'Roaming' / 'Python' / 'Scripts' / 'daecore.exe',
        ]
    else:
        candidates.append(home / '.local' / 'bin' / 'daecore')

    on_disk = next((p for p in candidates if p.exists()), None)
    if on_disk is None:
        return DoctorFinding(
            'daecore-on-path',
            'SKIP',
            'daecore shim not found in any expected pipx bin location; '
            'CLI may not have been installed via pipx.',
        )

    bin_dir = str(on_disk.parent)
    persisted = _persisted_windows_path_entries()
    if persisted is not None and bin_dir.rstrip('\\').lower() in persisted:
        return DoctorFinding(
            'daecore-on-path',
            'OK',
            f'daecore shim at {on_disk} is on the persisted PATH; this '
            f'session predates the PATH change — fresh shells resolve it.',
        )
    if sys.platform == 'win32':
        remediation = _windows_path_remediation(bin_dir)
    else:
        remediation = (
            f'Add {bin_dir} to your shell PATH (or run `pipx ensurepath` '
            f'and reopen the shell).'
        )

    return DoctorFinding(
        'daecore-on-path',
        'WARN',
        f'daecore shim exists at {on_disk} but is not on PATH for the '
        f'current process. A fresh shell would not find `daecore <verb>` — '
        f'invoke via `python -m daecore <verb>` until the PATH fix below '
        f'lands. {remediation}',
    )


# === Encrypted Canonical Storage doctor signals ===
#
# Surface the F-encstore-* failure modes in the doctor report. All six
# checks are read-only — they probe disk + keystore state without
# attempting any recovery (remediation hints live in remediation.py per
# the existing pattern). Tests live under
# tests/doctor/test_encstore_signals.py and exercise each check with
# synthetic failure injection via tempfile.mkdtemp DAECORE_HOME.


def _check_keychain_unreachable_at_startup() -> DoctorFinding:
    """WARN when the keystore chain cannot deliver a master key.

    Probes :func:`daecore.security.sqlcipher_keystore.resolve_key` with
    ``encryption_required=False`` so the chain returns its verdict instead
    of raising :class:`KeystoreUnavailableError` on the MACHINE_DERIVED
    branch (that branch is surfaced separately by
    ``machine-derived-tier-refused``). An ``UNAVAILABLE`` verdict means no
    backend in the chain returned a key — the daemon would refuse to start
    in encrypt-at-rest mode (F-encstore-keychain-unreachable-at-startup).
    """
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        verdict = _keystore.resolve_key(
            config=None, encryption_required=False,
        )
    except Exception as exc:  # noqa: BLE001 — keystore probe never crashes doctor
        return DoctorFinding(
            'keychain-unreachable-at-startup', 'WARN',
            f'keystore probe raised {type(exc).__name__}: {exc}. '
            f'Daemon would refuse to start in encrypt-at-rest mode. Run '
            f'`daecore doctor` for keystore backend diagnosis.',
            payload=EncStoreFailure(
                failure_mode='keychain_unreachable_at_startup',
                detail=f'keystore probe raised {type(exc).__name__}: {exc}',
            ),
        )
    if verdict.backend is _keystore.KeystoreBackend.UNAVAILABLE or verdict.key is None:
        warning = verdict.warning or 'no backend in the chain returned a key'
        return DoctorFinding(
            'keychain-unreachable-at-startup', 'WARN',
            f'keystore verdict: UNAVAILABLE ({warning}). Daemon would '
            f'refuse to start in encrypt-at-rest mode. Run `daecore '
            f'doctor` for keystore backend diagnosis.',
            payload=EncStoreFailure(
                failure_mode='keychain_unreachable_at_startup',
                detail=str(warning),
            ),
        )
    return DoctorFinding(
        'keychain-unreachable-at-startup', 'OK',
        f'keystore backend reachable ({verdict.backend.value})',
    )


def _check_project_key_decrypt_fail(config=None) -> DoctorFinding:
    """WARN if any ``<home>/projects/*/project_key.enc`` cannot be decrypted.

    Check name ``project-key-decrypt-fail`` matches the catalog entry
    ``F-encstore-project-key-decrypt-fail``. The current
    implementation derives per-project keys via HKDF on the fly (no
    ``project_key.enc`` is persisted in the happy path), so this check is
    a no-op when none are present on disk. The check still has value when
    a future operator workflow opts to persist them, or when a test
    injects a synthetic corrupt file — operators are surfaced the
    affected project ids so they can scope investigation.

    Resolution: prefer ``config.memory_root.parent`` when a config is
    supplied (parity with ``_load_ecs_marker_and_resolve_key`` in
    ``memory/store.py``), else fall back to :func:`home`. The default
    ``config=None`` keeps the no-arg call from the existing test suite
    working unchanged.
    """
    home_root: Path | None = None
    if config is not None:
        memory_root = getattr(config, 'memory_root', None)
        if memory_root is not None:
            home_root = Path(memory_root).parent
    if home_root is None:
        home_root = home()
    projects_dir = home_root / 'projects'
    if not projects_dir.exists():
        return DoctorFinding('project-key-decrypt-fail', 'OK', 'no projects directory yet')
    failing: list[str] = []
    affected_ids: list[str] = []
    found = 0
    for project_dir in sorted(projects_dir.iterdir()):
        if not project_dir.is_dir():
            continue
        key_path = project_dir / 'project_key.enc'
        if not key_path.exists():
            continue
        found += 1
        try:
            blob = key_path.read_bytes()
        except OSError as exc:
            failing.append(f'{project_dir.name} (read error: {exc})')
            affected_ids.append(project_dir.name)
            continue
        if not blob or len(blob) < 32:
            failing.append(project_dir.name)
            affected_ids.append(project_dir.name)
            continue
        # Header-shape probe: a valid Fernet envelope always starts with
        # version byte 0x80 (per cryptography.fernet token format). The
        # actual master key is not available in the doctor context, so a
        # real decrypt is unavailable; a well-formed-header probe is
        # the operator-safe heuristic for "obviously-corrupt random bytes
        # were dropped here". A future doctor pass that has the master
        # key in RSS can upgrade this to a real decrypt attempt.
        if not blob.startswith(b'\x80'):
            failing.append(project_dir.name)
            affected_ids.append(project_dir.name)
    if failing:
        return DoctorFinding(
            'project-key-decrypt-fail', 'WARN',
            f'{len(failing)} project_key.enc file(s) failed integrity probe: '
            f'{", ".join(failing[:10])}. Inspect the affected projects; key '
            f'corruption blocks per-project store access.',
            payload=EncStoreFailure(
                failure_mode='project_key_decrypt_fail',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=tuple(affected_ids),
                detail=f'{len(failing)} project_key.enc file(s) failed integrity probe',
            ),
        )
    if found == 0:
        return DoctorFinding('project-key-decrypt-fail', 'OK', 'no persisted project_key.enc files (deterministic derivation)')
    return DoctorFinding('project-key-decrypt-fail', 'OK', f'{found} project_key.enc file(s) probe OK')


def _check_page_checksum_mismatch() -> DoctorFinding:
    """BREACH-level FAIL when any ``store.enc`` reports cipher integrity errors.

    Enumerates ``<home>/projects/*/store.enc`` and opens each via
    :func:`daecore.storage.encrypted.open_encrypted_db`, then runs
    ``PRAGMA cipher_integrity_check``. Any non-"ok" result is the breach
    signal F-encstore-sqlcipher-page-checksum-mismatch.

    The check requires the keystore to deliver a master key; without it
    the store cannot be opened. In that branch the check returns SKIP so
    the keystore-unreachable check is the operator's primary alert.
    """
    projects_dir = home() / 'projects'
    if not projects_dir.exists():
        return DoctorFinding('page-checksum-mismatch', 'OK', 'no projects directory yet')
    enc_stores = sorted(
        p / 'store.enc'
        for p in projects_dir.iterdir()
        if p.is_dir() and (p / 'store.enc').exists()
    )
    if not enc_stores:
        return DoctorFinding('page-checksum-mismatch', 'OK', 'no encrypted stores yet')
    try:
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.storage.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
            verify_page_integrity,
        )
    except ImportError as exc:
        return DoctorFinding(
            'page-checksum-mismatch', 'SKIP',
            f'encrypted-store dependency unavailable: {exc}',
        )
    try:
        verdict = _keystore.resolve_key(
            config=None, encryption_required=False,
        )
    except Exception as exc:  # noqa: BLE001
        return DoctorFinding(
            'page-checksum-mismatch', 'SKIP',
            f'cannot resolve master key for integrity probe: {exc}',
        )
    if verdict.key is None:
        return DoctorFinding(
            'page-checksum-mismatch', 'SKIP',
            'master key unavailable — see keychain-unreachable-at-startup',
        )
    # If the keystore degraded to MACHINE_DERIVED or UNAVAILABLE, the
    # derived per-project key will not match the key that encrypted the
    # store and ``open_encrypted_db`` will raise. That is a transient
    # keystore signal (for example, Touch ID lockout), not a page-checksum
    # breach. Skip rather than fire a quarantine-worthy FAIL.
    if (
        verdict.backend is _keystore.KeystoreBackend.MACHINE_DERIVED
        or verdict.backend is _keystore.KeystoreBackend.UNAVAILABLE
    ):
        return DoctorFinding(
            'page-checksum-mismatch', 'SKIP',
            'page-checksum probe skipped: keystore returned weaker tier '
            'than required to derive project key',
            payload=EncStoreFailure(
                failure_mode='page_checksum_probe_skipped_keystore_weak',
                detail=f'keystore backend tier: {verdict.backend.value}',
            ),
        )
    master_key = verdict.key

    # Substrings that mark a genuine cryptographic-integrity breach.
    # Anything outside this set on the open path is treated as transient
    # (file locked, file moved, generic sqlite hiccup).
    _BREACH_MARKERS = (
        'hmac',
        'cipher_integrity_check',
        'file is not a database',
        'decryption failed',
        'key verification failed',
    )

    def _classify_exception(exc: BaseException) -> str:
        """Return 'breach' or 'transient' based on exception message text."""
        msg = str(exc).lower()
        for marker in _BREACH_MARKERS:
            if marker in msg:
                return 'breach'
        return 'transient'

    # Route every detected breach through BreachWatcher so the doctor
    # path and the daemon reconciler path agree on a single sentinel
    # writer. Without that routing, an operator running ``daecore
    # doctor`` could see BREACH-level FAIL on page-checksum-mismatch
    # while the recall gate continues to serve the tampered project —
    # the gate reads the sentinel that the doctor never wrote.
    from daecore.archon.breach import BreachWatcher
    watcher = BreachWatcher(home())

    def _persist_page_checksum_breach(store_path: Path) -> None:
        watcher.check_page_checksum(
            None,
            verifier=lambda _conn: False,
            affected_path=str(store_path),
        )

    breach: list[str] = []
    transient: list[str] = []
    for store_path in enc_stores:
        project_id = store_path.parent.name
        # Open + integrity-check distinguishes two open-failure modes:
        #   * breach: cipher-integrity / wrong-key markers in exception text
        #   * transient: file locked / generic sqlite error / unknown
        try:
            project_key = derive_project_key(master_key, project_id)
            conn = open_encrypted_db(store_path, project_key)
        except EncryptedDbUnavailable as exc:
            kind = _classify_exception(exc)
            if kind == 'breach':
                _persist_page_checksum_breach(store_path)
            (breach if kind == 'breach' else transient).append(
                f'{project_id} (open failed: {type(exc).__name__})',
            )
            continue
        except (ValueError, TypeError) as exc:
            # ValueError/TypeError on the key derivation/format path is
            # a runtime contract bug, not a stored-data breach; classify
            # as transient so a healthy store is not quarantined.
            transient.append(
                f'{project_id} (key shape error: {type(exc).__name__})',
            )
            continue
        except Exception as exc:  # noqa: BLE001 — driver-class is unstable
            kind = _classify_exception(exc)
            if kind == 'breach':
                _persist_page_checksum_breach(store_path)
            (breach if kind == 'breach' else transient).append(
                f'{project_id} (open raised {type(exc).__name__})',
            )
            continue
        try:
            ok = verify_page_integrity(conn)
            if not ok:
                _persist_page_checksum_breach(store_path)
                breach.append(project_id)
        except EncryptedDbUnavailable as exc:
            # The probe itself raised; only count it as breach when the
            # message text matches a real integrity marker — driver-level
            # transient failures should not fire BREACH.
            kind = _classify_exception(exc)
            if kind == 'breach':
                _persist_page_checksum_breach(store_path)
            (breach if kind == 'breach' else transient).append(
                f'{project_id} (integrity probe raised: {exc})',
            )
        except Exception as exc:  # noqa: BLE001 — driver-class is unstable
            kind = _classify_exception(exc)
            if kind == 'breach':
                _persist_page_checksum_breach(store_path)
            (breach if kind == 'breach' else transient).append(
                f'{project_id} (integrity probe raised {type(exc).__name__}: {exc})',
            )
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
    if breach:
        affected_ids = tuple(entry.split(' (', 1)[0] for entry in breach)
        return DoctorFinding(
            'page-checksum-mismatch', 'FAIL',
            f'BREACH: {len(breach)} encrypted store(s) failed page-integrity '
            f'check: {", ".join(breach[:10])}. Stop using the affected '
            f'project(s) and restore from `daecore backup` or `daecore '
            f'export`. F-encstore-sqlcipher-page-checksum-mismatch.',
            payload=EncStoreFailure(
                failure_mode='page_checksum_mismatch',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=affected_ids,
                detail=f'{len(breach)} encrypted store(s) failed page-integrity check',
            ),
        )
    if transient:
        affected_ids = tuple(entry.split(' (', 1)[0] for entry in transient)
        return DoctorFinding(
            'page-checksum-mismatch', 'WARN',
            f'{len(transient)} encrypted store(s) could not be probed '
            f'(transient): {", ".join(transient[:10])}. Re-run doctor once '
            f'the keystore or file lock clears; this is NOT a breach signal.',
            payload=EncStoreFailure(
                failure_mode='page_checksum_probe_failed_transient',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=affected_ids,
                detail=f'{len(transient)} encrypted store(s) failed transient probe',
            ),
        )
    return DoctorFinding(
        'page-checksum-mismatch', 'OK',
        f'{len(enc_stores)} encrypted store(s) passed page-integrity check',
    )


def _check_tpm_unavailable_after_opt_in() -> DoctorFinding:
    """WARN if the operator opted into TPM but the chain no longer resolves it.

    Detection: ``<home>/.tpm_opted_in`` marker exists AND the current
    ``resolve_key`` verdict's backend is not TPM. This catches hardware
    rotation, TPM clearing, and TPM-SDK regressions —
    F-encstore-tpm-unavailable-after-opt-in.
    """
    marker = home() / '.tpm_opted_in'
    if not marker.exists():
        return DoctorFinding('tpm-unavailable-after-opt-in', 'OK', 'TPM not opted in')
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        verdict = _keystore.resolve_key(
            config=None, encryption_required=False,
        )
    except Exception as exc:  # noqa: BLE001
        return DoctorFinding(
            'tpm-unavailable-after-opt-in', 'WARN',
            f'TPM opt-in marker present but keystore probe raised '
            f'{type(exc).__name__}: {exc}. Recover via the key-escrow '
            f'recovery flow.',
            payload=EncStoreFailure(
                failure_mode='tpm_unavailable_after_opt_in',
                detail=f'keystore probe raised {type(exc).__name__}: {exc}',
            ),
        )
    if verdict.backend is _keystore.KeystoreBackend.TPM:
        return DoctorFinding(
            'tpm-unavailable-after-opt-in', 'OK',
            'TPM backend still resolving',
        )
    return DoctorFinding(
        'tpm-unavailable-after-opt-in', 'WARN',
        f'TPM opt-in marker present but current backend is '
        f'{verdict.backend.value}. Hardware change or TPM clear likely. '
        f'Recover via the key-escrow recovery flow.',
        payload=EncStoreFailure(
            failure_mode='tpm_unavailable_after_opt_in',
            detail=f'current backend tier: {verdict.backend.value}',
        ),
    )


def _check_machine_derived_tier_refused() -> DoctorFinding:
    """ERROR when encryption is on, only machine-derived is available, no override.

    ``DAECORE_ENCRYPT_AT_REST=1`` AND the verdict tier is MACHINE_DERIVED
    AND ``DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK`` is NOT set is the exact
    branch that ``sqlcipher_keystore.resolve_key`` refuses by raising
    :class:`KeystoreUnavailableError` (F-encstore-machine-derived-tier-
    refused). Surface as FAIL because the daemon will not start.
    """
    import os as _os
    env_truthy = {'1', 'true', 'yes', 'on'}
    encrypt_at_rest = _os.environ.get('DAECORE_ENCRYPT_AT_REST', '').strip().lower()
    if encrypt_at_rest not in env_truthy:
        return DoctorFinding(
            'machine-derived-tier-refused', 'OK',
            'encrypt-at-rest not enabled via env',
        )
    allow_weak = _os.environ.get(
        'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', '',
    ).strip().lower() in env_truthy
    if allow_weak:
        return DoctorFinding(
            'machine-derived-tier-refused', 'OK',
            'machine-derived tier explicitly allowed via _ALLOW_WEAK override',
        )
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        verdict = _keystore.resolve_key(
            config=None, encryption_required=False,
        )
    except Exception as exc:  # noqa: BLE001
        return DoctorFinding(
            'machine-derived-tier-refused', 'WARN',
            f'keystore probe raised {type(exc).__name__}: {exc}',
            payload=EncStoreFailure(
                failure_mode='machine_derived_tier_refused',
                detail=f'keystore probe raised {type(exc).__name__}: {exc}',
            ),
        )
    if verdict.backend is _keystore.KeystoreBackend.MACHINE_DERIVED:
        return DoctorFinding(
            'machine-derived-tier-refused', 'FAIL',
            'DAECORE_ENCRYPT_AT_REST=1 but only the machine-derived '
            'fallback key is available. Daemon refuses to start. '
            'Install/configure a TPM or OS keychain backend, or set '
            'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1 for local dev only. '
            'F-encstore-machine-derived-tier-refused.',
            payload=EncStoreFailure(
                failure_mode='machine_derived_tier_refused',
                detail='current backend tier: MACHINE_DERIVED',
            ),
        )
    return DoctorFinding(
        'machine-derived-tier-refused', 'OK',
        f'strong keystore backend resolving ({verdict.backend.value})',
    )


def _check_migration_verify_fail() -> DoctorFinding:
    """WARN if any ``migration_to_encrypted_failed`` event landed in the last 7 days.

    The migrate verb writes a ``migration_kind`` metadata tag of
    ``migration_to_encrypted_failed`` into the project's events table on
    verification failure (per migrate_commands._emit_migration_event).
    During the migrate window the same event also lands in
    ``<home>/events.jsonl`` plaintext form (pre-encryption) so doctor can
    surface it without holding the master key. Scan both surfaces.

    Within the last 7 days → WARN; older events are dropped as stale
    history. F-encstore-migration-verify-fail.
    """
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=7)
    candidates: list[Path] = []
    root = home()
    # Scan plaintext event surfaces. The migration-to-doctor contract
    # (tests/cli/test_cli_migrate.py
    # ::test_migrate_verify_fail_writes_failed_event_to_plaintext) pins the
    # primary path as ``<home>/memory/events.jsonl`` (JsonlBackend default);
    # ``<home>/events.jsonl`` and ``<home>/daemon_events.jsonl`` are scanned
    # as defense-in-depth for hosts that have customised event-log locations.
    candidates.append(root / 'memory' / 'events.jsonl')
    candidates.append(root / 'events.jsonl')
    candidates.append(root / 'daemon_events.jsonl')
    projects_dir = root / 'projects'
    if projects_dir.exists():
        for project_dir in projects_dir.iterdir():
            if not project_dir.is_dir():
                continue
            candidates.append(project_dir / 'events.jsonl')
    failures: list[tuple[str, str]] = []  # (project_id, timestamp)
    for path in candidates:
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            metadata = row.get('metadata') if isinstance(row, dict) else None
            if not isinstance(metadata, dict):
                metadata = {}
            # Primary detection: match the typed enum value stamped by the
            # current _build_migration_event signature.
            event_type = row.get('event_type') if isinstance(row, dict) else None
            from daecore.memory.schema import MemoryEventType
            is_failure_event = (
                event_type == MemoryEventType.MIGRATION_TO_ENCRYPTED_FAILED.value
            )
            if not is_failure_event:
                # Backward-compat: older on-disk events written before the
                # typed enum existed carry metadata['migration_kind'] instead.
                # Keep this branch so a legacy events.jsonl does not go silent.
                # Can be removed in a future cleanup pass once all active homes
                # have been migrated or their logs rotated.
                mig_kind = metadata.get('migration_kind') or row.get('migration_kind')
                if mig_kind != 'migration_to_encrypted_failed':
                    continue
            ts = _parse_event_datetime(
                row.get('created_at') or row.get('timestamp'),
            )
            if ts is not None and ts < cutoff:
                continue
            # Primary source: metadata['project_id'] stamped by the new
            # _build_migration_event. Fall back to path.parent.name for
            # legacy events that predate the project_id stamp.
            project_id = metadata.get('project_id')
            if not project_id:
                # Backward-compat fallback — path.parent.name yields
                # the project directory name for per-project event logs, but
                # produces "memory" for the plaintext fallback path
                # <home>/memory/events.jsonl. The primary source above avoids
                # this bug for new events; the fallback is retained for
                # legacy on-disk logs only.
                project_id = (
                    path.parent.name
                    if path.parent != root
                    else (row.get('project_id') or 'unknown')
                )
            failures.append(
                (project_id, row.get('created_at') or row.get('timestamp') or '?'),
            )
    if failures:
        first = failures[:3]
        affected_ids = tuple(p for p, _t in failures)
        return DoctorFinding(
            'migration-verify-fail', 'WARN',
            f'{len(failures)} migrate-to-encrypted failure(s) in the last 7 days: '
            f'{"; ".join(f"{p}@{t}" for p, t in first)}'
            f'{" (+more)" if len(failures) > 3 else ""}. Investigate the '
            f'failure log; F-encstore-migration-verify-fail.',
            payload=EncStoreFailure(
                failure_mode='migration_verify_fail',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=affected_ids,
                detail=f'{len(failures)} failure(s) in the last 7 days; first timestamp {failures[0][1]}',
            ),
        )
    return DoctorFinding(
        'migration-verify-fail', 'OK',
        'no migration_to_encrypted_failed events in the last 7 days',
    )


# === Reporting helpers ===


def status_summary(checks: list[DoctorFinding]) -> dict[str, int]:
    return {
        'ok': sum(1 for c in checks if c.status == 'OK'),
        'warn': sum(1 for c in checks if c.status == 'WARN'),
        'fail': sum(1 for c in checks if c.status == 'FAIL'),
        'skip': sum(1 for c in checks if c.status == 'SKIP'),
        'activation': sum(1 for c in checks if c.status == 'ACTIVATION'),
    }


def _serialize_finding(finding: DoctorFinding) -> dict:
    """Render a finding into the JSON-friendly dict shape used by ``report``.

    ``payload=None`` is omitted entirely (no ``"payload": null`` clutter in
    the doctor JSON output); a populated structured payload is serialized
    via :func:`dataclasses.asdict` so nested dataclasses such as
    :class:`EncStoreFailure` round-trip cleanly into JSON.
    """
    row: dict = {
        'name': finding.name,
        'status': finding.status,
        'message': finding.message,
    }
    if finding.payload is None:
        return row
    if dataclasses.is_dataclass(finding.payload) and not isinstance(finding.payload, type):
        row['payload'] = dataclasses.asdict(finding.payload)
    else:
        row['payload'] = finding.payload
    return row


def report(checks: list[DoctorFinding], memory_stats: dict) -> dict:
    summary = status_summary(checks)
    # ACTIVATION outranks FAIL in the report's top-line status: an
    # applicable-but-inactive feature is the loudest signal the surface can
    # carry, so the worklist leads with it.
    if summary.get('activation'):
        status = 'activation'
    elif summary['fail']:
        status = 'fail'
    elif summary['warn']:
        status = 'warn'
    else:
        status = 'ok'
    return {
        'status': status,
        'summary': summary,
        'checks': [_serialize_finding(finding) for finding in checks],
        'memory': memory_stats,
    }


def safe_run_check(check_fn, *args) -> DoctorFinding:
    """Run a doctor check, converting any unexpected exception into a FAIL.

    Without this wrapper a check that raises (typically a missing
    transitive dependency like ``sqlite_vec`` causing an ImportError on
    ``from daecore import storage``) would propagate up out of the
    ``checks`` list comprehension and crash the entire ``cmd_doctor``
    command — the exact opposite of what doctor is for. Surfacing
    the exception class + message keeps the rest of the report
    visible and actionable.
    """
    name = check_fn.__name__
    if name.startswith('_check_'):
        name = name[len('_check_'):]
    elif name.startswith('_doctor_check_'):
        name = name[len('_doctor_check_'):]
    try:
        return check_fn(*args)
    except Exception as exc:  # noqa: BLE001 — broad by design
        return DoctorFinding(
            name=name,
            status='FAIL',
            message=f'check crashed: {type(exc).__name__}: {exc}',
        )


# === Registry + orchestrator ===


# Arg-kind constants. Each registry entry carries one so the orchestrator
# knows how to invoke its check without consulting a name-keyed if-else
# block (which used to drift from the registry when checks were added).
ARG_NONE: str = 'none'              # check takes no args
ARG_CONFIG: str = 'config'          # check takes (config,)
ARG_PROJECT_ROOT: str = 'project_root'  # check takes (project_root,)
ARG_MEMORY_STATS: str = 'memory_stats'  # check takes (memory_stats,) — precomputed by orchestrator

_VALID_ARG_KINDS: frozenset[str] = frozenset({
    ARG_NONE, ARG_CONFIG, ARG_PROJECT_ROOT, ARG_MEMORY_STATS,
})


def _check_salience_fire_unverified(config) -> DoctorFinding:
    """Persistent signal when the Salience pedigree floor is loosened.

    ``[salience] fire_unverified=true`` is the sole, operator opt-in loosening of
    the fail-closed pre-attentive floor (the indirect-injection barrier). It is
    fail-open by design, so surface it persistently until the floor is restored.
    """
    salience = getattr(config, 'salience', None)
    if getattr(salience, 'fire_unverified', False):
        return DoctorFinding(
            'salience-fire-unverified', 'WARN',
            'salience.fire_unverified=true — pre-attentive pedigree floor loosened; '
            'un-curated memory can fire (operator opt-in, fail-open). Set '
            '[salience] fire_unverified=false to restore the fail-closed floor.',
        )
    return DoctorFinding('salience-fire-unverified', 'OK', 'pedigree floor fail-closed')


def _configured_claude_hosts() -> list[Path]:
    """Return the Claude-Code host roots that have a ``.claude`` dir present.

    The salience relay (``prompt-salience-relay.js``) installs under both
    the user-scope host (``~/.claude``) and the project-scope host
    (``<cwd>/.claude``). A host is "configured" when its ``.claude`` directory
    exists; an absent ``.claude`` means there is no host to wire the relay
    into, so the relay's absence there is not an inactive-applicable feature.
    """
    out: list[Path] = []
    for root in (Path.home(), Path.cwd()):
        claude_dir = root / '.claude'
        if claude_dir.is_dir():
            out.append(claude_dir)
    return out


def _salience_relay_installed(claude_dir: Path) -> bool:
    """True if the UserPromptSubmit salience relay is wired into one host.

    The relay needs BOTH halves to fire: the hook script on disk
    (``hooks/prompt/prompt-salience-relay.js``) AND its registration in
    ``settings.json`` under ``/hooks/UserPromptSubmit`` (carrying the Daecore
    sentinel). A script present but unregistered never runs; a registration
    pointing at a missing script errors at prompt time. Require both.
    """
    hook_file = claude_dir / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
    if not hook_file.exists():
        return False
    settings = claude_dir / 'settings.json'
    if not settings.exists():
        return False
    try:
        text = settings.read_text(encoding='utf-8')
    except OSError:
        return False
    # Sentinel-substring match: the relay registration carries the Daecore
    # ownership sentinel (claude.hooks.user-prompt-salience@1). Matching the
    # sentinel rather than parsing the hook array keeps this read tolerant of
    # the operator's surrounding hook entries.
    return 'user-prompt-salience' in text and 'UserPromptSubmit' in text


def _check_salience_relay(config) -> DoctorFinding:
    """Surface a configured-but-unwired UserPromptSubmit salience relay.

    The salience firing engine reaches an AI host only through the
    ``prompt-salience-relay.js`` UserPromptSubmit relay. When salience is
    enabled (the default) and a Claude-Code host is configured but the relay
    is not wired into it, firing is silently dead: memories never surface at
    prompt time even though the engine is live. That silent inactivity is the
    loudness inversion this check exists to kill.

    ``install`` wires the relay into exactly one host scope (project XOR user),
    never both, so on a typical machine where both ``~/.claude`` and
    ``<cwd>/.claude`` exist, a correct single-scope install leaves the other host
    present-but-unwired. ACTIVATION therefore fires only when EVERY configured
    host is unwired — firing is dead only if no host carries the relay. A relay
    wired into at least one host reaches this session (OK); disabled salience or
    no configured host is SKIP (not applicable).
    """
    salience = getattr(config, 'salience', None)
    if not getattr(salience, 'enabled', True):
        return DoctorFinding(
            'salience-relay', 'SKIP',
            'salience.enabled=false — firing disabled by operator; relay n/a',
        )
    hosts = _configured_claude_hosts()
    if not hosts:
        return DoctorFinding(
            'salience-relay', 'SKIP',
            'no Claude-Code host configured (.claude/) — no relay target',
        )
    wired = [str(h) for h in hosts if _salience_relay_installed(h)]
    if not wired:
        # No host carries the relay: firing is genuinely dead. (A single wired
        # host is enough — install targets one scope, not both.)
        return DoctorFinding(
            'salience-relay', 'ACTIVATION',
            'salience firing is enabled but the UserPromptSubmit relay '
            '(prompt-salience-relay.js) is not wired into any configured host '
            f'({", ".join(str(h) for h in hosts)}) — fired memories never reach '
            'the host. Run `daecore install` to wire the relay.',
        )
    return DoctorFinding(
        'salience-relay', 'OK',
        f'UserPromptSubmit salience relay wired into {len(wired)} of '
        f'{len(hosts)} configured host(s)',
    )


def _check_reconciler_readback(config) -> DoctorFinding:
    """Read reconciler output and surface loud/drift states back through doctor.

    Closes the reconciler loop: the daemon reconciler loop writes
    ``<home>/.archon/reconciler_state.json`` every iteration, but nothing in
    doctor read it — so a reconciler that fired was invisible. This check reads
    that snapshot (via the single-sourced relative path). Any state in
    ``_DOCTOR_VISIBLE_STATES`` (``BREACH_SIGNAL`` and ``REPAIR_BLOCKED_EXTERNAL``)
    maps to ACTIVATION (loud, exit-1): an integrity break must stop the operator,
    and a self-repair blocked on an external dependency needs operator action —
    neither may read green. Driving the bucketing off ``_DOCTOR_VISIBLE_STATES``
    (rather than a hardcoded BREACH-only branch) means a future doctor-visible
    state cannot silently regress to OK. ``DRIFT_DETECTED`` maps to WARN
    (advisory, not exit-1, so transient drift never fails install or a standalone
    doctor run). All-IN_SYNC is OK. A missing snapshot is SKIP (the daemon never
    ran a reconciler iteration here); an unreadable snapshot is WARN, never a crash.
    """
    from daecore.archon.reconcilers._base import _DOCTOR_VISIBLE_STATES
    from daecore.cli.inspect_commands import RECONCILER_SNAPSHOT_RELATIVE

    doctor_visible_values = {s.value for s in _DOCTOR_VISIBLE_STATES}

    home_dir = None
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        home_dir = Path(memory_root).parent
    else:
        try:
            home_dir = home()
        except Exception:  # noqa: BLE001
            home_dir = None
    if home_dir is None:
        return DoctorFinding(
            'reconciler-readback', 'SKIP',
            'could not resolve Daecore home — reconciler snapshot unread',
        )
    snapshot_path = Path(home_dir) / RECONCILER_SNAPSHOT_RELATIVE
    if not snapshot_path.exists():
        return DoctorFinding(
            'reconciler-readback', 'SKIP',
            'no reconciler_state.json — daemon has not run a reconciler iteration',
        )
    try:
        snapshot = json.loads(snapshot_path.read_text(encoding='utf-8'))
        reconcilers = snapshot.get('reconcilers', {}) if isinstance(snapshot, dict) else {}
    except (OSError, json.JSONDecodeError, AttributeError) as exc:
        return DoctorFinding(
            'reconciler-readback', 'WARN',
            f'reconciler_state.json present but unreadable '
            f'({exc.__class__.__name__}: {exc}); re-run after the daemon rewrites it',
        )
    # Loud states are driven off _DOCTOR_VISIBLE_STATES so a future
    # doctor-visible reconciler state (added to that set) surfaces as ACTIVATION
    # automatically rather than silently falling through to the OK return.
    loud: list[str] = []
    drifted: list[str] = []
    for rid, entry in reconcilers.items():
        state = entry.get('state') if isinstance(entry, dict) else None
        if state in doctor_visible_values:
            loud.append(str(rid))
        elif state == 'DRIFT_DETECTED':
            drifted.append(str(rid))
    if loud:
        # Loud: a reconciler detected a tamper-evidence / integrity break
        # (BREACH_SIGNAL) or is blocked awaiting operator action on an external
        # dependency (REPAIR_BLOCKED_EXTERNAL). Surface at the top of the worklist.
        return DoctorFinding(
            'reconciler-readback', 'ACTIVATION',
            f'reconciler needs operator action: {", ".join(sorted(loud))} — '
            'BREACH_SIGNAL or REPAIR_BLOCKED_EXTERNAL detected; investigate, then '
            'run `daecore inspect reconcilers` for evidence (and `daecore breach '
            'acknowledge` on a confirmed breach).',
        )
    if drifted:
        # DRIFT is advisory (WARN, not exit-1): often transient, and failing
        # install/standalone doctor on every transient drift would be noise.
        return DoctorFinding(
            'reconciler-readback', 'WARN',
            f'reconciler DRIFT_DETECTED: {", ".join(sorted(drifted))} — '
            'a reconciler reports drift; run `daecore inspect reconcilers` to review.',
        )
    return DoctorFinding(
        'reconciler-readback', 'OK',
        f'{len(reconcilers)} reconciler(s) IN_SYNC',
    )


def _check_content_rekey_pending(config) -> DoctorFinding:
    """Surface a store that predates the content-only memory id, loud.

    ``memory_id`` is content-ONLY (schema.py): a record's id is a hash of its
    normalized content alone. Every record written BEFORE that change was keyed
    under the legacy ``f'{scope or ""}\\n{content}'`` form, so its on-disk id
    differs from its content-only id -- even for scope=None. The remember path
    is an exact content-only-id lookup with NO legacy/dual-read fallback (the
    operator deliberately removed the write-path probe), so a later exact-repeat
    ``remember`` of the same content MISSES the stranded legacy record and
    INSERTS a second one instead of reinforcing. Nothing auto-heals this: the
    only fix is the manual ``daecore migrate content-rekey --apply``.

    This is a read-only diagnostic -- it never mutates the store. It REUSES the
    migration's own dry-run census (``content_rekey(apply=False)``) so the
    doctor signal matches EXACTLY what ``--apply`` would fix: that census keys
    off the on-disk dict key, returns before any write, and counts every record
    whose stored id differs from its content-only id (``records_rekeyed``) plus
    every multi-record content collision (``merge_groups``). ACTIVATION (loud,
    exit-1) because an unmigrated store silently duplicates on repeat writes and
    is a gated precondition for the deploy. A missing/unresolved store is SKIP
    (nothing to migrate); a read/open error is WARN, never a crash. After the
    operator runs the migration the census returns 0/0 and this reads OK,
    idempotently.
    """
    try:
        from daecore.memory import MemoryStore
        store = MemoryStore(config)
    except Exception as exc:  # noqa: BLE001 -- doctor should report, not crash.
        return DoctorFinding(
            'content-rekey-pending', 'SKIP',
            f'memory store unresolved ({type(exc).__name__}); nothing to migrate',
        )
    if not getattr(store, 'memory_dir', None) or not store.memory_dir.exists():
        return DoctorFinding(
            'content-rekey-pending', 'SKIP',
            'no memory store on disk -- nothing to content-rekey',
        )
    try:
        from daecore.memory.content_rekey import content_rekey
        result = content_rekey(store, apply=False)
    except Exception as exc:  # noqa: BLE001 -- read error -> WARN, never crash.
        return DoctorFinding(
            'content-rekey-pending', 'WARN',
            f'could not census the memory store for content-rekey '
            f'({type(exc).__name__}: {exc}); re-run after the store is readable',
        )
    pending = result['records_rekeyed'] or result['merge_groups']
    if pending:
        return DoctorFinding(
            'content-rekey-pending', 'ACTIVATION',
            f"memory store not content-rekeyed: {result['records_rekeyed']} record(s) "
            f"on a stale legacy id, {result['merge_groups']} content-collision group(s) "
            "-- exact repeats will DUPLICATE instead of reinforce. Run "
            "`daecore migrate content-rekey --apply` (back up first).",
        )
    return DoctorFinding(
        'content-rekey-pending', 'OK',
        'memory store ids are content-uniform',
    )


def _check_content_rekey_integrity(config) -> DoctorFinding:
    """Detect a store left mid-migration by a crashed content-rekey, loud.

    The pending census (``_check_content_rekey_pending``) keys solely off
    record-id-vs-content-id, so it CANNOT see a partial migration: a crash that
    rewrote the records onto content-only ids but died before the events/edges
    replace leaves every record uniform (census reads zero work, returns the
    early no-op) while the reference tables still point at vanished old ids. That
    stale census would green-light the deploy on a half-migrated store. This
    check is the necessary complement.

    The reliable partial-migration signal is the JSONL backend's leftover
    crash-recovery journal (``.content-rekey.journal``): it is written before the
    multi-file replaces and cleared only after all three complete, so its
    presence means a rekey was interrupted between replaces. A scan for dangling
    record-id FKs is deliberately NOT used: ``execute_due_forgets`` removes a
    record's row + edges but intentionally KEEPS its events (events.jsonl is an
    append-only audit trail), so an event ``record_id`` pointing at a forgotten
    record is a HEALTHY by-design state on every store that has ever forgotten --
    flagging it would fire a destructive "restore backup" alarm on a clean store.
    The encrypted SqlcipherBackend commits the rekey in one atomic transaction
    (a crash rolls back, no partial state, no journal), so it never trips this
    check -- correct.

    Read-only. ACTIVATION (loud, exit-1) when a recovery journal is present: the
    operator re-runs the migration, which replays the journal idempotently. A
    missing/unresolved store is SKIP; a read error is WARN, never a crash. A
    clean store reads OK.
    """
    try:
        from daecore.memory import MemoryStore
        store = MemoryStore(config)
    except Exception as exc:  # noqa: BLE001 -- doctor should report, not crash.
        return DoctorFinding(
            'content-rekey-integrity', 'SKIP',
            f'memory store unresolved ({type(exc).__name__}); nothing to check',
        )
    if not getattr(store, 'memory_dir', None) or not store.memory_dir.exists():
        return DoctorFinding(
            'content-rekey-integrity', 'SKIP',
            'no memory store on disk -- nothing to check',
        )
    backend = store._backend
    try:
        journal_path = getattr(backend, 'rekey_journal_path', None)
        journal_present = journal_path is not None and journal_path.exists()
    except Exception as exc:  # noqa: BLE001 -- read error -> WARN, never crash.
        return DoctorFinding(
            'content-rekey-integrity', 'WARN',
            f'could not check the memory store for a recovery journal '
            f'({type(exc).__name__}: {exc}); re-run after the store is readable',
        )

    if journal_present:
        return DoctorFinding(
            'content-rekey-integrity', 'ACTIVATION',
            'a content-rekey crash-recovery journal is present '
            f'({journal_path.name}) -- a migration was interrupted mid-write. '
            'Re-run `daecore migrate content-rekey --apply` (it replays the '
            'recovery journal); restore the pre-apply backup only if the replay '
            'fails.',
        )
    return DoctorFinding(
        'content-rekey-integrity', 'OK',
        'no interrupted content-rekey (no recovery journal present)',
    )


def _check_setup_template_drift(project_root: Path) -> DoctorFinding:
    """WARN when installed host files differ from the current templates.

    Uses the same plan engine and host-resolution logic as
    ``daecore setup --check`` so the two surfaces agree: all hosts with a
    positive detection signal or existing artifacts are in scope, and the
    same stale-action set (CREATE, STALE_REFRESH, MERGE_SECTION,
    MERGE_KEYS, CUSTOMIZED) determines drift. Keeping both surfaces in
    sync prevents a class of silent failures where ``daecore doctor``
    reports clean while ``setup --check`` would flag stale Claude hooks or
    Codex config blocks.

    Advisory-only (no --fix) because ``--refresh-templates`` may prompt
    for CUSTOMIZED files and is safer driven interactively.
    """
    # Lazy imports avoid a circular dependency at module load time
    # (doctor -> setup is a layering inversion that is safe when deferred).
    try:
        from daecore.setup.config import load_setup_config
        from daecore.setup.detection import detect_all
        from daecore.setup.plan import build_plan
        from daecore.setup.render import build_render_params
        from daecore.setup.cli import HOST_NAMES
        from daecore.setup.merge import MergeAction
        from daecore import _version
    except Exception as exc:  # noqa: BLE001 -- import failure -> SKIP, not crash
        return DoctorFinding(
            'setup-template-drift', 'SKIP',
            f'setup layer not importable ({type(exc).__name__}: {exc}); skipping drift check',
        )

    _STALE_ACTIONS = frozenset({
        MergeAction.CREATE,
        MergeAction.STALE_REFRESH,
        MergeAction.MERGE_SECTION,
        MergeAction.MERGE_KEYS,
        MergeAction.CUSTOMIZED,
    })

    try:
        setup_config = load_setup_config(None)
        signals = detect_all(project_root)
        # Mirror the host-resolution used by ``setup --check``: include every
        # host that has a positive detection signal or existing artifacts so
        # doctor and setup --check agree on what is in scope.
        enabled: dict[str, bool] = {h: signals[h].detected for h in HOST_NAMES}
        # Mirror the bake rule: only a real, existing daecore.toml is baked
        # into the rendered config; a convention-only workspace has none, and an
        # empty value is tolerated by templates + loader. This keeps the drift
        # render consistent with what `setup` actually writes.
        _toml = (project_root / 'daecore.toml').resolve()
        render_params = build_render_params(
            daecore_version=_version.__version__,
            daemon_port=setup_config.daemon_port,
            daemon_bind_host=setup_config.daemon_bind_host,
            config_path=str(_toml) if _toml.exists() else '',
        )
        plans = build_plan(
            signals=signals,
            enabled_hosts=enabled,
            setup_config=setup_config,
            render_params=render_params,
            project_root=project_root,
            agents_md_strategy='prefer-plural',
        )
    except Exception as exc:  # noqa: BLE001 -- plan error -> WARN, not crash
        return DoctorFinding(
            'setup-template-drift', 'WARN',
            f'could not compute setup plan ({type(exc).__name__}: {exc}); '
            'run `daecore setup --check` manually to verify template state',
        )

    stale: list[str] = []
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action not in _STALE_ACTIONS:
                continue
            # Claude Code owns and continuously rewrites ~/.claude.json (it holds the
            # user-scope MCP entry). Its re-serialization re-drifts the daecore region's
            # content hash even when the entry is present and correct, so a CUSTOMIZED
            # (hash-only) drift there is cosmetic and never clears — skip it. A missing
            # or template-version-stale entry (CREATE / MERGE_KEYS / STALE_REFRESH) is
            # still real and surfaces normally.
            if (
                host_plan.host == 'claude'
                and item.target_path.name == '.claude.json'
                and action == MergeAction.CUSTOMIZED
            ):
                continue
            # Record the host + a short path so the operator knows
            # which file needs attention without a wall of text.
            try:
                rel = item.target_path.relative_to(Path.home())
                label = f'~/{rel}'
            except ValueError:
                try:
                    label = str(item.target_path.relative_to(Path.cwd()))
                except ValueError:
                    label = str(item.target_path)
            stale.append(f'[{host_plan.host}] {label}')

    if not stale:
        return DoctorFinding(
            'setup-template-drift', 'OK',
            'all installed host templates are current',
        )

    sample = ', '.join(stale[:5])
    suffix = f' (+{len(stale) - 5} more)' if len(stale) > 5 else ''
    return DoctorFinding(
        'setup-template-drift', 'WARN',
        f'{len(stale)} host file(s) differ from the current templates: '
        f'{sample}{suffix}. '
        'Run `daecore setup --refresh-templates` to update.',
    )


# Ordered registry. Each entry pairs (name, callable, arg_kind). The
# arg_kind tells :func:`run_all_checks` how to invoke the callable; the
# order is preserved in the rendered report so output stays stable across
# releases.
CHECK_REGISTRY: tuple[tuple[str, Callable, str], ...] = (
    ('python', _check_python, ARG_NONE),
    ('runtime-install', _check_runtime_install_isolation, ARG_NONE),
    ('sqlite-vec', _check_sqlite_vec, ARG_NONE),
    ('runtime-current', _check_runtime_current, ARG_NONE),
    ('fs-virtualization', _check_fs_virtualization, ARG_NONE),
    ('daemon-pidfile', _check_daemon_pidfile, ARG_NONE),
    ('daemon-health', _check_daemon_http_health, ARG_NONE),
    ('mcp-json-paths', _check_mcp_json_paths, ARG_PROJECT_ROOT),
    ('mcp-json-template-hash', _check_mcp_json_template_hash, ARG_PROJECT_ROOT),
    ('codex-cli-config-home', _check_codex_cli_config_home, ARG_PROJECT_ROOT),
    ('config', _check_config, ARG_CONFIG),
    ('env-shadow', _check_env_shadow, ARG_CONFIG),
    ('embedder', _check_embedder_cache, ARG_CONFIG),
    ('reranker', _check_reranker_cache, ARG_CONFIG),
    ('classifier', _check_classifier_cache, ARG_CONFIG),
    ('admission-prototypes', _check_admission_prototypes, ARG_CONFIG),
    ('gpu', _check_gpu, ARG_NONE),
    ('index', _check_index, ARG_CONFIG),
    ('schema', _check_schema, ARG_CONFIG),
    ('embed-geometry', _check_embed_geometry, ARG_CONFIG),
    ('source-quality', _check_source_quality, ARG_CONFIG),
    ('live-reindex', _check_live_reindex, ARG_CONFIG),
    ('source-globs', _check_overlapping_sources, ARG_CONFIG),
    ('discovery-cascade-notice', _check_discovery_cascade_notice, ARG_CONFIG),
    ('ingest-perf', _check_ingest_perf, ARG_CONFIG),
    ('sample-query', _check_sample_query, ARG_CONFIG),
    ('memory-store', _check_memory_store_from_stats, ARG_MEMORY_STATS),
    ('setup-split-scope', _check_setup_split_scope, ARG_PROJECT_ROOT),
    ('setup-sentinel-orphans', _check_setup_sentinel_orphans, ARG_PROJECT_ROOT),
    ('setup-ledger-writer', _check_setup_ledger_writer, ARG_NONE),
    ('setup-schema-version', _check_setup_schema_version, ARG_CONFIG),
    ('bi_temporal_skew_detected', _check_bi_temporal_skew, ARG_CONFIG),
    ('daecore-on-path', _check_daecore_on_path, ARG_NONE),
    ('event-log-errors', _check_event_log_errors, ARG_NONE),
    ('scope-default', _check_scope_default, ARG_CONFIG),
    ('cwd-workspace-absorbed', _check_cwd_workspace_absorbed, ARG_CONFIG),
    ('scanner-flagged', _check_scanner_flagged, ARG_NONE),
    ('env-vars', _check_unknown_env_vars, ARG_NONE),
    ('mcp-rate-limit', _check_mcp_rate_limit_anomaly, ARG_NONE),
    # Encrypted Canonical Storage — surface F-encstore-* failure modes.
    # Slotted before read-audit-rate so the order pin in
    # test_doctor_checks_registry.py keeps holding.
    ('keychain-unreachable-at-startup', _check_keychain_unreachable_at_startup, ARG_NONE),
    ('project-key-decrypt-fail', _check_project_key_decrypt_fail, ARG_CONFIG),
    ('page-checksum-mismatch', _check_page_checksum_mismatch, ARG_NONE),
    ('tpm-unavailable-after-opt-in', _check_tpm_unavailable_after_opt_in, ARG_NONE),
    ('machine-derived-tier-refused', _check_machine_derived_tier_refused, ARG_NONE),
    ('migration-verify-fail', _check_migration_verify_fail, ARG_NONE),
    ('salience-fire-unverified', _check_salience_fire_unverified, ARG_CONFIG),
    # ACTIVATION-tier checks: surface applicable-but-inactive features loud.
    # Slotted before read-audit-rate so the registry order pin (read-audit-rate
    # stays last) keeps holding.
    ('salience-relay', _check_salience_relay, ARG_CONFIG),
    ('reconciler-readback', _check_reconciler_readback, ARG_CONFIG),
    ('content-rekey-pending', _check_content_rekey_pending, ARG_CONFIG),
    ('content-rekey-integrity', _check_content_rekey_integrity, ARG_CONFIG),
    # Slotted before read-audit-rate so the registry order pin keeps holding.
    ('setup-template-drift', _check_setup_template_drift, ARG_PROJECT_ROOT),
    ('read-audit-rate', _check_read_audit_rate, ARG_NONE),
)


def find_check(name: str) -> Callable | None:
    """Return the check callable registered under ``name``, or ``None``.

    Used by ``daecore doctor --fix`` per-check retry paths and by tests
    that want to invoke a single check without walking the whole
    registry.
    """
    for registered_name, fn, _arg_kind in CHECK_REGISTRY:
        if registered_name == name:
            return fn
    return None


# Checks whose body does perceptible-duration blocking work — a localhost
# socket/HTTP probe (daemon-pidfile / daemon-health), a `codex mcp list`
# subprocess (codex-cli-config-home), or a full open-and-integrity-check of
# every encrypted store (page-checksum-mismatch). When ``run_all_checks`` is
# asked for progress these get a live ``term.task`` spinner so a slow probe
# never reads as a hang; the per-check OK/WARN/FAIL row is still rendered
# afterwards by the caller. Sub-perceptible disk-read checks stay plain.
_SLOW_CHECK_SPINNERS: dict[str, str] = {
    'daemon-pidfile': 'probing daemon pidfile',
    'daemon-health': 'probing daemon /health',
    'codex-cli-config-home': 'checking codex MCP config',
    'page-checksum-mismatch': 'verifying encrypted-store integrity',
}


def run_all_checks(
    config, project_root: Path, *, progress: bool = False,
) -> tuple[list[DoctorFinding], dict]:
    """Run every check in :data:`CHECK_REGISTRY` and gather memory stats.

    Returns ``(checks, memory_stats)``. ``memory_stats`` is computed once
    here so callers (renderer, ``--fix`` dispatcher) reuse the same
    snapshot. The ``memory-store`` row in ``checks`` is built from this
    snapshot rather than calling the store a second time.

    Dispatch is driven by each registry entry's ``arg_kind`` so adding a
    new check is a single-line registry edit; no parallel update to a
    name-keyed if-else block.

    ``progress`` (set by the human-rendered ``daecore doctor`` path, never
    by ``--json``) shows a live :func:`daecore.term.task` spinner while the
    memory-store read and each network/subprocess/integrity probe runs —
    those are the only perceptible-duration steps, and without a spinner
    the whole batch runs silently before the first result row prints. term
    auto-degrades off a TTY, so captured/piped output stays clean; control
    flow and the returned findings are identical with or without it.
    """
    memory_stats = _run_with_optional_spinner(
        'reading memory store', progress, _memory_stats, config,
    )

    checks: list[DoctorFinding] = []
    for name, fn, arg_kind in CHECK_REGISTRY:
        spinner_label = _SLOW_CHECK_SPINNERS.get(name) if progress else None
        if arg_kind == ARG_NONE:
            checks.append(_safe_run_check_maybe_spin(spinner_label, fn))
        elif arg_kind == ARG_CONFIG:
            checks.append(_safe_run_check_maybe_spin(spinner_label, fn, config))
        elif arg_kind == ARG_PROJECT_ROOT:
            checks.append(_safe_run_check_maybe_spin(spinner_label, fn, project_root))
        elif arg_kind == ARG_MEMORY_STATS:
            # Reuse the precomputed snapshot rather than re-reading the store.
            checks.append(fn(memory_stats))
        else:
            raise ValueError(
                f"check {name!r} has unknown arg_kind {arg_kind!r}; "
                f"expected one of {sorted(_VALID_ARG_KINDS)}"
            )

    return checks, memory_stats


def _run_with_optional_spinner(label: str, progress: bool, fn, *args):
    """Run ``fn(*args)`` under a ``term.task`` spinner when ``progress`` is set.

    The spinner is purely cosmetic — the result and any raised exception
    propagate unchanged. Used for the memory-store read, which is not a
    registry check (so it never produces its own term.step row).
    """
    if not progress:
        return fn(*args)
    with term.task(label, stream=sys.stdout):
        return fn(*args)


def _safe_run_check_maybe_spin(spinner_label: str | None, check_fn, *args) -> DoctorFinding:
    """:func:`safe_run_check`, optionally under a ``term.task`` spinner.

    ``spinner_label`` is ``None`` for sub-perceptible checks (run plain) and
    a short progress label for the slow network/subprocess/integrity probes.
    The spinner resolves to a neutral ``✓``/``✗`` *progress* line; the
    diagnostic OK/WARN/FAIL row for the check is still rendered separately by
    the caller. ``safe_run_check`` already converts a raising check into a
    FAIL finding, so the spinner only sees an exception on a genuine
    interpreter-level failure — in which case ``✗`` is the right indicator.
    """
    if spinner_label is None:
        return safe_run_check(check_fn, *args)
    with term.task(spinner_label, stream=sys.stdout):
        return safe_run_check(check_fn, *args)


def run_fix(
    *,
    checks: list[DoctorFinding],
    memory_stats: dict,
    config,
    project_root: Path,
    yes: bool,
    dry_run: bool,
    emit_json: bool,
) -> int:
    """Drive the safety-tier remediation pass over ``checks``.

    Returns 0 when every fixable finding is resolved (or there were no
    fixable findings); 1 when at least one remediation failed or
    required a prompt the operator didn't pass with --yes.
    """
    from daecore.doctor.remediation import (
        RemediationContext,
        RemediationOutcome,
        classify,
        dispatch,
    )

    ctx = RemediationContext(
        project_root=project_root,
        yes=yes,
        dry_run=dry_run,
        config=config,
    )

    fix_rows: list[dict] = []
    any_unresolved = False
    for finding in checks:
        name = finding.name
        status = finding.status
        if status == 'OK':
            fix_rows.append({
                'name': name,
                'status': status,
                'tier': 'auto',
                'remediation': 'noop',
                'detail': '',
            })
            continue
        entry = classify(name)
        outcome: RemediationOutcome = dispatch(name, status, ctx=ctx)
        if outcome.status in ('error', 'prompt-required', 'skipped'):
            any_unresolved = True
        fix_rows.append({
            'name': name,
            'status': status,
            'tier': entry.tier.value,
            'remediation': outcome.status,
            'detail': outcome.detail,
        })

    if emit_json:
        print(json.dumps({
            'mode': 'fix',
            'dry_run': dry_run,
            'rows': fix_rows,
            'unresolved': any_unresolved,
        }, indent=2))
        return 1 if any_unresolved else 0

    # The step glyph reflects the REMEDIATION outcome, not the finding status:
    # a WARN that got fixed is a ✓, an OK left untouched is a ✓, an error or a
    # prompt the operator didn't pass with --yes is a ✗, a deferred/sidecar
    # remediation is a ‒. term has no 'warn' status, so unresolvable-by-design
    # rows ('skipped'/'sidecar') use 'skip'.
    _remediation_status = {
        'fixed': 'ok',
        'noop': 'ok',
        'error': 'fail',
        'prompt-required': 'fail',
        'skipped': 'skip',
        'sidecar': 'skip',
    }
    term.header('daecore doctor', 'fix (dry-run)' if dry_run else 'fix', stream=sys.stdout)
    for row in fix_rows:
        # Detail keeps the remediation + tier text the operator (and tests)
        # rely on: "(auto) fixed", "(prompt) prompt-required", etc., plus any
        # remediation note appended after a separator.
        detail = f"({row['tier']}) {row['remediation']}"
        if row['detail']:
            detail += f" — {row['detail']}"
        term.step(
            _remediation_status.get(row['remediation'], 'info'),
            row['name'],
            detail=detail,
            stream=sys.stdout,
        )
    if any_unresolved:
        term.summary(
            'some findings need operator action; re-run with --yes for '
            'PROMPT-tier items, or address UNFIXABLE rows manually',
            ok=False,
            stream=sys.stdout,
        )
        return 1
    term.summary('all fixable findings resolved', stream=sys.stdout)
    return 0
