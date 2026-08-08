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
  - :data:`CHECK_REGISTRY` — ordered ``(name, callable, arg_kind)`` triples.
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
import sys

# Kept as a package attribute: tests pin the clock via
# `monkeypatch.setattr(checks.time, 'time', ...)`.
import time  # noqa: F401
from collections.abc import Callable, Sequence
from pathlib import Path

from daecore import term

# Kept as package attributes even though nothing in this module calls them:
# moved check bodies resolve these collaborators through `checks.<name>` at
# call time, and tests patch them there (`checks.home`,
# `checks.runtime_fingerprint`, `checks.probe_path_safety`,
# `checks.read_virtualization_ack`).
from daecore.daemon.identity import runtime_fingerprint  # noqa: F401
from daecore.doctor.checks._common import (  # noqa: F401
    _EVENT_HISTORY_ACTIONABLE_WINDOW,
    _VALID_ARG_KINDS,
    ARG_CONFIG,
    ARG_CONFIG_PROJECT_ROOT,
    ARG_MEMORY_STATS,
    ARG_NONE,
    ARG_PROJECT_ROOT,
    WorkspaceTarget,
    _is_current_actionable_event,
    _parse_event_datetime,
    _path_mtime_utc,
)
from daecore.doctor.checks.convergence import (  # noqa: F401
    _check_corpus_classifier_stamps,
    _check_pending_migrations,
    _check_seed_drift,
    _check_uninstall_recovery,
    _check_update_available,
)
from daecore.doctor.checks.daemon_health import (  # noqa: F401
    _check_daemon_http_health,
    _check_daemon_pidfile,
    _host_align_marker_fresh,
)
from daecore.doctor.checks.encryption import (  # noqa: F401
    _check_keychain_unreachable_at_startup,
    _check_machine_derived_tier_refused,
    _check_page_checksum_mismatch,
    _check_plaintext_at_rest,
    _check_project_key_decrypt_fail,
    _check_projection_outbox_lag,
    _check_tpm_unavailable_after_opt_in,
)
from daecore.doctor.checks.event_log import (  # noqa: F401
    _check_event_log_errors,
    _check_mcp_rate_limit_anomaly,
    _event_log_errors,
    _is_error_row,
    _unresolved_latching,
    _unresolved_transient,
)
from daecore.doctor.checks.generations import (  # noqa: F401
    _check_generation_artifacts,
    _check_generation_integrity,
    _check_generation_pointer,
    _check_generation_publication,
)
from daecore.doctor.checks.index import (  # noqa: F401
    _INGEST_PERF_WARN_FACTOR,
    _check_config,
    _check_discovery_cascade_notice,
    _check_embed_geometry,
    _check_env_shadow,
    _check_index,
    _check_ingest_perf,
    _check_ingestion_report,
    _check_overlapping_sources,
    _check_residency_decision,
    _check_residency_skip,
    _check_sample_query,
    _check_schema,
    _check_source_quality,
)
from daecore.doctor.checks.live_reindex import (  # noqa: F401
    _check_live_reindex,
    _check_live_reindex_watcher,
)
from daecore.doctor.checks.maintenance import _check_maintenance_fence  # noqa: F401
from daecore.doctor.checks.mcp_surface import (  # noqa: F401
    _check_codex_cli_config_home,
    _check_mcp_json_paths,
    _check_mcp_json_template_hash,
    _codex_config_mentions_daecore,
    _codex_config_transport_finding,
    _run_codex_mcp_list,
)
from daecore.doctor.checks.memory_store import (  # noqa: F401
    _check_memory_store,
    _check_memory_store_from_stats,
    _counter_field,
    _format_count_map,
    _memory_stats,
    _populate_memory_stats,
    _virtual_table_summary,
)
from daecore.doctor.checks.models import (  # noqa: F401
    _check_admission_prototypes,
    _check_classifier_cache,
    _check_embedder_cache,
    _check_reranker_cache,
    _model_cache_candidates,
)
from daecore.doctor.checks.runtime import (  # noqa: F401
    _check_fs_virtualization,
    _check_gpu,
    _check_python,
    _check_runtime_current,
    _check_runtime_install_isolation,
    _check_scanner_flagged,
    _check_sqlite_vec,
    _check_unknown_env_vars,
)
from daecore.doctor.checks.salience import (  # noqa: F401
    _check_reconciler_readback,
    _check_salience_fire_unverified,
    _check_salience_relay,
    _configured_claude_hosts,
    _salience_relay_installed,
)
from daecore.doctor.checks.scope import (  # noqa: F401
    _check_read_audit_rate,
    _check_workspace_registry,
)
from daecore.doctor.checks.setup_drift import (  # noqa: F401
    _check_bi_temporal_skew,
    _check_daecore_on_path,
    _check_setup_context_binding,
    _check_setup_schema_version,
    _check_setup_sentinel_orphans,
    _check_setup_split_scope,
    _check_setup_template_drift,
    _ecs_schema_version_probe,
    _persisted_windows_path_entries,
    _shim_predates_redirect_entry,
    _windows_path_remediation,
)
from daecore.doctor.signals import DoctorFinding

# Kept as package attributes for the same reason as the collaborators above:
# `_check_gpu` resolves these through `checks.<name>` and tests patch
# `checks.detect_accelerator_status`.
from daecore.inference.accelerator import (  # noqa: F401
    accelerator_notice,
    choose_runtime_install,
    detect_accelerator_status,
    format_runtime_install_hint,
)
from daecore.paths import home  # noqa: F401
from daecore.setup.fs_probe import read_virtualization_ack  # noqa: F401
from daecore.storage.fs_safety import probe_path_safety  # noqa: F401

try:
    import watchdog as _watchdog  # noqa: F401
    _WATCHDOG_AVAILABLE = True
except ImportError:
    _WATCHDOG_AVAILABLE = False


# Every ``_check_*`` function is defined in one of the domain submodules
# above and re-exported here so ``daecore.doctor.checks`` stays the single
# import surface. Introspection over this module (``inspect.getmembers``
# filtering by ``obj.__module__ == checks.__name__``) expects each function
# to read as defined here rather than in its actual submodule, so their
# ``__module__`` is stamped accordingly.
for _n in (
    '_check_admission_prototypes',
    '_check_bi_temporal_skew',
    '_check_classifier_cache',
    '_check_config',
    '_check_plaintext_at_rest',
    '_check_projection_outbox_lag',
    '_check_workspace_registry',
    '_check_discovery_cascade_notice',
    '_check_embed_geometry',
    '_check_embedder_cache',
    '_check_env_shadow',
    '_check_generation_artifacts',
    '_check_generation_integrity',
    '_check_generation_pointer',
    '_check_generation_publication',
    '_check_index',
    '_check_ingestion_report',
    '_check_ingest_perf',
    '_check_keychain_unreachable_at_startup',
    '_check_machine_derived_tier_refused',
    '_check_live_reindex_watcher',
    '_check_maintenance_fence',
    '_check_mcp_json_paths',
    '_check_mcp_json_template_hash',
    '_check_memory_store',
    '_check_memory_store_from_stats',
    '_check_overlapping_sources',
    '_check_page_checksum_mismatch',
    '_check_project_key_decrypt_fail',
    '_check_python',
    '_check_read_audit_rate',
    '_check_reconciler_readback',
    '_check_residency_decision',
    '_check_residency_skip',
    '_check_reranker_cache',
    '_check_runtime_current',
    '_check_runtime_install_isolation',
    '_check_salience_fire_unverified',
    '_check_salience_relay',
    '_check_sample_query',
    '_check_scanner_flagged',
    '_check_schema',
    '_check_setup_schema_version',
    '_check_setup_context_binding',
    '_check_setup_sentinel_orphans',
    '_check_setup_split_scope',
    '_check_setup_template_drift',
    '_check_source_quality',
    '_check_sqlite_vec',
    '_check_tpm_unavailable_after_opt_in',
    '_check_unknown_env_vars',
    '_configured_claude_hosts',
    '_counter_field',
    '_ecs_schema_version_probe',
    '_format_count_map',
    '_is_current_actionable_event',
    '_memory_stats',
    '_model_cache_candidates',
    '_parse_event_datetime',
    '_path_mtime_utc',
    '_salience_relay_installed',
    '_populate_memory_stats',
    '_virtual_table_summary',
    '_check_codex_cli_config_home',
    '_check_corpus_classifier_stamps',
    '_check_daecore_on_path',
    '_check_daemon_http_health',
    '_check_daemon_pidfile',
    '_check_event_log_errors',
    '_check_fs_virtualization',
    '_check_gpu',
    '_check_live_reindex',
    '_check_mcp_rate_limit_anomaly',
    '_check_pending_migrations',
    '_check_seed_drift',
    '_check_uninstall_recovery',
    '_check_update_available',
    '_codex_config_mentions_daecore',
    '_codex_config_transport_finding',
    '_event_log_errors',
    '_host_align_marker_fresh',
    '_is_error_row',
    '_persisted_windows_path_entries',
    '_run_codex_mcp_list',
    '_shim_predates_redirect_entry',
    '_unresolved_latching',
    '_unresolved_transient',
    '_windows_path_remediation',
):
    globals()[_n].__module__ = __name__
del _n
# --- END __module__ compat fixup ---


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
    if finding.detail is not None:
        row['detail'] = finding.detail
    if finding.workspace is not None:
        row['workspace'] = finding.workspace
    if finding.workspace_id is not None:
        # Additive: `workspace` is a display name and can repeat across rows,
        # so a machine consumer needs the id to attribute a finding to exactly
        # one workspace.
        row['workspace_id'] = finding.workspace_id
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
    from daecore.storage.fs_safety import StoreFsUnsafeError

    try:
        return check_fn(*args)
    except StoreFsUnsafeError as exc:
        return DoctorFinding(
            name=name,
            status='SKIP',
            message=(
                f'store filesystem refused this active probe: {exc}; '
                'see the fs-virtualization finding'
            ),
        )
    except Exception as exc:  # noqa: BLE001 — broad by design
        return DoctorFinding(
            name=name,
            status='FAIL',
            message=f'check crashed: {type(exc).__name__}: {exc}',
        )


# === Registry + orchestrator ===


# Ordered registry. Each entry pairs (name, callable, arg_kind). The
# arg_kind tells :func:`run_all_checks` how to invoke the callable; the
# order is preserved in the rendered report so output stays stable across
# releases.
CHECK_REGISTRY: tuple[tuple[str, Callable, str], ...] = (
    ('python', _check_python, ARG_NONE),
    ('runtime-install', _check_runtime_install_isolation, ARG_NONE),
    ('sqlite-vec', _check_sqlite_vec, ARG_NONE),
    ('uninstall-recovery', _check_uninstall_recovery, ARG_NONE),
    ('runtime-current', _check_runtime_current, ARG_NONE),
    ('maintenance-fence', _check_maintenance_fence, ARG_NONE),
    ('live-reindex-watcher', _check_live_reindex_watcher, ARG_CONFIG),
    ('fs-virtualization', _check_fs_virtualization, ARG_CONFIG),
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
    # Generational index health — which generation is served, what residue is
    # reclaimable around it, whether it verifies, and whether its publication
    # completed. Grouped with `index` because they share the same snapshot.
    ('generation-pointer', _check_generation_pointer, ARG_CONFIG),
    ('generation-artifacts', _check_generation_artifacts, ARG_CONFIG),
    ('generation-integrity', _check_generation_integrity, ARG_CONFIG),
    ('generation-publication', _check_generation_publication, ARG_CONFIG),
    ('schema', _check_schema, ARG_CONFIG),
    ('ingestion-report', _check_ingestion_report, ARG_CONFIG),
    ('embed-geometry', _check_embed_geometry, ARG_CONFIG),
    ('source-quality', _check_source_quality, ARG_CONFIG),
    ('live-reindex', _check_live_reindex, ARG_CONFIG),
    ('source-globs', _check_overlapping_sources, ARG_CONFIG),
    ('discovery-cascade-notice', _check_discovery_cascade_notice, ARG_CONFIG),
    ('ingest-perf', _check_ingest_perf, ARG_CONFIG),
    ('residency-decision', _check_residency_decision, ARG_CONFIG),
    ('residency-skip', _check_residency_skip, ARG_CONFIG),
    ('sample-query', _check_sample_query, ARG_CONFIG),
    ('memory-store', _check_memory_store_from_stats, ARG_MEMORY_STATS),
    ('setup-split-scope', _check_setup_split_scope, ARG_PROJECT_ROOT),
    ('setup-sentinel-orphans', _check_setup_sentinel_orphans, ARG_PROJECT_ROOT),
    ('setup-context-binding', _check_setup_context_binding, ARG_PROJECT_ROOT),
    ('setup-schema-version', _check_setup_schema_version, ARG_CONFIG),
    ('bi_temporal_skew_detected', _check_bi_temporal_skew, ARG_CONFIG),
    ('daecore-on-path', _check_daecore_on_path, ARG_NONE),
    ('event-log-errors', _check_event_log_errors, ARG_NONE),
    ('workspace-registry', _check_workspace_registry, ARG_CONFIG),
    ('scanner-flagged', _check_scanner_flagged, ARG_NONE),
    ('env-vars', _check_unknown_env_vars, ARG_NONE),
    ('mcp-rate-limit', _check_mcp_rate_limit_anomaly, ARG_NONE),
    # Encrypted Canonical Storage — surface F-encstore-* failure modes.
    # Slotted before read-audit-rate so the order pin in
    # test_doctor_checks_registry.py keeps holding.
    ('keychain-unreachable-at-startup', _check_keychain_unreachable_at_startup, ARG_CONFIG),
    ('project-key-decrypt-fail', _check_project_key_decrypt_fail, ARG_CONFIG),
    ('page-checksum-mismatch', _check_page_checksum_mismatch, ARG_NONE),
    ('tpm-unavailable-after-opt-in', _check_tpm_unavailable_after_opt_in, ARG_NONE),
    ('machine-derived-tier-refused', _check_machine_derived_tier_refused, ARG_CONFIG),
    ('salience-fire-unverified', _check_salience_fire_unverified, ARG_CONFIG),
    # ACTIVATION-tier checks: surface applicable-but-inactive features loud.
    # Slotted before read-audit-rate so the registry order pin (read-audit-rate
    # stays last) keeps holding.
    ('salience-relay', _check_salience_relay, ARG_CONFIG_PROJECT_ROOT),
    ('reconciler-readback', _check_reconciler_readback, ARG_CONFIG),
    ('plaintext-at-rest', _check_plaintext_at_rest, ARG_CONFIG),
    ('projection-outbox-lag', _check_projection_outbox_lag, ARG_CONFIG),
    # Slotted before read-audit-rate so the registry order pin keeps holding.
    ('setup-template-drift', _check_setup_template_drift, ARG_PROJECT_ROOT),
    ('update-available', _check_update_available, ARG_CONFIG),
    ('seed-drift', _check_seed_drift, ARG_NONE),
    ('pending-migrations', _check_pending_migrations, ARG_CONFIG),
    # Slotted before read-audit-rate so the registry order pin keeps holding.
    ('corpus-classifier-stamps', _check_corpus_classifier_stamps, ARG_CONFIG),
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
# asked for progress these run inside one live phase group so a slow probe
# never reads as a hang; the per-check OK/WARN/FAIL row is still rendered
# afterwards by the caller. Sub-perceptible disk-read checks stay plain.
_SLOW_CHECK_SPINNERS: dict[str, str] = {
    'daemon-pidfile': 'probing daemon pidfile',
    'daemon-health': 'probing daemon /health',
    'codex-cli-config-home': 'checking codex MCP config',
    'page-checksum-mismatch': 'verifying encrypted-store integrity',
    'setup-template-drift': 'checking installed host templates',
    'update-available': 'checking for a newer release',
}


class _IndexSnapshotConfig:
    """Read-only config view whose index path is one pinned generation."""

    def __init__(
        self,
        config,
        *,
        index_base: Path,
        index_path: Path,
        generation: int | None,
        snapshot,
    ):
        self._config = config
        self._doctor_index_pinned = True
        self._doctor_index_base = index_base
        self._doctor_index_generation = generation
        self._doctor_index_snapshot = snapshot
        self.index_path = index_path

    def __getattr__(self, name):
        return getattr(self._config, name)


def run_all_checks(
    config, targets: Sequence[WorkspaceTarget], *, progress: bool = False,
) -> tuple[list[DoctorFinding], dict]:
    """Run every check in :data:`CHECK_REGISTRY` and gather memory stats.

    Returns ``(checks, memory_stats)``. ``memory_stats`` is computed once
    here so callers (renderer, ``--fix`` dispatcher) reuse the same
    snapshot. The ``memory-store`` row in ``checks`` is built from this
    snapshot rather than calling the store a second time.

    ``targets`` carries the workspace roots the workspace-scoped checks run
    against — one per registered workspace in the default global run, or a
    single unlabeled root under ``--project-root`` / an empty registry.
    Install-global checks run exactly once regardless; workspace-scoped
    checks (``ARG_PROJECT_ROOT`` / ``ARG_CONFIG_PROJECT_ROOT``) run once per
    target with the target's label stamped onto each finding, so the verdict
    never depends on the process working directory.

    Dispatch is driven by each registry entry's ``arg_kind`` so adding a
    new check is a single-line registry edit; no parallel update to a
    name-keyed if-else block.

    ``progress`` (set by the human-rendered ``daecore doctor`` path, never
    by ``--json``) runs the memory-store read and each network/subprocess/
    integrity probe inside ONE live phase group: on a capable terminal a
    single line morphs through the slow probes and settles nothing, while
    captured/piped streams keep the announce/settle record so logs still
    show what ran. Control flow and the returned findings are identical
    with or without it.
    """
    import contextlib
    import dataclasses

    if not targets:
        raise ValueError('run_all_checks requires at least one workspace target')

    index_config = config
    index_base: Path | None = None
    index_snapshot_token = None
    index_snapshot_error: str | None = None
    from daecore.storage import index_generations as gens

    try:
        index_base = Path(config.index_path)
        snapshot = gens.capture_generation_snapshot(index_base)
        index_snapshot_token = snapshot.token
        index_config = _IndexSnapshotConfig(
            config,
            index_base=index_base,
            index_path=snapshot.path,
            generation=snapshot.generation,
            snapshot=snapshot,
        )
    except gens.GenerationSnapshotChangedError:
        index_snapshot_error = 'active index changed repeatedly during doctor snapshot'
    except Exception:  # noqa: BLE001 — the registered index checks report it.
        pass

    def _stamped(finding: DoctorFinding, target: WorkspaceTarget) -> DoctorFinding:
        if target.label is None:
            return finding
        # The label renders; the id routes. Stamping both keeps `--fix` from
        # ever having to infer a root from presentation text.
        return dataclasses.replace(
            finding, workspace=target.label, workspace_id=target.workspace_id,
        )

    with (term.phases(stream=sys.stdout) if progress
          else contextlib.nullcontext()) as ph:
        def _probe(label: str | None):
            """The probe's live phase, or a no-op scope for fast/quiet checks."""
            if ph is None or label is None:
                return contextlib.nullcontext()
            return ph.phase(label)

        with _probe('reading memory store'):
            memory_stats = _memory_stats(config)

        ws_configs: dict = {}

        def _workspace_config(target: WorkspaceTarget):
            """The target root's OWN resolved config, cached per root.

            A per-workspace check runs under the config that governs THAT
            workspace — never the invocation directory's ``daecore.toml``,
            which would silently apply one repo's settings to every other. A
            root whose config fails to parse yields a FAIL finding for that
            workspace instead of aborting the global report.
            """
            cached = ws_configs.get(target.root)
            if cached is None:
                from daecore.config import load_config
                try:
                    cached = (load_config(None, repo_root=target.root), None)
                except Exception as exc:  # noqa: BLE001 — surfaced as the finding
                    cached = (None, DoctorFinding(
                        name='config',
                        status='FAIL',
                        message=f'workspace config failed to load: {exc}',
                    ))
                ws_configs[target.root] = cached
            return cached

        checks: list[DoctorFinding] = []
        for name, fn, arg_kind in CHECK_REGISTRY:
            label = _SLOW_CHECK_SPINNERS.get(name) if progress else None
            with _probe(label):
                if arg_kind == ARG_NONE:
                    checks.append(safe_run_check(fn))
                elif arg_kind == ARG_CONFIG:
                    # Every config-scoped check observes the same serving
                    # generation. The proxy changes only index_path; checks
                    # that need the logical base use _doctor_index_base.
                    checks.append(safe_run_check(fn, index_config))
                elif arg_kind == ARG_PROJECT_ROOT:
                    for target in targets:
                        checks.append(_stamped(safe_run_check(fn, target.root), target))
                elif arg_kind == ARG_CONFIG_PROJECT_ROOT:
                    for target in targets:
                        ws_config, ws_failure = _workspace_config(target)
                        if ws_failure is not None:
                            checks.append(_stamped(ws_failure, target))
                            continue
                        checks.append(
                            _stamped(safe_run_check(fn, ws_config, target.root), target)
                        )
                elif arg_kind == ARG_MEMORY_STATS:
                    # Reuse the precomputed snapshot rather than re-reading the store.
                    checks.append(fn(memory_stats))
                else:
                    raise ValueError(
                        f"check {name!r} has unknown arg_kind {arg_kind!r}; "
                        f"expected one of {sorted(_VALID_ARG_KINDS)}"
                    )

    if index_snapshot_error is None and index_snapshot_token is not None:
        try:
            if gens.generation_token(index_base) != index_snapshot_token:
                index_snapshot_error = 'active index changed during doctor; retry the report'
        except Exception as exc:  # noqa: BLE001 — identity loss invalidates the report.
            index_snapshot_error = (
                'active index identity became unreadable during doctor: '
                f'{type(exc).__name__}: {exc}'
            )
    if index_snapshot_error is not None:
        drift_finding = DoctorFinding('index', 'FAIL', index_snapshot_error)
        for i, finding in enumerate(checks):
            if finding.name == 'index' and finding.workspace_id is None:
                checks[i] = drift_finding
                break
        else:
            checks.append(drift_finding)

    return checks, memory_stats


_MANUAL_TRAILER = 'Requires operator action; --fix cannot resolve automatically.'


def _manual_action_summary(detail: str) -> str:
    """First sentence of an unfixable row's remediation prose.

    The full description plus the shared "--fix cannot resolve" trailer,
    repeated for every manual row, drowned the rows that actually changed
    something. The leading sentence names the converging command; the full
    prose remains in the JSON rows and the doctor findings.
    """
    text = str(detail or '').strip()
    if text.endswith(_MANUAL_TRAILER):
        text = text[: -len(_MANUAL_TRAILER)].rstrip()
    head, separator, _rest = text.partition('. ')
    return head + ('.' if separator else '')


def run_fix(
    *,
    checks: list[DoctorFinding],
    memory_stats: dict,
    config,
    targets: Sequence[WorkspaceTarget],
    yes: bool,
    dry_run: bool,
    flow=None,
) -> int:
    """Drive the safety-tier remediation pass over ``checks``.

    Returns 0 when every fixable finding is resolved (or there were no
    fixable findings); 1 when at least one remediation failed or
    required a prompt the operator didn't pass with --yes.

    A finding stamped with a workspace id is repaired against that workspace's
    registered root (the same root its check ran against); unstamped findings
    use the first target. Repairs for the same underlying plan deduplicate per
    root, never across roots.

    Routing keys on the registry's ``workspace_id``, never on the display
    label: labels come from directory basenames, so one workspace can be named
    exactly what another workspace's label renders as, and routing by text
    would silently apply a repair — including the approval-free AUTO tier — to
    the wrong repository.
    """
    from dataclasses import replace

    from daecore.cli.approval import ApprovalDecision, approve_binary
    from daecore.doctor.remediation import (
        RemediationContext,
        RemediationOutcome,
        SafetyTier,
        apply_resolved_remediation,
        resolve_remediation,
    )

    if not targets:
        raise ValueError('run_fix requires at least one workspace target')
    routed = [t for t in targets if t.workspace_id is not None]
    root_by_id = {t.workspace_id: t.root for t in routed}
    if len(root_by_id) != len(routed):
        # The registry mints unique ids, so this is unreachable from a healthy
        # registry — and precisely why it must abort rather than pick a winner:
        # a collapsed key means some repair would be applied to a root nothing
        # asked for.
        raise ValueError(
            'doctor workspace targets carry duplicate workspace ids; refusing '
            'to apply repairs that cannot be routed to exactly one root'
        )
    default_root = targets[0].root

    def _ctx_for(finding: DoctorFinding) -> RemediationContext:
        # An unstamped (install-global or single-target) finding has no id and
        # falls through to the default root; `None` is never a key above.
        return RemediationContext(
            project_root=root_by_id.get(finding.workspace_id, default_root),
            yes=yes,
            dry_run=dry_run,
            config=config,
        )

    # Resolve tier/applicability for the complete pass before applying any
    # repair. PROMPT approval then selects rows from this unchanged plan;
    # AUTO remains approval-free and INTERACTIVE/UNFIXABLE never gains an
    # apply path from --yes. Per-finding contexts carry the finding's own
    # workspace root so a multi-workspace pass plans each repair where its
    # check ran.
    resolution_cache: dict[str, object] = {}
    planned = [
        (
            finding,
            resolve_remediation(
                finding.name,
                finding.status,
                ctx=_ctx_for(finding),
                cache=resolution_cache,
            ),
        )
        for finding in checks
    ]
    if flow is not None:
        flow.stage(
            'resolved',
            'Resolved remediation plan',
            detail=f'{sum(1 for finding, _plan in planned if finding.status != "OK")} '
                   'applicable finding(s)',
        )
    prompt_approvals: dict[int, ApprovalDecision] = {}
    # SKIP is "not applicable" (blocked or wrong hardware/state) — a repair
    # for a not-applicable check has nothing to fix, so it neither prompts
    # nor applies; the check's own message names the real surface.
    prompt_count = sum(
        1
        for finding, plan in planned
        if finding.status not in ('OK', 'SKIP') and plan.entry.tier is SafetyTier.PROMPT
    )
    if flow is not None:
        flow.stage(
            'approval' if prompt_count and not dry_run else 'preflight',
            'Repair approval',
            detail=(
                'dry-run; approval not required'
                if dry_run
                else f'{prompt_count} PROMPT repair(s) via '
                     f'{"--yes" if yes else "interactive confirmation"}'
                if prompt_count
                else 'AUTO repairs require no approval; manual repairs remain manual'
            ),
        )
    for index, (finding, plan) in enumerate(planned):
        if finding.status in ('OK', 'SKIP') or plan.entry.tier is not SafetyTier.PROMPT:
            continue
        prompt_approvals[index] = approve_binary(
            prompt=f'{plan.entry.description} Apply this repair?',
            assume_yes=yes,
            dry_run=dry_run,
            stream=sys.stderr,
        )

    if flow is not None:
        actionable = [
            (finding, plan)
            for finding, plan in planned
            if finding.status not in ('OK', 'SKIP')
        ]
        auto_n = sum(
            1 for _f, plan in actionable if plan.entry.tier is SafetyTier.AUTO
        )
        approved_n = sum(1 for a in prompt_approvals.values() if a.approved)
        manual_n = len(actionable) - auto_n - sum(
            1 for _f, plan in actionable if plan.entry.tier is SafetyTier.PROMPT
        )
        flow.stage(
            'apply',
            'Previewing remediation plan' if dry_run else 'Applying remediation plan',
            detail=(
                'dry-run'
                if dry_run
                else f'{auto_n} auto · {approved_n} approved · {manual_n} manual'
            ),
        )
    fix_rows: list[dict] = []
    any_unresolved = False
    applied_outcomes: dict[str, RemediationOutcome] = {}
    for index, (finding, plan) in enumerate(planned):
        name = finding.name
        status = finding.status
        if status in ('OK', 'SKIP'):
            fix_rows.append({
                'name': name,
                'status': status,
                'tier': 'auto',
                'remediation': 'noop',
                'detail': 'not applicable' if status == 'SKIP' else '',
            })
            continue
        approval = prompt_approvals.get(index)
        if approval is not None and not approval.approved:
            outcome = RemediationOutcome(
                status='prompt-required',
                detail=(
                    f'{plan.entry.description} {approval.detail}'.strip()
                    if approval.detail
                    else f'{plan.entry.description} Repair was not approved.'
                ),
            )
        else:
            finding_ctx = _ctx_for(finding)
            row_ctx = replace(finding_ctx, yes=True) if approval is not None else finding_ctx
            if plan.execution_key and plan.execution_key in applied_outcomes:
                outcome = applied_outcomes[plan.execution_key]
            else:
                outcome = apply_resolved_remediation(plan, ctx=row_ctx)
                if plan.execution_key:
                    applied_outcomes[plan.execution_key] = outcome
        if outcome.status in ('error', 'prompt-required', 'skipped', 'sidecar'):
            any_unresolved = True
        fix_rows.append({
            'name': name,
            'status': status,
            'tier': plan.entry.tier.value,
            'remediation': outcome.status,
            'detail': outcome.detail,
        })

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
    if flow is None:
        term.header('daecore doctor', 'fix (dry-run)' if dry_run else 'fix', stream=sys.stdout)
    manual_rows: list[dict] = []
    for row in fix_rows:
        # UNFIXABLE-by-design rows collapse into one compact manual-actions
        # section below: repeating the full remediation prose plus a
        # "--fix cannot resolve automatically" trailer per row buried the
        # rows that actually changed something.
        if row['remediation'] == 'skipped' and row['tier'] == 'unfixable':
            manual_rows.append(row)
            continue
        # Detail keeps the remediation + tier text the operator (and tests)
        # rely on: "(auto) fixed", "(prompt) prompt-required", etc., plus any
        # remediation note appended after a separator.
        displayed_remediation = (
            'would fix'
            if dry_run and row['remediation'] == 'fixed'
            else row['remediation']
        )
        detail = f"({row['tier']}) {displayed_remediation}"
        if row['detail']:
            detail += f" — {row['detail']}"
        term.step(
            'info'
            if dry_run and row['remediation'] == 'fixed'
            else _remediation_status.get(row['remediation'], 'info'),
            row['name'],
            detail=detail,
            stream=sys.stdout,
        )
    if manual_rows:
        term.step(
            'skip',
            f'{len(manual_rows)} manual action(s)',
            detail='--fix cannot resolve these; run the named command',
            stream=sys.stdout,
        )
        for row in manual_rows:
            term.step(
                'skip',
                row['name'],
                detail=_manual_action_summary(row['detail']),
                stream=sys.stdout,
            )
    if any_unresolved:
        if flow is not None:
            flow.stage(
                'verify',
                'Verifying remediation preview' if dry_run else 'Verifying remediation',
                detail='unresolved findings remain',
            )
        if flow is not None:
            flow.finish(
                'failed',
                detail=(
                    'preview found actions that still require an operator'
                    if dry_run
                    else 'operator or manual action remains'
                ),
            )
        else:
            term.summary(
                'some findings need operator action; re-run with --yes for '
                'PROMPT-tier items, or address UNFIXABLE rows manually',
                ok=False,
                stream=sys.stdout,
            )
        return 1
    if flow is not None:
        flow.stage(
            'verify',
            'Verifying remediation preview' if dry_run else 'Verifying remediation',
            detail=(
                'all fixable findings have an applicable plan'
                if dry_run
                else 'all fixable findings resolved'
            ),
        )
        flow.finish(
            'ready',
            detail=(
                    'applicable repair plan verified; no changes applied'
                if dry_run
                else 'all fixable findings resolved'
            ),
        )
    else:
        term.summary('all fixable findings resolved', stream=sys.stdout)
    return 0
