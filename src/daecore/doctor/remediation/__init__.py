"""Doctor → remediation classifier for ``daecore doctor --fix``.

Each fixable check declares a ``SafetyTier`` plus the remediation callable
that resolves it.  The CLI's ``--fix`` flow
walks doctor's check output, looks up the remediation here, and
dispatches per the tier:

- ``AUTO``        — idempotent re-render; runs without confirmation.
- ``PROMPT``      — overwrite that requires ``--yes`` (or a TTY confirm).
- ``INTERACTIVE`` — always refuses to overwrite; writes a ``.new`` sidecar
                   and surfaces the manual-resolution path.
- ``UNFIXABLE``   — finding is informational or requires environment
                   change (e.g. install a missing OS-level dependency).

Sentinel scope: only Daecore-owned target files are eligible for ``--fix``.
The setup engines already enforce this via the ``ORPHAN_FILE_NO_MARKER``
plan action; remediations that mutate disk delegate to the engine so an
unsentinel'd file at a Daecore-owned path is never touched.
"""
from __future__ import annotations

# Kept as package attributes: tests patch the GPU pip flow through the
# package (`remediation.subprocess.run`, `remediation.os.name`).
import os  # noqa: F401
import subprocess  # noqa: F401
from dataclasses import dataclass
from typing import Any

from daecore.doctor.remediation._common import (  # noqa: F401
    RemediationContext,
    RemediationEntry,
    RemediationFn,
    RemediationOutcome,
    SafetyTier,
    _remediate_unfixable,
)
from daecore.doctor.remediation.daemon_health import (  # noqa: F401
    StaleDaemonPidUnavailable,
    _apply_daemon_health_plan,
    _apply_daemon_pidfile_plan,
    _current_stale_daemon_pid,
    _daemon_health_payload,
    _daemon_port,
    _daemon_port_bound,
    _DaemonHealthPlan,
    _DaemonPidfilePlan,
    _find_pid_owning_port,
    _pid_exists,
    _remediate_daemon_health_stale_fp,
    _remediate_daemon_pidfile,
    _resolve_daemon_health_plan,
    _resolve_daemon_pidfile_plan,
    _terminate_pid,
)
from daecore.doctor.remediation.mcp_wiring import (  # noqa: F401
    _remediate_mcp_json_paths,
    _remediate_mcp_json_template_hash,
)
from daecore.doctor.remediation.models import (  # noqa: F401
    _remediate_warm_classifier,
    _remediate_warm_reranker,
)
from daecore.doctor.remediation.runtime import (  # noqa: F401
    _apply_gpu_runtime_plan,
    _remediate_gpu_runtime,
    _remediate_repair_runtime_current,
)
from daecore.doctor.remediation.setup_drift import (  # noqa: F401
    _next_orphan_backup_path,
    _remediate_setup_drift,
    _remediate_setup_sentinel_orphans,
)

# Kept as package attributes: moved remediation bodies resolve these through
# `remediation.<name>` at call time and tests patch them there
# (`remediation.detect_accelerator_status`, `remediation.choose_runtime_install`).
from daecore.inference.accelerator import (  # noqa: F401
    choose_runtime_install,
    detect_accelerator_status,
    format_runtime_install_hint,
)

# Registry — check name → entry.
# ----------------------------------------------------------------------
# Check names are the strings the doctor checks emit as their first
# tuple element.  Every registered doctor check must appear here with
# either a remediation or an explicit operator-action rationale. Names
# absent from this table are treated as unknown UNFIXABLE findings.

REMEDIATION_REGISTRY: dict[str, RemediationEntry] = {
    # Bootstrap/install checks — explicit operator-action contracts.
    'python': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Install Python 3.12 or newer, then reinstall Daecore in that runtime.',
    ),
    'runtime-install': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Install a non-editable Daecore runtime for normal MCP daemon use; '
            'use editable/source-backed runtimes only for deliberate development.'
        ),
    ),
    'uninstall-recovery': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Rerun the exact daecore uninstall or daecore install operation so '
            'the committed transaction can recover; never delete the external '
            'journal as a generic stale lock.'
        ),
    ),
    'sqlite-vec': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Reinstall Daecore so the sqlite-vec dependency is present in the active runtime.',
    ),
    'runtime-current': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_repair_runtime_current,
        description='Repoint runtime/current to the newest valid daecore-*/ target.',
    ),
    'maintenance-fence': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Run `daecore maintenance status`, then preview '
            '`daecore maintenance recover`; apply only the evidence-derived '
            'action. No generic maintenance-clear repair is safe.'
        ),
    ),
    'fs-virtualization': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Set DAECORE_HOME to a local-only path, then rerun install; '
            'review fs_virtualization_acknowledged if install was forced.'
        ),
    ),
    'daemon-health': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_daemon_health_stale_fp,
        description=(
            'Auto-clear stale daemon fingerprint via a host-align marker check; '
            'when no marker is present, run `daecore runtime hosts --apply` first.'
        ),
    ),
    'live-reindex-watcher': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Run `daecore restart` — the watcher does not self-restart and '
            'only re-enters its boot path on a daemon start. If doctor still '
            'reports it after a restart, check the `live-reindex` finding for '
            'a missing `watchdog` dependency and repair the runtime with '
            '`daecore update --full`. Restarting the daemon from `--fix` is '
            'not safe to automate: it interrupts in-flight recalls and any '
            'background rebuild.'
        ),
    ),
    'codex-cli-config-home': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Set CODEX_HOME for the process that launches Codex, or run daecore setup for Codex.',
    ),
    # Config/model/index checks — keep doctor --fix read-only until a
    # dedicated refresh/install remediation contract is designed.
    'config': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Create or correct a `daecore.toml` source override (optional), or run `daecore refresh` to (re)index via convention discovery.',
    ),
    'env-shadow': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Unset or correct the DAECORE_* environment variables shadowing daecore.toml.',
    ),
    'embedder': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore runtime warm or daecore setup to install the configured embedder bundle.',
    ),
    'setup-split-scope': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_drift,
        description='Re-run setup to scrub stale dispatcher references.',
    ),
    'setup-sentinel-orphans': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_sentinel_orphans,
        description='Back up orphan hook files, then re-run setup.',
    ),
    'setup-context-binding': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Run `daecore setup --refresh-templates`, then start a fresh '
            'session in each installed host so the SessionStart bridge can '
            'record a validated receipt and handoff acknowledgement.'
        ),
    ),
    'setup-schema-version': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Setup does not convert canonical-store schemas. Restore a '
            'current-schema backup or run the runtime that owns the stored schema.'
        ),
    ),
    'reranker': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_warm_reranker,
        description='Re-download the reranker bundle; touches HF cache on disk.',
    ),
    'classifier': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_warm_classifier,
        description='Stage the comprehension-classifier bundle from its public '
                    'Hugging Face repo; touches HF cache on disk.',
    ),
    'admission-prototypes': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` (or `daecore discover`) on a workspace '
                    'using the discovery cascade to warm the prototype-vector cache; '
                    'if the in-wheel prototype set itself fails to load or reports '
                    'an empty class, reinstall daecore.',
    ),
    'gpu': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_gpu_runtime,
        description=(
            'Install the recommended GPU ONNX Runtime for this machine, '
            'replacing the current runtime package (CPU, or DirectML on '
            'NVIDIA hardware where the reranker needs CUDA).'
        ),
    ),
    'index': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore refresh to build or repair the SQLite index.',
    ),
    'generation-pointer': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` to rebuild the index and reinstall the '
                    'generation pointer. --fix never writes a pointer directly: only '
                    'a verified build may publish one, and an unverified pointer is '
                    'exactly the state that fails closed.',
    ),
    'generation-artifacts': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Advisory only. Superseded generations and orphaned sidecars are '
                    'reclaimed by the next prune; run `daecore refresh` to trigger one. '
                    'Inspect quarantined build candidates before removing them — they '
                    'are retained as evidence of a rejected build.',
    ),
    'generation-integrity': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` to rebuild the index; the build publishes a '
                    'new generation only after the artifact itself verifies, so the '
                    'failing generation is replaced rather than repaired in place.',
    ),
    'generation-publication': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` to detect the interrupted publication and '
                    'complete it; doctor never reconciles publication state as part '
                    'of --fix.',
    ),
    'schema': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore refresh to rebuild the index with the current schema.',
    ),
    'ingestion-report': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Run `daecore refresh` to rebuild and verify the generation-scoped '
            'ingestion report; doctor never rewrites report evidence in place.'
        ),
    ),
    'embed-geometry': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh --reembed-only` to re-embed every chunk at '
                    'the current dense sequence budget; a plain refresh warm-reuses '
                    'the old-geometry vectors. Run a plain `daecore refresh` if the '
                    'drift was a source/config change rather than the budget.',
    ),
    'source-quality': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Review daecore.toml source globs/parsers, then run daecore refresh.',
    ),
    'source-globs': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Review daecore.toml and split or narrow overlapping source globs.',
    ),
    'discovery-cascade-notice': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Operator choice, not an automatic fix: set [discovery] cascade = false '
                    'in daecore.toml to index only declared [[sources]], add paths to '
                    '.daecoreignore, or set [discovery] cascade = true to accept and silence '
                    'this notice.',
    ),
    'update-available': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore update` to install the newer release; doctor '
                    'never self-updates as part of --fix.',
    ),
    'seed-drift': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore update` to converge the active runtime with '
                    'the pipx-installed version; doctor never self-updates as '
                    'part of --fix.',
    ),
    'pending-migrations': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run the exact migration command reported by the finding: '
                    '`daecore refresh --all` for index semantics or `daecore '
                    'memory reclassify --all` for stored facets. Doctor never '
                    'runs either expensive operation as part of --fix.',
    ),
    'corpus-classifier-stamps': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore memory reclassify --all` to re-stamp corpus '
                    'facets and generated memory without re-embedding. This '
                    'offline operation remains operator-owned, so doctor never '
                    'runs it as part of --fix.',
    ),
    'ingest-perf': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Investigate the slow ingest (GPU batches spilling to CPU, a '
                    'provider/driver fallback, RAM-governor throttling), then re-run it; '
                    'the baseline resets automatically when the embedder/classifier '
                    'stack changes.',
    ),
    'residency-decision': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Advisory only. If the served index recorded mid-build memory '
                    'pressure or an offline-required mode, inspect the build host '
                    'headroom and re-run `daecore refresh`; a healthy recorded mode '
                    'needs no action.',
    ),
    'residency-skip': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` to perform the deferred index rebuild; '
                    'it enters the exclusive offline maintenance path automatically '
                    'when the host cannot build it live.',
    ),
    'sample-query': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore refresh and inspect index/source configuration if queries stay unavailable.',
    ),
    'memory-store': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore install --check-records and review generated-memory store errors.',
    ),
    # MCP-wiring checks — daemon pidfile recovery and .mcp.json freshness.
    'daemon-pidfile': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_daemon_pidfile,
        description='Write daemon.pid from the bound port\'s observed PID.',
    ),
    'mcp-json-paths': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_mcp_json_paths,
        description='Stale .mcp.json paths — operator runs `daecore setup --refresh-templates`.',
    ),
    'mcp-json-template-hash': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_mcp_json_template_hash,
        description='Template hash drift — operator runs `daecore setup --refresh-templates`.',
    ),
    'daecore-on-path': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Set PATH so the daecore CLI shim is visible to fresh shells.',
    ),
    # Bi-temporal skew on cross-machine restore — operator-review only.
    # Detected when a source-provided ``valid_at`` is earlier than the local
    # ``observed_at`` resolved by Engine.remember(); the durable signal lives
    # in events.jsonl CREATED-event metadata, read via the helper
    # ``has_bi_temporal_skew_detected()`` exposed below. The registry key uses
    # snake_case to mirror the schema signal identifier (the existing kebab-case
    # keys correspond to doctor-checks-side names; this key is the signal
    # name itself).
    'bi_temporal_skew_detected': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Bi-temporal skew detected on a restored record (source valid_at '
            'predates local observed_at). Review the restored snapshot for '
            'cross-machine clock or provenance drift; --fix cannot resolve.'
        ),
    ),
    # Operator-owned signals — --fix surfaces them but cannot resolve.
    'live-reindex': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'The active runtime is missing the base `watchdog` dependency. '
            'Run `daecore update --full` to enable live reindex.'
        ),
    ),
    'event-log-errors': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect event logs and root-cause the recorded errors; retry alone is not a fix.',
    ),
    'scanner-flagged': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Flagged records need operator review before quarantine clearance.',
    ),
    'env-vars': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Unset or rename unknown DAECORE_* environment variables.',
    ),
    'mcp-rate-limit': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect mcp_events.jsonl, stop runaway retry loops, or tune DAECORE_MCP_RATE_LIMIT_PER_MIN.',
    ),
    'setup-template-drift': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_setup_drift,
        description='Re-render the owned host templates to clear stale setup files. '
                    'CUSTOMIZED files stay operator-owned and are left untouched — if '
                    'drift persists there, run `daecore setup --refresh-templates`.',
    ),
    'read-audit-rate': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect the agent loop that is producing the read-audit rate anomaly.',
    ),
    'salience-fire-unverified': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Set [salience] fire_unverified=false in daecore.toml to restore '
                    'the fail-closed pedigree floor.',
    ),
    'salience-relay': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore setup --host claude --refresh-templates` '
                    'interactively and approve only the intended host-settings change; '
                    'customized Claude settings are not safe for broad doctor auto-fix.',
    ),
    'plaintext-at-rest': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='A plaintext serving index is healed by a cold `daecore refresh '
                    '--all` (generation commits refuse plaintext) plus `daecore '
                    'restart`; retired plaintext residue files are removed manually '
                    'once the encrypted store provably serves their content. --fix '
                    'has no safe automated path. Review the artifacts only through '
                    'an encrypted channel.',
    ),
    'projection-outbox-lag': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Inspect the reported index/key condition, then restart the daemon '
            'to resume canonical projection-outbox draining. An obligation at '
            'the retry cap points at its own record: inspect last_error, then '
            'supersede or forget the record whose content cannot project — a '
            'restart does not clear a content-specific failure. --fix cannot '
            'safely discard or replay durable obligations.'
        ),
    ),
    'reconciler-readback': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore report inspect reconcilers` to review the reconciler drift / '
                    'breach evidence; for a BREACH, run `daecore archon acknowledge` after '
                    'investigating the integrity break.',
    ),
    'workspace-registry': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore absorb <path>` to register a workspace, `daecore refresh --all` '
                    'to index registered workspaces, or repair stale entries in '
                    '~/.daecore/config.toml.',
    ),
    # Encrypted Canonical Storage — operator-action remediations for the
    # F-encstore-* doctor signals. All UNFIXABLE because the failures
    # require operator intervention against keystore / TPM / store
    # integrity surfaces; --fix has no safe automated path.
    'keychain-unreachable-at-startup': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore doctor` for keystore backend diagnosis; install or repair the OS keychain / TPM backend, then restart the daemon.',
    ),
    'project-key-decrypt-fail': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect each affected project_key.enc; restore from `daecore store backup` or re-derive via `daecore master rotate-key` when the rotate verb ships.',
    ),
    'page-checksum-mismatch': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='BREACH signal — stop writes to the affected project; restore a known-good backup with `daecore store restore <backup-dir>` or `daecore store import archive <archive>`; review the host for media failure before re-enabling.',
    ),
    'tpm-unavailable-after-opt-in': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run the escrow recovery flow; the TPM-bound master key cannot be recovered after a hardware change without escrow.',
    ),
    'machine-derived-tier-refused': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Install or configure a TPM or OS keychain backend so `resolve_key` returns a strong verdict, or set `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1` for local development only.',
    ),
    # Internal smoke entry — exercises the INTERACTIVE dispatch path so
    # the tier remains covered even when no real INTERACTIVE check is
    # registered. INTERACTIVE remediations have ``fn=None``; dispatch
    # surfaces the description to the user and refuses to auto-apply.
    '__interactive_smoke__': RemediationEntry(
        tier=SafetyTier.INTERACTIVE,
        fn=None,
        description='Internal smoke entry — INTERACTIVE remediations surface their description but never auto-apply.',
    ),
}


def classify(check_name: str) -> RemediationEntry:
    """Return the registered entry, or an UNFIXABLE default."""
    return REMEDIATION_REGISTRY.get(
        check_name,
        RemediationEntry(
            tier=SafetyTier.UNFIXABLE,
            fn=_remediate_unfixable,
            description='no remediation registered',
        ),
    )


def dispatch(
    check_name: str,
    status: str,
    *,
    ctx: RemediationContext,
) -> RemediationOutcome:
    """Run the remediation for ``check_name`` honoring its safety tier.

    Returns immediately with a ``noop`` outcome when status is ``OK``
    (nothing to fix) — the caller should never have routed in that
    case, but the guard makes the dispatcher safe to call defensively.
    """
    if status == 'OK':
        return RemediationOutcome(status='noop', detail='check passed; no action')
    if status == 'SKIP':
        return RemediationOutcome(
            status='noop', detail='check not applicable; no action',
        )
    entry = classify(check_name)
    if entry.tier == SafetyTier.UNFIXABLE:
        return RemediationOutcome(
            status='skipped',
            detail=f'{entry.description} Requires operator action; --fix cannot resolve automatically.',
        )
    if entry.tier == SafetyTier.INTERACTIVE:
        return RemediationOutcome(
            status='sidecar',
            detail=(
                f'{entry.description} CUSTOMIZED file detected; '
                'sidecar `.new` written. Resolve by hand, then re-run.'
            ),
        )
    if entry.fn is None:
        return RemediationOutcome(
            status='skipped',
            detail=f'no remediation registered for {check_name!r}',
        )
    if entry.tier == SafetyTier.PROMPT and not ctx.yes:
        return RemediationOutcome(
            status='prompt-required',
            detail=f'{entry.description} Re-run with --yes to proceed.',
        )
    return entry.fn(ctx)


@dataclass(frozen=True)
class ResolvedRemediation:
    """One finding's tier, callable, and any material selection frozen up front."""

    check_name: str
    finding_status: str
    entry: RemediationEntry
    fn: RemediationFn | None
    kind: str = 'callable'
    payload: Any = None
    planning_error: str | None = None
    execution_key: str | None = None


def resolve_remediation(
    check_name: str,
    status: str,
    *,
    ctx: RemediationContext,
    cache: dict[str, Any] | None = None,
) -> ResolvedRemediation:
    """Resolve one doctor action without applying it or asking for approval."""
    entry = classify(check_name)
    if status == 'OK' or entry.tier in {SafetyTier.UNFIXABLE, SafetyTier.INTERACTIVE}:
        return ResolvedRemediation(check_name, status, entry, entry.fn)
    if entry.fn is None:
        return ResolvedRemediation(check_name, status, entry, None)
    if check_name == 'gpu':
        try:
            accelerator_status = detect_accelerator_status()
            # The chooser owns the whole policy, including the NVIDIA-with-DML
            # case — a second providers gate here would re-mask the CUDA offer.
            runtime_plan = choose_runtime_install(accelerator_status)
        except Exception as exc:  # noqa: BLE001 - planning fails closed
            return ResolvedRemediation(
                check_name,
                status,
                entry,
                entry.fn,
                kind='gpu',
                planning_error=f'GPU remediation planning failed: {type(exc).__name__}: {exc}',
            )
        return ResolvedRemediation(
            check_name,
            status,
            entry,
            entry.fn,
            kind='gpu',
            payload=(accelerator_status, runtime_plan),
        )
    if check_name == 'daemon-pidfile':
        try:
            pidfile_plan = _resolve_daemon_pidfile_plan()
        except Exception as exc:  # noqa: BLE001 - planning fails closed
            return ResolvedRemediation(
                check_name,
                status,
                entry,
                entry.fn,
                kind='daemon-pidfile',
                planning_error=(
                    'daemon pidfile remediation planning failed: '
                    f'{type(exc).__name__}: {exc}'
                ),
            )
        return ResolvedRemediation(
            check_name,
            status,
            entry,
            entry.fn,
            kind='daemon-pidfile',
            payload=pidfile_plan,
        )
    if check_name == 'daemon-health' and not ctx.dry_run:
        try:
            daemon_health_plan = _resolve_daemon_health_plan(ctx)
        except Exception as exc:  # noqa: BLE001 - planning fails closed
            return ResolvedRemediation(
                check_name,
                status,
                entry,
                entry.fn,
                kind='daemon-health',
                planning_error=(
                    'daemon health remediation planning failed: '
                    f'{type(exc).__name__}: {exc}'
                ),
            )
        return ResolvedRemediation(
            check_name,
            status,
            entry,
            entry.fn,
            kind='daemon-health',
            payload=daemon_health_plan,
        )
    if check_name == 'setup-split-scope':
        # The setup plan (and its one-shot apply) is scoped per workspace root:
        # a multi-workspace doctor pass plans and applies once per root rather
        # than reusing the first root's plan everywhere.
        setup_key = f'setup-drift@{ctx.project_root}'
        try:
            cache = cache if cache is not None else {}
            if setup_key not in cache:
                from daecore.doctor.remediation.setup_drift import _resolve_setup_plan

                cache[setup_key] = _resolve_setup_plan(ctx)
            setup_plan = cache[setup_key]
            if isinstance(setup_plan, int):
                raise RuntimeError(f'setup planning exited with code {setup_plan}')
        except Exception as exc:  # noqa: BLE001 - planning fails closed
            return ResolvedRemediation(
                check_name,
                status,
                entry,
                entry.fn,
                kind='setup-drift',
                planning_error=(
                    'setup remediation planning failed: '
                    f'{type(exc).__name__}: {exc}'
                ),
                execution_key=setup_key,
            )
        return ResolvedRemediation(
            check_name,
            status,
            entry,
            entry.fn,
            kind='setup-drift',
            payload=setup_plan,
            execution_key=setup_key,
        )
    # Freeze the actual callable. A registry edit during an interactive prompt
    # cannot redirect the approved action to a different implementation.
    return ResolvedRemediation(check_name, status, entry, entry.fn)


def apply_resolved_remediation(
    plan: ResolvedRemediation,
    *,
    ctx: RemediationContext,
) -> RemediationOutcome:
    """Apply one resolved doctor action without reclassification or reselection."""
    if plan.finding_status == 'OK':
        return RemediationOutcome(status='noop', detail='check passed; no action')
    if plan.finding_status == 'SKIP':
        return RemediationOutcome(
            status='noop', detail='check not applicable; no action',
        )
    if plan.planning_error:
        return RemediationOutcome(status='error', detail=plan.planning_error)
    if plan.entry.tier == SafetyTier.UNFIXABLE:
        return RemediationOutcome(
            status='skipped',
            detail=(
                f'{plan.entry.description} Requires operator action; '
                '--fix cannot resolve automatically.'
            ),
        )
    if plan.entry.tier == SafetyTier.INTERACTIVE:
        return RemediationOutcome(
            status='sidecar',
            detail=(
                f'{plan.entry.description} CUSTOMIZED file detected; '
                'sidecar `.new` written. Resolve by hand, then re-run.'
            ),
        )
    if plan.fn is None:
        return RemediationOutcome(
            status='skipped',
            detail=f'no remediation registered for {plan.check_name!r}',
        )
    if plan.entry.tier == SafetyTier.PROMPT and not ctx.yes:
        return RemediationOutcome(
            status='prompt-required',
            detail=f'{plan.entry.description} Re-run with --yes to proceed.',
        )
    if plan.kind == 'gpu':
        accelerator_status, runtime_plan = plan.payload
        # A non-None plan applies even when an accelerated provider is already
        # loaded: the chooser owns the whole policy, and on NVIDIA hardware it
        # deliberately offers CUDA over a working DirectML runtime. Gating on
        # providers here would re-mask that offer at the apply boundary.
        if runtime_plan is None:
            if accelerator_status.accelerated_providers:
                return RemediationOutcome(
                    status='noop',
                    detail=(
                        'accelerated provider already available: '
                        f'{list(accelerator_status.accelerated_providers)}'
                    ),
                )
            return RemediationOutcome(
                status='skipped',
                detail='no compatible GPU runtime plan detected for this machine',
            )
        return _apply_gpu_runtime_plan(
            ctx,
            runtime_plan,
            status=accelerator_status,
        )
    if plan.kind == 'daemon-pidfile':
        return _apply_daemon_pidfile_plan(ctx, plan.payload)
    if plan.kind == 'daemon-health':
        return _apply_daemon_health_plan(ctx, plan.payload)
    if plan.kind == 'setup-drift':
        from daecore.setup.cli import apply_setup_plan

        rc = apply_setup_plan(plan.payload)
        if rc == 0:
            return RemediationOutcome(
                'fixed',
                'dry-run: would refresh setup and remove stale project-scope '
                'Daecore hook refs'
                if ctx.dry_run else 'setup re-render succeeded',
            )
        return RemediationOutcome('error', f'setup re-render exited with code {rc}')
    return plan.fn(ctx)


def has_bi_temporal_skew_detected(store) -> bool:
    """Return True when any record in ``store`` carries a skew-detected signal.

    The signal is set by ``Engine.remember()`` on the CREATED event metadata
    whenever a caller-supplied ``valid_at`` is earlier than the resolved
    local ``observed_at``. Because events.jsonl is the
    durable append-only history, the signal survives daemon restarts and
    fresh ``MemoryStore`` instances pointing at the same memory root.

    The store accepts any object exposing ``list_events()`` returning event
    records with a ``.metadata`` dict.
    """
    try:
        events = store.list_events()
    except Exception:  # noqa: BLE001
        return False
    for event in events:
        metadata = getattr(event, 'metadata', None) or {}
        if metadata.get('bi_temporal_skew_detected') is True:
            return True
    return False


__all__ = [
    'REMEDIATION_REGISTRY',
    'RemediationContext',
    'RemediationEntry',
    'RemediationFn',
    'RemediationOutcome',
    'SafetyTier',
    'ResolvedRemediation',
    'apply_resolved_remediation',
    'classify',
    'dispatch',
    'resolve_remediation',
    'has_bi_temporal_skew_detected',
]
