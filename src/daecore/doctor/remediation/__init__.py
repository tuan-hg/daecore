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

import dataclasses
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
    _remediate_daemon,
    _remediate_daemon_health_stale_fp,
    _remediate_daemon_pidfile,
    _resolve_daemon_health_plan,
    _resolve_daemon_pidfile_plan,
    _terminate_pid,
)
from daecore.doctor.remediation.encryption import (  # noqa: F401
    _remediate_plaintext_residue,
)
from daecore.doctor.remediation.models import (  # noqa: F401
    _remediate_warm_classifier,
    _remediate_warm_reranker,
)
from daecore.doctor.remediation.runtime import (  # noqa: F401
    _apply_gpu_runtime_plan,
    _remediate_repair_runtime_current,
)
from daecore.doctor.remediation.setup_drift import (  # noqa: F401
    _next_orphan_backup_path,
    _remediate_host_templates,
    _remediate_setup_drift,
    _remediate_setup_sentinel_orphans,
)

# Kept as package attributes: moved remediation bodies resolve these through
# `remediation.<name>` at call time and tests patch them there
# (`remediation.detect_accelerator_status`, `remediation.choose_runtime_install`).
from daecore.inference.accelerator import (  # noqa: F401
    choose_runtime_install,
    detect_accelerator_status,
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
    'daemon': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_daemon,
        description=(
            'Recover daemon.pid from the bound port\'s observed PID, and '
            'replace a live daemon serving a stale runtime fingerprint; each '
            'repair runs only when its own condition is present at fix time.'
        ),
    ),
    'live-reindex-watcher': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Run `daecore sync --auto` — it first catches up every source, '
            'then re-enters the watcher boot path. When the finding '
            'names a missing `watchdog` dependency instead, repair the '
            'runtime with `daecore update` first. Replacing the daemon from '
            '`--fix` is not safe to automate: it interrupts in-flight recalls '
            'and any background rebuild.'
        ),
    ),
    # Config/model/index checks — keep doctor --fix read-only until a
    # dedicated refresh/install remediation contract is designed.
    'config': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Create or correct a `daecore.toml` source override (optional), or run `daecore refresh` to (re)index via convention discovery.',
    ),
    'environment': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Unset or rename unknown DAECORE_* environment variables, and unset or correct any that shadow daecore.toml model settings.',
    ),
    'embedder': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore runtime warm or daecore setup to install the configured embedder bundle.',
    ),
    # Host wiring, consolidated. `host-templates` composes drift arms with
    # different repair safety, so its registered tier is the WORST arm
    # (PROMPT); `resolve_remediation` downgrades a row to AUTO when the
    # finding's payload proves only sentinel-scoped arms are present.
    'host-templates': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_host_templates,
        description=(
            'Re-render the owned host templates for the drifted root — backs '
            'up orphan hook files first when sentinel issues are present. '
            'CUSTOMIZED files stay operator-owned and are left untouched; if '
            'drift persists there, run `daecore setup --refresh-templates`.'
        ),
    ),
    'host-runtime': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Run `daecore status`, and once the daemon reports healthy start '
            'a fresh session in the degraded host — receipts supersede only '
            'from new sessions, and degradation describes the daemon/corpus '
            'at bind time. For Codex, set CODEX_HOME in the environment that '
            'launches it (or run `daecore setup --host codex`); only a stale '
            'hook itself needs `daecore setup --refresh-templates`.'
        ),
    ),
    'store-schema': RemediationEntry(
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
        description='Run `daecore refresh` on a registered workspace to warm the '
                    'prototype-vector cache through the discovery cascade; '
                    'if the in-wheel prototype set itself fails to load or reports '
                    'an empty class, reinstall daecore.',
    ),
    'gpu': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=None,
        description=(
            'Switch to the recommended GPU ONNX Runtime by promoting a fresh '
            'runtime (`daecore update --accelerator`); installs side-by-side, '
            'verifies the provider, and restarts the daemon.'
        ),
    ),
    'index': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore refresh to build or repair the SQLite index.',
    ),
    'index-generation': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` to rebuild the index — a verified build '
                    'reinstalls the generation pointer, replaces a generation that '
                    'failed integrity verification, and detects and completes an '
                    'interrupted publication. --fix never writes a pointer or '
                    'reconciles publication state directly: an unverified pointer '
                    'is exactly the state that fails closed.',
    ),
    'generation-artifacts': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Advisory only. Superseded generations and orphaned sidecars are '
                    'reclaimed by the next prune; run `daecore refresh` to trigger one. '
                    'Inspect quarantined build candidates before removing them — they '
                    'are retained as evidence of a rejected build.',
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
    'build-residency': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Advisory only. Run `daecore refresh` to perform a deferred '
                    'rebuild; if the served index recorded mid-build memory '
                    'pressure or an offline-required mode, inspect the build host '
                    'headroom first. A healthy recorded mode needs no action.',
    ),
    'memory-store': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore install --check-records and review generated-memory store errors.',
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
    'mcp-traffic': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect mcp_events.jsonl and stop runaway agent retry/recall loops; for limiter pressure, tune DAECORE_MCP_RATE_LIMIT_PER_MIN.',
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
        tier=SafetyTier.PROMPT,
        fn=_remediate_plaintext_residue,
        description='Verify each retired write-queue record against the '
                    'encrypted store by READS and delete only fully-served '
                    'files; unverified records preserve the file and are named '
                    'by id. A plaintext serving index still heals by `daecore '
                    'refresh --all --cold` plus `daecore restart`; stamp '
                    'ledgers and forget snapshots keep their manual paths.',
    ),
    'projection-outbox-lag': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Inspect the reported index/key condition. For uncapped work, '
            'restart the daemon to ensure projection draining is running. An '
            'obligation at the durable retry cap is not reset by restart: '
            'inspect last_error, repair the cause, then supersede or forget the '
            'affected record to create a fresh obligation. --fix cannot safely '
            'discard or replay durable obligations.'
        ),
    ),
    'reconciler-readback': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore reports inspect reconcilers` to review the reconciler drift / '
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
    'keystore': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Install or repair the OS keychain / TPM backend, then restart the daemon. When only the machine-derived tier is available, `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1` accepts the weak tier for local development only; a TPM-bound key lost to a hardware change needs the escrow recovery flow.',
    ),
    'page-checksum-mismatch': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='BREACH signal — stop writes to the affected project; restore a known-good backup with `daecore store restore <backup-dir>` or `daecore store import archive <archive>`; review the host for media failure before re-enabling.',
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
    payload: Any = None,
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
    if status == 'INFO':
        return RemediationOutcome(
            status='noop', detail='informational; no repair needed',
        )
    entry = classify(check_name)
    # Same convention as `resolve_remediation`, honoured on this path too: a
    # single surface that ignored a declared manual action would silently
    # reintroduce the prompt it exists to remove.
    manual = manual_actions_from_payload(payload)
    if manual:
        return RemediationOutcome(
            status='skipped',
            detail=f'{" ".join(manual)} Requires operator action; --fix cannot resolve automatically.',
        )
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


def manual_actions_from_payload(payload: Any) -> tuple[str, ...]:
    """Operator instructions a finding declared ``--fix`` cannot carry out.

    THE single reading of the ``manual_actions`` payload convention. Any check
    may set ``payload={'manual_actions': [...]}`` on a finding to say "this
    particular state needs a human, and here are the exact words". The
    remediation layer then refuses without prompting and prints those words
    instead of the registry's generic description.

    The convention exists because a merged row's repairability varies by which
    arm fired: the row is registered with the tier its *repairable* arms need,
    and a finding that knows better says so per occurrence. Nothing here is
    specific to any one check — a standalone check can declare it just as well
    as a composed one, and adding a new unrepairable state needs no change in
    this module.
    """
    if not isinstance(payload, dict):
        return ()
    declared = payload.get('manual_actions') or ()
    if isinstance(declared, str):
        declared = (declared,)
    return tuple(str(a).strip() for a in declared if str(a).strip())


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
    manual_actions: tuple[str, ...] = ()


def resolve_remediation(
    check_name: str,
    status: str,
    *,
    ctx: RemediationContext,
    cache: dict[str, Any] | None = None,
    payload: Any = None,
) -> ResolvedRemediation:
    """Resolve one doctor action without applying it or asking for approval.

    ``payload`` is the finding's structured payload when the caller has one;
    checks that compose arms of differing repair safety use it to carry which
    arms are present so the tier can be resolved per row.
    """
    entry = classify(check_name)
    # Checked before the tier is honoured, and for every check alike: a finding
    # that declared its own manual actions has told us this occurrence cannot
    # be converged, whatever the registered tier says about the check in
    # general. Refusing HERE is what removes the useless approval prompt — the
    # operator is never asked to authorise a repair that cannot run — and the
    # declared instruction replaces a registry description written for the
    # repairable case.
    manual = manual_actions_from_payload(payload)
    if manual and status not in ('OK', 'SKIP', 'INFO'):
        return ResolvedRemediation(
            check_name,
            status,
            dataclasses.replace(entry, tier=SafetyTier.UNFIXABLE),
            _remediate_unfixable,
            manual_actions=manual,
        )
    # OK/SKIP/INFO findings are never fix-actionable, so no material selection
    # (hardware probes, plan builds) runs for them.
    if (
        status in ('OK', 'SKIP', 'INFO')
        or entry.tier in {SafetyTier.UNFIXABLE, SafetyTier.INTERACTIVE}
    ):
        return ResolvedRemediation(check_name, status, entry, entry.fn)
    if entry.fn is None and check_name != 'gpu':
        return ResolvedRemediation(check_name, status, entry, None)
    if check_name == 'gpu':
        try:
            accelerator_status = detect_accelerator_status()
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
    if check_name == 'host-templates':
        # Per-arm safety: a row whose drift consists only of the idempotent
        # sentinel-scoped repairs (orphan backup, dispatcher scrub) keeps the
        # approval-free AUTO tier those repairs have always had; any template
        # or config drift in the row keeps the registered PROMPT tier because
        # the re-render may rewrite working-but-stale files. The remediation
        # itself re-probes at fix time, so the execution key dedups repairs
        # per root (the unlabeled user-scope row and a same-root workspace
        # row converge through one setup pass).
        from daecore.doctor.checks.setup_drift import HOST_TEMPLATE_AUTO_ARMS

        arms: set[str] = set()
        if isinstance(payload, dict):
            arms = {str(arm) for arm in payload.get('arms', ())}
        if arms and arms <= HOST_TEMPLATE_AUTO_ARMS:
            entry = dataclasses.replace(entry, tier=SafetyTier.AUTO)
        return ResolvedRemediation(
            check_name,
            status,
            entry,
            entry.fn,
            execution_key=f'host-templates@{ctx.project_root}',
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
    if plan.finding_status == 'INFO':
        return RemediationOutcome(
            status='noop', detail='informational; no repair needed',
        )
    if plan.planning_error:
        return RemediationOutcome(status='error', detail=plan.planning_error)
    if plan.entry.tier == SafetyTier.UNFIXABLE:
        # A declared instruction wins over the registry description: the
        # description generalizes over the check, the instruction names what
        # this row actually found.
        detail = (
            ' '.join(plan.manual_actions)
            if plan.manual_actions
            else plan.entry.description
        )
        return RemediationOutcome(
            status='skipped',
            detail=f'{detail} Requires operator action; --fix cannot resolve automatically.',
        )
    if plan.entry.tier == SafetyTier.INTERACTIVE:
        return RemediationOutcome(
            status='sidecar',
            detail=(
                f'{plan.entry.description} CUSTOMIZED file detected; '
                'sidecar `.new` written. Resolve by hand, then re-run.'
            ),
        )
    if plan.entry.tier == SafetyTier.PROMPT and not ctx.yes:
        return RemediationOutcome(
            status='prompt-required',
            detail=f'{plan.entry.description} Re-run with --yes to proceed.',
        )
    if plan.kind == 'gpu':
        accelerator_status, runtime_plan = plan.payload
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
    if plan.fn is None:
        return RemediationOutcome(
            status='skipped',
            detail=f'no remediation registered for {plan.check_name!r}',
        )
    return plan.fn(ctx)


def bi_temporal_skew_evidence(store) -> list[str]:
    """Stable identities of every event carrying the skew-detected signal.

    The signal is set by ``Engine.remember()`` on the CREATED event metadata
    whenever a caller-supplied ``valid_at`` is earlier than the resolved
    local ``observed_at``. Because the event history is durable and
    append-only, the signal survives daemon restarts and fresh
    ``MemoryStore`` instances pointing at the same memory root — which is
    exactly why the doctor finding needs an evidence-keyed acknowledgment:
    nothing an operator can safely do clears the historical flag. The
    returned identities (``record_id@created_at``, sorted) are that evidence
    key — a NEW skew event changes the set and re-fires the finding.

    The store accepts any object exposing ``list_events()`` returning event
    records with a ``.metadata`` dict.
    """
    try:
        events = store.list_events()
    except Exception:  # noqa: BLE001
        return []
    flagged: list[str] = []
    for event in events:
        metadata = getattr(event, 'metadata', None) or {}
        if metadata.get('bi_temporal_skew_detected') is True:
            created = getattr(event, 'created_at', None)
            stamp = created.isoformat() if hasattr(created, 'isoformat') else str(created or '')
            flagged.append(f'{getattr(event, "record_id", "?")}@{stamp}')
    return sorted(flagged)


def has_bi_temporal_skew_detected(store) -> bool:
    """True when any record in ``store`` carries a skew-detected signal."""
    return bool(bi_temporal_skew_evidence(store))


__all__ = [
    'REMEDIATION_REGISTRY',
    'RemediationContext',
    'RemediationEntry',
    'RemediationFn',
    'RemediationOutcome',
    'SafetyTier',
    'ResolvedRemediation',
    'apply_resolved_remediation',
    'bi_temporal_skew_evidence',
    'classify',
    'dispatch',
    'manual_actions_from_payload',
    'resolve_remediation',
    'has_bi_temporal_skew_detected',
]
