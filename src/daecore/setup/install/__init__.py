"""One-shot bootstrap: `daecore install` runs the full new-workspace flow.

Orchestrates models → setup → absorb → refresh → doctor so the repeatable
package bootstrap reaches a working,
agent-wired, indexed workspace with a single workspace command. Each step is
delegated to the corresponding `cmd_*` handler so power users running
the verbs individually see the same behaviour.

Idempotent: re-running on an already-configured workspace re-checks
each step, only acting when something has drifted. Failures in earlier
steps don't auto-abort later ones — the orchestrator reports a
summary and exits 1 if any required step failed.

The implementation lives in this package's modules — `planning` (plan
resolution and validation), `apply` (step runners and apply functions),
`readiness` (daemon liveness, MCP probe, convergence), `native_memory`
(store detection, bundle adoption, source intake), and `fs_safety` (path
safety preflight) — while this `__init__` remains the sole import and
patch surface: it re-exports every function those modules define, and
their bodies resolve the patched collaborator seams back through
`daecore.setup.install` at call time, so patches on those names keep
intercepting. Helpers outside that seam roster bind module-locally;
patch the owning module to intercept them.
"""
from __future__ import annotations

import argparse

# Module objects reached through this namespace (subprocess.run and time.sleep
# are patched via ``install.subprocess`` / ``install.time``); the sibling
# modules import them directly, and mutating the shared module object reaches
# their call sites too.
import subprocess  # noqa: F401
import sys
import time  # noqa: F401
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import term
from daecore.health_readiness import HealthReadiness

# Patch seam owned by this namespace: the fs-safety module resolves it back
# through ``daecore.setup.install`` at call time.
from daecore.setup.fs_probe import write_virtualization_ack  # noqa: F401
from daecore.setup.install.apply import (  # noqa: F401
    _append_audit_log,
    _apply_acceleration_install_plan,
    _apply_authority_install_plan,
    _apply_doctor_install_plan,
    _apply_drift_audit_plan,
    _apply_models_install_plan,
    _apply_refresh_install_plan,
    _apply_refresh_install_plan_inner,
    _apply_resolved_setup_plan,
    _apply_workspace_intake_plan,
    _autofix_orphans,
    _cleanup_install_refresh_inputs,
    _drift_audit,
    _run_refresh,
    _runtime_config_after_intake,
    _runtime_config_for_registry,
    _safe_call,
)
from daecore.setup.install.fs_safety import (  # noqa: F401
    _apply_fs_install_plan,
    _resolve_fs_install_plan,
    _run_fs_virtualization_preflight,
    probe_path_safety,
)
from daecore.setup.install.native_memory import (  # noqa: F401
    _adopt_orphaned_bundle,
    _apply_native_memory_plan,
    _confirm_native_memory_sources,
    _detect_and_report_memory_store,
    _finalize_orphaned_bundle,
    _print_native_memory_sources,
    _prompt_native_memory_sources,
    _resolve_native_memory_plan,
    _run_native_memory_import,
)
from daecore.setup.install.planning import (  # noqa: F401
    _approve_install_plan,
    _approved_setup_source_postimages,
    _blocked_install_dependencies,
    _freeze_install_dependencies,
    _install_corpus_applicability,
    _install_setup_unmet_postconditions,
    _new_discovery_inputs_since_indexed,
    _orphan_target_filenames,
    _print_install_plan,
    _read_path_preimage,
    _refresh_install_plan_currentness,
    _resolve_acceleration_plan,
    _resolve_drift_audit_plan,
    _resolve_runtime_config_plan,
    _resolve_setup_hosts,
    _resolve_setup_plan,
    _resolve_workspace_intake_plan,
    _validate_runtime_config_plan,
    _validate_workspace_intake_plan,
)
from daecore.setup.install.readiness import (  # noqa: F401
    _ensure_install_daemon,
    _install_retry_command,
    _install_tombstone_for_readiness,
    _pending_install_reconciliations,
    _probe_mcp_readiness,
    _release_uninstall_tombstone_after_readiness,
    _verify_install_readiness,
    _wait_for_install_convergence,
)

# Steps and their default skip flags. Ordering matters — earlier steps
# create state that later steps consume (models → verified bundle bytes;
# setup → host hooks; absorb → register cwd as workspace #1;
# refresh → build the registered workspace's index; doctor reads everything
# above to verify). `absorb` must precede `refresh`: registration is what makes
# the --all refresh have a workspace to build.
STEP_NAMES = ('models', 'setup', 'absorb', 'refresh', 'doctor')
_CMD_MODELS_REQUIRED_ATTRS = ()
_CMD_REFRESH_REQUIRED_ATTRS = (
    'full',
    'dry_run',
    'verbose',
    'delta',
    'sources',
)
_CMD_DOCTOR_REQUIRED_ATTRS = ('json',)


@dataclass(frozen=True)
class InstallOptions:
    """Resolved flags for one `daecore install` run."""

    skip: frozenset[str]
    yes: bool
    refresh_templates: bool
    project_root: Path
    host: tuple[str, ...]
    scope: str | None
    allow_editable_runtime: bool = False
    force_virtualized_fs: bool = False
    confirm_detected: bool = False
    plan_file: Path | None = None
    interactive_host_selection: bool = False
    accelerator: str = 'auto'


@dataclass
class StepResult:
    """One node outcome: required state or a non-blocking ``advisory``."""

    name: str
    status: str
    rc: int = 0
    note: str = ''


@dataclass(frozen=True)
class McpReadinessProbe:
    """Evidence collected through one real MCP client session."""

    initialized: bool = False
    tool_names: tuple[str, ...] = ()
    missing_tools: tuple[str, ...] = ()
    unexpected_tools: tuple[str, ...] = ()
    health_ok: bool = False
    health_text: str = ''
    readiness: HealthReadiness | None = None
    error: str | None = None

    @property
    def readiness_error(self) -> str | None:
        if self.readiness is None:
            return 'health did not provide a valid structured readiness block'
        if self.readiness.memory == 'locked':
            return (
                'health reports that the memory plane is locked; check the '
                'OS keychain, then run `daecore doctor`'
            )
        if not self.readiness.memory_usable:
            return (
                'health reports that the memory plane is unavailable; '
                'run `daecore doctor`'
            )
        return None

    @property
    def verified(self) -> bool:
        return (
            self.initialized
            and not self.missing_tools
            and not self.unexpected_tools
            and self.health_ok
            and self.readiness_error is None
            and self.error is None
        )


@dataclass(frozen=True)
class InstallReadiness:
    """Honest completion state for the one-shot install workflow."""

    status: str
    verified: bool
    exit_code: int
    detail: str
    retry_command: str | None = None


@dataclass(frozen=True)
class HostActivationEvidence:
    """Host-owned proof that may establish activation in a running session.

    System-plane MCP evidence deliberately does not qualify.  Callers must
    name a host-session evidence class; the receipt builder accepts only the
    explicit classes below as positive proof.
    """

    evidence_class: str
    detail: str


@dataclass(frozen=True)
class HostActivationReceipt:
    """Machine-safe activation facet for one selected setup host."""

    host: str
    activation: str
    evidence_class: str
    next_action: str

    def as_dict(self) -> dict[str, str]:
        """Return the stable data shape used by machine receipt renderers."""
        return {
            'host': self.host,
            'activation': self.activation,
            'evidence_class': self.evidence_class,
            'next_action': self.next_action,
        }


@dataclass(frozen=True)
class PlanApplyOutcome:
    """Outcome of a non-step plan node applied before the main verb chain."""

    ok: bool
    detail: str = ''


@dataclass(frozen=True)
class NativeMemoryPlan:
    """Explicit native-memory source selection resolved before install approval."""

    discovered: tuple[Any, ...] = ()
    selected: tuple[Any, ...] = ()
    newly_selected: tuple[Any, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class DriftAuditPlan:
    """Exact orphan targets the automatic drift repair may remove."""

    orphan_names: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class FsInstallPlan:
    """Filesystem safety verdict with an optional deferred acknowledgement."""

    finding: Any | None = None
    refusal: str | None = None


@dataclass(frozen=True)
class AcceleratorInstallPlan:
    """The execution profile this installation will establish.

    New installations default to automatic acceleration, headless included:
    resolution picks the supported release profile for this machine and the
    models step prepares the safe current profile; any runtime replacement
    runs after the approved base work and before readiness. The
    runtime change itself still runs through the one update-owned transition
    (candidate staged, provider-verified, models prepared, then activated),
    so a failed accelerated setup keeps the safe active profile and
    reports acceleration as UNFINISHED with one exact repair command instead
    of failing — or silently succeeding.

    ``action``: ``'activate'`` (an accelerated runtime must be built),
    ``'record'`` (the CPU floor, an explicit cpu choice, or a profile the
    current runtime already realizes — only the profile record is written),
    ``'unfinished'`` (automatic resolution could not be completed; the CPU
    floor is recorded with a repair),
    ``'skip'`` (the models step was skipped), ``'refused'`` (an explicit
    override this machine cannot serve; install refuses at plan time).
    """

    action: str = 'skip'
    requested_mode: str = 'auto'
    requested_source: str = 'auto'
    profile_id: str | None = None
    mode: str | None = None
    label: str | None = None
    selection_reason: str = ''
    notice: str | None = None


@dataclass(frozen=True)
class RuntimeConfigPlan:
    """Frozen model/source configuration consumed by model preparation and refresh."""

    config: Any | None = None
    source_path: Path | None = None
    source_exists: bool = False
    source_hash: str | None = None
    authority_payload: bytes | None = None
    approved_postimage_hashes: tuple[str, ...] = ()
    refusal: str | None = None


@dataclass(frozen=True)
class WorkspaceIntakePlan:
    """Read-only workspace registration decision bounded to one root."""

    status: str
    root: Path
    detail: str
    entry: Any | None = None
    registry: Any | None = None
    declared_config: Any | None = None
    ignore_patterns: tuple[str, ...] = ()
    config_path: Path | None = None
    config_exists: bool = False
    config_hash: str | None = None
    ignore_path: Path | None = None
    ignore_exists: bool = False
    ignore_hash: str | None = None
    authority_existed: bool | None = None
    authority_hash: str | None = None
    intake_authority_existed: bool | None = None
    intake_authority_hash: str | None = None
    projected_authority_payload: bytes | None = None


@dataclass(frozen=True)
class RefreshInstallPlan:
    """Approved single-workspace refresh blast-radius ceiling."""

    root: Path
    workspace_id: str
    runtime_config: RuntimeConfigPlan
    registry: Any | None = None
    workspace_configs: tuple[tuple[str, Any], ...] = ()
    frozen_inputs: Any | None = None
    approved_source_postimages: tuple[tuple[Path, str | None], ...] = ()
    build_mode: str = 'scoped'
    action: str = 'refresh'
    detail: str = 'workspace index requires refresh'


@dataclass(frozen=True)
class InstallPlan:
    """Approved intent DAG for one install invocation.

    Concrete actions that depend on predecessor output may resolve later, but
    operator choices, host/scope ceilings, source selection, skip set, and
    required postconditions are frozen here.
    """

    options: InstallOptions
    fs: FsInstallPlan
    runtime_config: RuntimeConfigPlan
    accelerator: AcceleratorInstallPlan
    native_memory: NativeMemoryPlan
    drift_audit: DriftAuditPlan
    orphan_manifest: dict | None
    setup: Any | None
    setup_hosts: tuple[str, ...]
    workspace_intake: WorkspaceIntakePlan
    refresh: RefreshInstallPlan | None
    nodes: tuple[str, ...]
    dependencies: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def dependency_map(self) -> dict[str, tuple[str, ...]]:
        """Return the frozen prerequisite edges for this approved intent."""
        return dict(self.dependencies)


_INSTALL_NODE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    'filesystem': (),
    'native-memory': ('filesystem',),
    'drift-audit': ('filesystem',),
    'models': ('filesystem',),
    'setup': ('filesystem',),
    'absorb': ('filesystem',),
    'refresh': ('models', 'absorb'),
    'daemon+mcp': ('models', 'setup', 'absorb', 'refresh', 'native-memory'),
    'doctor': ('daemon+mcp',),
}


def build_parser() -> argparse.ArgumentParser:
    """Argparse surface for `daecore install`. Reused by tests + delegate."""
    from daecore.cli.help_screens import DesignedVerbParser

    p = DesignedVerbParser(
        prog='daecore install',
        description=(
            'Bootstrap a working Daecore install in one shot -- '
            'models, setup, absorb, refresh, doctor.'
        ),
        epilog=(
            'Completion: ready or memory-ready exits 0; operator-selected partial '
            'exits 4; required-stage failure exits 1; invalid usage exits 2.'
        ),
    )
    p.add_argument(
        '--skip',
        action='append',
        choices=list(STEP_NAMES),
        default=[],
        help='Skip one or more steps. Repeatable.',
    )
    p.add_argument(
        '--accelerator',
        choices=('auto', 'cpu', 'dml', 'cuda'),
        default='auto',
        help=(
            'Execution profile for this installation. auto (default) selects '
            'the supported profile for this machine — including unattended '
            'installs; cpu/dml/cuda choose one explicitly. If accelerated '
            'setup cannot complete, the installation keeps its safe active '
            'profile (CPU on a new install) and reports acceleration as '
            'unfinished with the exact repair command.'
        ),
    )
    p.add_argument('--yes', action='store_true',
                   help=(
                       'Approve affirmative binary prompts for the already-resolved '
                       'install actions. Does not select native-memory sources.'
                   ))
    p.add_argument(
        '--confirm-detected',
        action='store_true',
        help=(
            'Select every newly detected external Claude/Codex memory source for '
            'import. This is the explicit unattended source-selection contract.'
        ),
    )
    p.add_argument(
        '--refresh-templates',
        action='store_true',
        help='Run setup with --refresh-templates.',
    )
    selector = p.add_mutually_exclusive_group()
    selector.add_argument(
        '--host',
        action='append',
        choices=[
            'agents_md', 'claude_md', 'claude', 'codex', 'cursor', 'copilot',
            'detected',
        ],
        default=[],
        help=(
            'Select one or more exact setup hosts. Repeatable. Use `detected` '
            'to explicitly accept detection-backed picker defaults.'
        ),
    )
    selector.add_argument(
        '--plan', type=Path,
        help='Resolve install host selection and setup policy from a setup YAML plan.',
    )
    p.add_argument(
        '--scope',
        choices=['project', 'user'],
        help='Pass-through to the setup step.',
    )
    p.add_argument(
        '--allow-editable-runtime',
        action='store_true',
        help=(
            'Pass through to setup. Use only when deliberately wiring MCP '
            'hosts to an editable Daecore development checkout.'
        ),
    )
    p.add_argument(
        '--force-virtualized-fs',
        action='store_true',
        help=(
            'Override only the name-based OneDrive/Dropbox/Google Drive '
            'advisory. Writes a permanent doctor warning; does not override network, '
            'cloud-tagged, unknown, or indeterminate filesystems.'
        ),
    )
    p.add_argument(
        '--project-root',
        type=Path,
        default=Path.cwd(),
        help='Project root (defaults to CWD).',
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry — parses argv and runs the orchestrator."""
    args = build_parser().parse_args(argv)
    interactive_host_selection = (
        sys.stdin.isatty()
        and not args.yes
        and not args.host
        and args.plan is None
    )
    if not args.host and args.plan is None and not interactive_host_selection:
        term.step(
            'fail',
            'install host selection required',
            detail=(
                'unattended installs must repeat --host with exact names, pass '
                '--host detected, or supply --plan'
            ),
            stream=sys.stderr,
        )
        term.fix_hint('daecore install --host detected --yes', stream=sys.stderr)
        return 2
    opts = InstallOptions(
        skip=frozenset(args.skip),
        yes=bool(args.yes),
        refresh_templates=bool(args.refresh_templates),
        project_root=args.project_root.resolve(),
        host=tuple(args.host),
        scope=args.scope,
        allow_editable_runtime=bool(args.allow_editable_runtime),
        force_virtualized_fs=bool(args.force_virtualized_fs),
        confirm_detected=bool(args.confirm_detected),
        plan_file=args.plan,
        interactive_host_selection=interactive_host_selection,
        accelerator=str(args.accelerator),
    )
    return run_install(opts)


def run_install(opts: InstallOptions) -> int:
    """Render one connected lifecycle rail around the install orchestrator."""
    with term.lifecycle('daecore install', stream=sys.stdout) as flow:
        rc = _run_install(opts, flow=flow)
        if not flow.finished:
            flow.finish(
                'complete' if rc == 0 else 'failed',
                detail='install exited before final readiness verification',
            )
        return rc


def _run_install(opts: InstallOptions, *, flow) -> int:
    """Resolve, approve, apply, and verify the one-shot install intent DAG.

    Before walking the steps, adopt an orphaned memory bundle (from a prior
    `daecore uninstall`) and probe the canonical encrypted authority so a
    `daecore uninstall && daecore install` round-trip is lossless. Retired
    plaintext store artifacts refuse the install before any partial mutation;
    encrypted schema/key failures remain fail-closed on the store's own open
    path.
    """
    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        recover_uninstall_transaction,
    )

    recovery = recover_uninstall_transaction()
    if recovery.status in {RecoveryStatus.FAILED, RecoveryStatus.PENDING}:
        flow.stage('preflight', 'Checking prior uninstall recovery', detail='refused')
        term.step(
            'fail',
            'install cannot supersede a recovery-required uninstall',
            detail=recovery.reason,
            stream=sys.stderr,
        )
        return 1
    if (
        recovery.applied
        and recovery.status in {RecoveryStatus.RECOVERED, RecoveryStatus.ROLLED_BACK}
    ):
        flow.stage(
            'preflight',
            'Checking prior uninstall recovery',
            detail=recovery.reason,
        )
        term.step(
            'ok',
            'prior uninstall recovery applied',
            detail=recovery.reason,
            persistent=True,
            stream=sys.stdout,
        )

    _print_banner(opts)
    fs_plan = _resolve_fs_install_plan(opts)
    if fs_plan.refusal:
        flow.stage('preflight', 'Checking filesystem safety', detail='refused')
        term.step(
            'fail',
            'filesystem safety preflight refused install',
            detail=fs_plan.refusal.strip(),
            stream=sys.stderr,
        )
        return 1
    flow.stage('preflight', 'Checking filesystem safety', detail='passed')
    # Adopt an orphaned memory bundle (from a prior `daecore uninstall`) BEFORE
    # provisioning. Suppress the ordinary presence banner once adoption has
    # already announced the restore.
    orphan_manifest = _adopt_orphaned_bundle()
    try:
        _detect_and_report_memory_store(quiet=orphan_manifest is not None)
    except Exception as exc:  # noqa: BLE001 - safety preflight fails closed
        flow.stage('preflight', 'Checking memory-store compatibility', detail='refused')
        term.step(
            'fail',
            'memory-store detection failed',
            detail=f'{type(exc).__name__}: {exc}; nothing was changed',
            stream=sys.stderr,
        )
        return 1
    flow.stage('preflight', 'Checking memory-store compatibility', detail='passed')

    runtime_config = _resolve_runtime_config_plan(opts)
    if runtime_config.refusal:
        flow.stage('preflight', 'Validating runtime configuration', detail='refused')
        term.step(
            'fail', 'runtime config preflight failed',
            detail=runtime_config.refusal, stream=sys.stderr,
        )
        return 1
    flow.stage(
        'preflight',
        'Validating runtime configuration',
        detail=f'{runtime_config.config.embedder_model}; authority validated',
    )

    # Resolve the execution profile only when the models lane is selected.
    # The approval preview covers the later side-by-side transition too.
    accelerator_needed = 'models' if 'models' not in opts.skip else None
    accelerator_plan = (
        _resolve_acceleration_plan(opts)
        if accelerator_needed is not None
        else AcceleratorInstallPlan()
    )
    if accelerator_plan.action == 'refused':
        flow.stage(
            'preflight',
            'Resolving execution profile',
            detail=accelerator_plan.notice or 'refused',
        )
        term.step(
            'fail',
            'requested accelerator is not supported on this machine',
            detail=accelerator_plan.notice or '',
            stream=sys.stderr,
        )
        term.fix_hint('daecore install --accelerator auto', stream=sys.stderr)
        return 2
    flow.stage(
        'preflight',
        'Resolving execution profile',
        detail=accelerator_plan.notice or 'cpu profile',
    )

    if opts.interactive_host_selection:
        flow.stage(
            'resolved',
            'Selecting agent hosts',
            detail='space toggles selection · enter confirms',
        )
    setup_plan, setup_error = _resolve_setup_plan(opts)
    if setup_error:
        flow.stage('preflight', 'Checking host setup', detail='refused')
        term.step(
            'fail',
            'setup preflight failed',
            detail=setup_error,
            stream=sys.stderr,
        )
        return 1
    setup_hosts = setup_plan.selected_hosts if setup_plan is not None else ()
    try:
        setup_source_postimages = _approved_setup_source_postimages(setup_plan)
    except ValueError as exc:
        flow.stage('preflight', 'Checking host setup postimages', detail='refused')
        term.step(
            'fail', 'setup preflight failed', detail=str(exc), stream=sys.stderr,
        )
        return 1

    # Native source selection is intentionally separate from binary approval.
    # It is read-only until the whole plan below is approved.
    native_plan = _resolve_native_memory_plan(opts)
    drift_plan = _resolve_drift_audit_plan(opts.project_root)
    workspace_plan = (
        WorkspaceIntakePlan('skipped', opts.project_root, '--skip flag')
        if 'absorb' in opts.skip
        else _resolve_workspace_intake_plan(opts)
    )
    if (
        workspace_plan.status == 'register'
        and workspace_plan.projected_authority_payload is not None
    ):
        import hashlib

        base_payload = runtime_config.authority_payload
        if base_payload is None:
            flow.stage(
                'preflight',
                'Checking configuration authority',
                detail='refused',
            )
            term.step(
                'fail',
                'configuration authority preflight failed',
                detail='approved base authority bytes are unavailable',
                stream=sys.stderr,
            )
            return 1
        projected_hash = hashlib.sha256(
            workspace_plan.projected_authority_payload
        ).hexdigest()
        base_hash = hashlib.sha256(base_payload).hexdigest()
        runtime_config = replace(
            runtime_config,
            approved_postimage_hashes=tuple(dict.fromkeys((
                *runtime_config.approved_postimage_hashes,
                base_hash,
                projected_hash,
            ))),
        )
        workspace_plan = replace(
            workspace_plan,
            intake_authority_existed=True,
            intake_authority_hash=(
                workspace_plan.authority_hash
                if workspace_plan.authority_existed
                else base_hash
            ),
        )
    refresh_plan = None
    if 'refresh' not in opts.skip:
        from daecore.workspace.identity import identify_workspace

        refresh_identity = identify_workspace(opts.project_root)
        refresh_plan = RefreshInstallPlan(
            root=opts.project_root,
            workspace_id=refresh_identity.workspace_id,
            runtime_config=runtime_config,
        )
        refresh_current, refresh_detail = _refresh_install_plan_currentness(
            refresh_plan,
        )
        if refresh_current and setup_source_postimages:
            refresh_current = False
            refresh_detail = 'approved project host files require index reconciliation'
        refresh_plan = replace(
            refresh_plan,
            action='skip-current' if refresh_current else 'refresh',
            detail=refresh_detail,
            approved_source_postimages=setup_source_postimages,
        )
        if refresh_plan.action == 'refresh':
            from daecore.retrieval.indexer import _workspace_refresh_requires_global
            from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
            from daecore.workspace.registry import Registry, load_registry

            registry = load_registry()
            intake_entry = workspace_plan.entry
            if (
                intake_entry is not None
                and workspace_plan.status == 'register'
                and registry.get(intake_entry.workspace_id) is None
            ):
                registry = Registry(
                    workspaces=(*registry.workspaces, intake_entry),
                    registry_version=registry.registry_version,
                )
            target_entry = registry.get(refresh_identity.workspace_id)
            if target_entry is not None:
                projected_config = _runtime_config_for_registry(runtime_config, registry)
                global_build = _workspace_refresh_requires_global(
                    projected_config,
                    registry,
                    refresh_identity.workspace_id,
                )
                if not global_build and target_entry.disabled:
                    # A scoped refresh for a disabled workspace would be
                    # refused by the build core; skip the refresh leg rather
                    # than freeze a root the operator turned off. (The
                    # dispatch fence normally refuses earlier via the mirror;
                    # this covers mirror drift. A due GLOBAL rebuild still
                    # runs below — its enabled-only freeze excludes the
                    # disabled target on its own.)
                    term.step(
                        'skip',
                        'index refresh skipped',
                        detail=(
                            f'workspace {target_entry.display_name} is '
                            f'disabled — re-enable with `daecore enable '
                            f'{target_entry.display_name}` and run '
                            f'`daecore refresh`'
                        ),
                        stream=sys.stderr,
                    )
                    target_entry = None
            if target_entry is not None:
                # A global refresh freezes sources for ENABLED workspaces only:
                # the build excludes disabled ones, and resolving a disabled
                # (possibly broken or unplugged) root here would walk it — and
                # fail the whole install — for a workspace that contributes
                # nothing to the published generation.
                workspace_ids = tuple(
                    entry.workspace_id
                    for entry in (
                        registry.enabled_workspaces()
                        if global_build
                        else (target_entry,)
                    )
                )
                try:
                    with term.task(
                        'Freezing approved refresh sources',
                        stream=sys.stderr,
                    ):
                        frozen_inputs = resolve_frozen_refresh_inputs(
                            registry,
                            workspace_ids,
                            embedder_model=projected_config.embedder_model,
                            authority_payload=(
                                workspace_plan.projected_authority_payload
                                if workspace_plan.status == 'register'
                                else runtime_config.authority_payload
                            ),
                        )
                except Exception as exc:  # noqa: BLE001 - approval must fail closed
                    flow.stage(
                        'preflight',
                        'Verifying refresh source snapshot',
                        detail='refused',
                    )
                    term.step(
                        'fail',
                        'refresh source snapshot failed',
                        detail=f'{type(exc).__name__}: {exc}',
                        stream=sys.stderr,
                    )
                    return 1
                refresh_plan = replace(
                    refresh_plan,
                    registry=registry,
                    workspace_configs=tuple(frozen_inputs.workspace_configs.items()),
                    frozen_inputs=frozen_inputs,
                    build_mode='global' if global_build else 'scoped',
                    detail=(
                        f'{refresh_plan.detail}; frozen {len(workspace_ids)} '
                        f'workspace source plan(s)'
                    ),
                )
    resolved_opts = replace(opts, host=setup_hosts)
    selected_steps = tuple(name for name in STEP_NAMES if name not in opts.skip)
    nodes: tuple[str, ...] = ('filesystem', 'native-memory', 'drift-audit')
    nodes += tuple(
        name
        for name in selected_steps
        if name != 'doctor'
    )
    nodes += ('daemon+mcp',)
    if 'doctor' in selected_steps:
        nodes += ('doctor',)
    dependencies = _freeze_install_dependencies(nodes)
    plan = InstallPlan(
        options=resolved_opts,
        fs=fs_plan,
        runtime_config=runtime_config,
        accelerator=accelerator_plan,
        native_memory=native_plan,
        drift_audit=drift_plan,
        orphan_manifest=orphan_manifest,
        setup=setup_plan,
        setup_hosts=setup_hosts,
        workspace_intake=workspace_plan,
        refresh=refresh_plan,
        nodes=nodes,
        dependencies=dependencies,
    )
    flow.stage(
        'resolved',
        'Resolved install intent',
        detail=f'{len(nodes)} nodes; {len(setup_hosts)} hosts; '
               f'{len(native_plan.selected)} native sources',
    )
    _print_install_plan(plan)
    flow.stage(
        'approval',
        'Approval',
        detail='--yes' if opts.yes else 'interactive confirmation',
    )
    approved, approval_rc = _approve_install_plan(plan)
    if not approved:
        _cleanup_install_refresh_inputs(plan)
        flow.finish('interrupted', detail='operator approval not granted')
        return approval_rc
    flow.approval_granted(
        detail='--yes approval recorded' if opts.yes else 'interactive approval granted',
    )

    # No mutation is allowed above this boundary. Interactive approval and
    # --yes both flow through the exact same frozen plan below.
    config_stale = _validate_runtime_config_plan(plan.runtime_config)
    if config_stale:
        detail = config_stale
        term.step(
            'fail',
            'approved install plan is stale',
            detail=f'{detail}; install made no changes',
            stream=sys.stderr,
        )
        flow.finish(
            'failed',
            detail='approved install plan no longer matches disk; nothing changed',
        )
        _cleanup_install_refresh_inputs(plan)
        return 1
    workspace_stale = _validate_workspace_intake_plan(plan.workspace_intake)
    if workspace_stale:
        term.step(
            'fail',
            'approved workspace intake is stale',
            detail=f'{workspace_stale}; install made no changes',
            stream=sys.stderr,
        )
        flow.finish(
            'failed',
            detail='approved workspace intake no longer matches disk; nothing changed',
        )
        _cleanup_install_refresh_inputs(plan)
        return 1
    if plan.setup is not None:
        from daecore.setup.cli import validate_setup_plan

        setup_stale = validate_setup_plan(plan.setup)
        if setup_stale:
            term.step(
                'fail',
                'approved setup subplan is stale',
                detail=f'{setup_stale}; install made no changes',
                stream=sys.stderr,
            )
            flow.finish(
                'failed',
                detail='approved host plan no longer matches disk; nothing changed',
            )
            _cleanup_install_refresh_inputs(plan)
            return 1
    flow.stage('apply', 'Applying approved plan', detail='unchanged intent DAG')
    authority_rc = _apply_authority_install_plan(plan.runtime_config)
    if authority_rc != 0:
        flow.finish('failed', detail='configuration authority was not provisioned')
        _cleanup_install_refresh_inputs(plan)
        return 1
    # The notice is already on the preflight stage and in the printed plan;
    # install applies nothing here, so a third rendering says nothing new.
    results: list[StepResult] = []
    fs_rc = _apply_fs_install_plan(plan.fs)
    results.append(StepResult(
        name='filesystem',
        status='ok' if fs_rc is None else 'failed',
        rc=0 if fs_rc is None else fs_rc,
    ))
    if fs_rc is not None:
        _cleanup_install_refresh_inputs(plan)
        return 1
    native_outcome = _apply_native_memory_plan(
        plan.native_memory,
        project_root=plan.options.project_root,
    )
    results.append(StepResult(
        name='native-memory',
        status=(
            'ok'
            if native_outcome is None or native_outcome.ok
            else 'failed'
        ),
        rc=0 if native_outcome is None or native_outcome.ok else 1,
        note=native_outcome.detail if native_outcome is not None else '',
    ))
    drift_outcome = _apply_drift_audit_plan(
        plan.options.project_root,
        plan.drift_audit,
    )
    results.append(StepResult(
        name='drift-audit',
        status=(
            'ok'
            if drift_outcome is None or drift_outcome.ok
            else 'advisory'
        ),
        note=drift_outcome.detail if drift_outcome is not None else '',
    ))

    approved_opts = replace(plan.options, yes=True)
    from daecore.cli import exit_codes

    def execute_step(name: str) -> StepResult:
        _print_step_header(name)
        acceleration_note: str | None = None
        try:
            if name == 'models':
                # A runtime replacement cannot change this already-running
                # Python process. Prepare the safe current profile first, then
                # perform any required side-by-side acceleration after setup,
                # intake, and refresh have finished. The candidate prepares
                # its own exact models before it can activate. A record-only
                # profile is published only after this preparation returns an
                # accepted ready/degraded verdict; a hard model failure must
                # not leave a success-shaped profile record behind.
                rc = _apply_models_install_plan(plan.runtime_config)
                if (
                    plan.accelerator.action not in ('activate', 'unfinished')
                    and rc in (0, exit_codes.PARTIAL)
                ):
                    acceleration_note = _apply_acceleration_install_plan(
                        plan.accelerator, plan.runtime_config,
                    )
            elif name == 'absorb':
                rc = _apply_workspace_intake_plan(plan.workspace_intake)
            elif name == 'setup':
                rc = _apply_resolved_setup_plan(
                    plan.setup,
                    allow_completed_uninstall=True,
                )
            elif name == 'refresh':
                rc = _apply_refresh_install_plan(plan.refresh, approved_opts)
            elif name == 'doctor':
                rc = _apply_doctor_install_plan(
                    approved_opts,
                    plan.runtime_config,
                )
            else:
                raise ValueError(f'unknown install step {name!r}')
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        except Exception as exc:  # noqa: BLE001 — surface anything as a step failure
            term.step(
                'fail',
                f'step {name!r} raised',
                detail=str(exc),
                stream=sys.stderr,
            )
            return StepResult(name=name, status='failed', rc=1, note=str(exc))
        if name == 'models' and acceleration_note is not None and rc in (
            0, exit_codes.PARTIAL,
        ):
            # Core installation completed on the CPU floor, but the resolved
            # accelerated profile did not: the whole install reports partial
            # — automation must be able to distinguish this from a fully
            # ready accelerated installation — and the note names the one
            # exact repair command.
            return StepResult(
                name=name,
                status='unfinished',
                rc=0,
                note=acceleration_note,
            )
        if name == 'models' and rc == exit_codes.PARTIAL:
            # PARTIAL (4) is the preparation command's documented supported
            # degradation (no reranker accelerator, classifier unstageable):
            # search serves fusion order and stamping stays deterministic.
            # The embedder — the only bundle later steps require — verified,
            # so dependants proceed and the note carries the honest state.
            return StepResult(
                name=name,
                status='advisory',
                rc=0,
                note='degraded: a documented model fallback is in effect',
            )
        if name == 'setup' and rc == 0:
            preserved, refused = _install_setup_unmet_postconditions(plan.setup)
            if refused:
                return StepResult(
                    name=name,
                    status='failed',
                    rc=1,
                    note=(
                        'selected host targets were refused because ownership '
                        f'could not be proven: {", ".join(refused)}'
                    ),
                )
            if preserved:
                return StepResult(
                    name=name,
                    status='skipped',
                    rc=4,
                    note=(
                        'approved preservation of customized host content: '
                        f'{", ".join(preserved)}; rerun with --refresh-templates'
                    ),
                )
        return StepResult(
            name=name,
            status='ok' if rc == 0 else 'failed',
            rc=rc,
        )

    # Doctor is deliberately delayed until after the daemon + MCP proof so it
    # checks the final live topology rather than a pre-start intermediate state.
    for name in (step for step in STEP_NAMES if step != 'doctor'):
        if name in opts.skip:
            results.append(StepResult(name=name, status='skipped',
                                       note='--skip flag'))
            _print_step_skipped(name)
            continue
        blockers = _blocked_install_dependencies(plan, name, results)
        if blockers:
            detail = f'blocked by prerequisite: {", ".join(blockers)}'
            results.append(StepResult(
                name=name,
                status='blocked',
                rc=1,
                note=detail,
            ))
            _print_step_blocked(name, blockers)
            continue
        results.append(execute_step(name))

    if (
        'models' not in opts.skip
        and plan.accelerator.action in ('activate', 'unfinished')
        and not any(result.status in {'failed', 'blocked'} for result in results)
    ):
        acceleration_note = _apply_acceleration_install_plan(
            plan.accelerator, plan.runtime_config,
        )
        if acceleration_note is not None:
            for index, result in enumerate(results):
                if result.name == 'models':
                    results[index] = StepResult(
                        name='models',
                        status='unfinished',
                        rc=0,
                        note=acceleration_note,
                    )
                    break

    install_transaction_id, tombstone_error = _install_tombstone_for_readiness()
    if 'doctor' not in opts.skip:
        flow.stage(
            'verify',
            'Verifying live readiness',
            detail='daemon -> MCP -> doctor',
        )

    dependency_blockers = list(
        _blocked_install_dependencies(plan, 'daemon+mcp', results)
    )
    requested_skips = [
        result.name for result in results if result.status == 'skipped'
    ]
    if 'doctor' in opts.skip:
        requested_skips.append('doctor')
    if dependency_blockers or requested_skips or tombstone_error is not None:
        reasons: list[str] = []
        if dependency_blockers:
            reasons.append(
                'blocked by prerequisite: '
                f'{", ".join(dependency_blockers)}'
            )
        if requested_skips:
            reasons.append(
                'live readiness withheld by requested skip: '
                f'{", ".join(requested_skips)}'
            )
        if tombstone_error is not None:
            reasons.append('blocked by uninstall recovery')
        detail = '; '.join(reasons)
        results.append(StepResult(
            name='daemon+mcp',
            status='blocked',
            rc=1,
            note=detail,
        ))
        term.step('skip', 'daemon+mcp', detail=detail, stream=sys.stdout)
    if 'doctor' in opts.skip:
        results.append(StepResult(name='doctor', status='skipped', note='--skip flag'))
        _print_step_skipped('doctor')

    readiness = (
        InstallReadiness(
            'failed',
            False,
            1,
            tombstone_error,
            _install_retry_command(plan.options),
        )
        if tombstone_error is not None
        else _verify_install_readiness(
            plan.options,
            results,
            corpus_applicable=_install_corpus_applicability(plan),
            runtime_config=plan.runtime_config,
            install_transaction_id=install_transaction_id,
        )
    )
    if not any(result.name == 'daemon+mcp' for result in results):
        daemon_ok = (
            readiness.status in {'ready', 'memory-ready'}
            and readiness.verified
            and readiness.exit_code == 0
        )
        if daemon_ok or (readiness.status == 'partial' and readiness.verified):
            # An unfinished-acceleration partial still carries a COMPLETE
            # daemon + MCP proof (readiness only downgrades the verdict), so
            # the node records the truth: the daemon verified.
            daemon_status, daemon_rc = 'ok', 0
        elif readiness.status == 'partial':
            # Live readiness was withheld, not disproven (a requested skip),
            # so the node records the withheld state and the install exits
            # PARTIAL — a 'failed' record here would collapse the
            # automation-visible distinction between partial and a
            # required-stage failure.
            daemon_status, daemon_rc = 'blocked', 1
        else:
            daemon_status, daemon_rc = 'failed', 1
        results.append(StepResult(
            name='daemon+mcp',
            status=daemon_status,
            rc=daemon_rc,
            note=readiness.detail,
        ))

    if 'doctor' not in opts.skip:
        if readiness.status in {'ready', 'memory-ready'} and readiness.exit_code == 0:
            doctor_blockers = _blocked_install_dependencies(
                plan,
                'doctor',
                results,
            )
            if doctor_blockers:
                doctor_result = StepResult(
                    name='doctor',
                    status='blocked',
                    rc=1,
                    note=(
                        'blocked by prerequisite: '
                        f'{", ".join(doctor_blockers)}'
                    ),
                )
                _print_step_blocked('doctor', doctor_blockers)
            else:
                doctor_result = execute_step('doctor')
        else:
            doctor_result = StepResult(
                name='doctor',
                status='blocked',
                rc=1,
                note=f'blocked by live readiness: {readiness.status}',
            )
            _print_step_blocked('doctor', ('daemon+mcp',))
        results.append(doctor_result)
        if doctor_result.status == 'failed':
            readiness = InstallReadiness(
                'failed',
                False,
                1,
                f'doctor exited {doctor_result.rc}; readiness not established',
                'daecore doctor',
            )

    finalization = _finalize_orphaned_bundle(orphan_manifest, readiness)
    if finalization is not None and not finalization.ok:
        readiness = InstallReadiness(
            'failed',
            readiness.verified,
            1,
            f'live readiness verified, but {finalization.detail}',
            _install_retry_command(plan.options),
        )
    if (
        install_transaction_id is not None
        and readiness.status in {'ready', 'memory-ready'}
        and readiness.exit_code == 0
    ):
        tombstone_error = _release_uninstall_tombstone_after_readiness(
            install_transaction_id,
        )
        if tombstone_error is not None:
            readiness = InstallReadiness(
                'failed',
                readiness.verified,
                1,
                tombstone_error,
                _install_retry_command(plan.options),
            )
    host_activations = _build_host_activation_receipts(plan.setup, results)
    _print_summary(
        plan.options,
        results,
        readiness,
        render_verdict=False,
        host_activations=host_activations,
    )
    if readiness.status in {'ready', 'memory-ready'} and readiness.exit_code == 0:
        with term.suspend_live_output(stream=sys.stdout):
            term.brand_banner(
                tagline=(
                    'ready for agent sessions'
                    if readiness.status == 'ready'
                    else 'memory ready'
                ),
                stream=sys.stdout,
            )
    flow.finish(readiness.status, detail=readiness.detail)
    _cleanup_install_refresh_inputs(plan)
    if any(r.status == 'failed' for r in results):
        return 1
    return readiness.exit_code


def _print_banner(opts: InstallOptions) -> None:
    rows = [
        ('project root', str(opts.project_root)),
        ('steps', ', '.join(s for s in STEP_NAMES if s not in opts.skip)),
    ]
    if opts.skip:
        rows.append(('skipping', ', '.join(sorted(opts.skip))))
    term.panel('context', rows, stream=sys.stdout)
    # `language:` substring is load-bearing for the default-language disclosure.
    term.step(
        'info',
        'language: English-focused retrieval by default',
        detail='Alibaba-NLP/gte-modernbert-base + daecore/gte-reranker-modernbert · '
               'set a multilingual model config for non-English corpora',
        stream=sys.stdout,
    )


def _print_step_header(name: str) -> None:
    # A lightweight step marker, not a second banner: the wordmark banner owns
    # the one header for the whole command (the house one-header-per-verb
    # style); each step is a `[name]` line above its delegated output. Install
    # deliberately does not use `term.section` — that renders a titled band
    # with a rule, which is for grouping many rows (doctor's checklist), not
    # for introducing a single step's output.
    term.step('info', f'[{name}]', stream=sys.stdout)


def _print_step_skipped(name: str) -> None:
    term.step('skip', name, detail='--skip flag', stream=sys.stdout)


def _print_step_blocked(name: str, blockers: tuple[str, ...]) -> None:
    term.step(
        'skip',
        name,
        detail=f'blocked by prerequisite: {", ".join(blockers)}',
        stream=sys.stdout,
    )


_HOST_ACTIVATION_LABELS = {
    'claude': 'Claude Code',
    'codex': 'Codex CLI',
    'cursor': 'Cursor',
    'agents_md': 'AGENTS.md',
    'claude_md': 'CLAUDE.md',
    'copilot': 'GitHub Copilot',
}

_HOST_NEW_SESSION_ACTIONS = {
    'claude': 'start a new Claude Code session',
    'codex': 'start a new Codex CLI session',
    'cursor': 'start a new Cursor session',
    'agents_md': 'start a new agent session in this workspace',
    'claude_md': 'start a new Claude Code session in this workspace',
    'copilot': 'start a new GitHub Copilot chat in this workspace',
}

_ACTIVE_HOST_EVIDENCE_CLASSES = frozenset({
    'host_session_probe',
    'host_runtime_receipt',
})


def _host_plan_changes_configuration(setup_plan: Any, host_plan: Any) -> bool:
    """Return whether successful apply changes startup-loaded host content."""
    from daecore.setup.merge import MergeAction

    changed_actions = {
        MergeAction.CREATE,
        MergeAction.MERGE_SECTION,
        MergeAction.MERGE_KEYS,
        MergeAction.STALE_REFRESH,
    }
    if any(item.merge_plan.action in changed_actions for item in host_plan.items):
        return True
    return bool(
        (setup_plan.options.refresh_templates or setup_plan.options.force)
        and any(
            item.merge_plan.action is MergeAction.CUSTOMIZED
            for item in host_plan.items
        )
    )


def _build_host_activation_receipts(
    setup_plan: Any | None,
    results: list[StepResult],
    *,
    host_evidence: dict[str, HostActivationEvidence] | None = None,
) -> tuple[HostActivationReceipt, ...]:
    """Build one truthful activation facet per selected setup host.

    The setup plan indicates whether startup-loaded configuration changed; it
    does not indicate whether an external IDE or agent session reloaded it.
    Only an explicit host-owned evidence class can establish ``active``.
    """
    if setup_plan is None:
        return ()
    evidence_by_host = host_evidence or {}
    setup_result = next(
        (result for result in results if result.name == 'setup'),
        None,
    )
    receipts: list[HostActivationReceipt] = []
    for host_plan in setup_plan.host_plans:
        if not host_plan.enabled:
            continue
        host = host_plan.host
        session_action = _HOST_NEW_SESSION_ACTIONS.get(
            host,
            f'start a new {host} session',
        )
        evidence = evidence_by_host.get(host)
        if (
            evidence is not None
            and evidence.evidence_class in _ACTIVE_HOST_EVIDENCE_CLASSES
            and evidence.detail.strip()
        ):
            receipts.append(HostActivationReceipt(
                host=host,
                activation='active',
                evidence_class=evidence.evidence_class,
                next_action='none',
            ))
            continue
        if setup_result is None or setup_result.status != 'ok':
            customized_preserved = bool(
                setup_result is not None
                and setup_result.status == 'skipped'
                and '--refresh-templates' in setup_result.note
            )
            receipts.append(HostActivationReceipt(
                host=host,
                activation='unknown',
                evidence_class=(
                    'customized_content_preserved'
                    if customized_preserved
                    else 'setup_failed'
                    if setup_result is not None and setup_result.status == 'failed'
                    else 'setup_not_applied'
                ),
                next_action=(
                    f'run `daecore install --host {host} --refresh-templates`'
                    if customized_preserved
                    else f'rerun `daecore install --host {host}`'
                ),
            ))
            continue
        if _host_plan_changes_configuration(setup_plan, host_plan):
            receipts.append(HostActivationReceipt(
                host=host,
                activation='restart_required',
                evidence_class='configuration_changed',
                next_action=session_action,
            ))
            continue
        receipts.append(HostActivationReceipt(
            host=host,
            activation='unknown',
            evidence_class='host_session_unobserved',
            next_action=f'{session_action} and verify Daecore tools',
        ))
    return tuple(receipts)


def _print_host_activation_receipts(
    receipts: tuple[HostActivationReceipt, ...],
) -> None:
    """Render a compact, evidence-labelled host activation receipt."""
    if not receipts:
        return
    term.step('info', 'host activation', stream=sys.stdout)
    status_by_activation = {
        'active': 'ok',
        'restart_required': 'warn',
        'unknown': 'info',
    }
    for receipt in receipts:
        label = _HOST_ACTIVATION_LABELS.get(receipt.host, receipt.host)
        term.step(
            status_by_activation.get(receipt.activation, 'info'),
            label,
            detail=(
                f'{receipt.activation} · {receipt.evidence_class} · '
                f'{receipt.next_action}'
            ),
            persistent=True,
            stream=sys.stdout,
        )


def _print_summary(
    opts: InstallOptions,
    results: list[StepResult],
    readiness: InstallReadiness,
    *,
    render_verdict: bool = True,
    host_activations: tuple[HostActivationReceipt, ...] = (),
) -> None:
    # No second banner — the wordmark banner owns the only header. A light step
    # marker introduces the consolidated roll-up; the `✔`/`✗` summary footer
    # below closes the command.
    term.step('info', 'install summary', stream=sys.stdout)
    _status_map = {
        'ok': 'ok',
        'advisory': 'warn',
        'unfinished': 'warn',
        'skipped': 'skip',
        'blocked': 'skip',
        'failed': 'fail',
    }
    for r in results:
        term.step(
            _status_map.get(r.status, 'info'),
            r.name,
            detail=(r.note or None),
            stream=sys.stdout,
        )
    _print_host_activation_receipts(host_activations)
    failed = [r for r in results if r.status == 'failed']
    if failed or readiness.exit_code:
        if render_verdict:
            term.summary(
                f'partial — {readiness.detail}',
                ok=False,
                stream=sys.stdout,
            )
        if readiness.retry_command:
            term.fix_hint(readiness.retry_command, stream=sys.stdout)
    elif readiness.status == 'partial':
        if render_verdict:
            term.summary(f'partial — {readiness.detail}', stream=sys.stdout)
    elif readiness.status == 'memory-ready':
        if render_verdict:
            term.summary(f'memory-ready — {readiness.detail}', stream=sys.stdout)
        term.step(
            'info',
            'next',
            detail='add indexable workspace docs, then run `daecore refresh`',
            persistent=True,
            stream=sys.stdout,
        )
    else:
        if render_verdict:
            term.summary(
                f'ready — {readiness.detail}',
                stream=sys.stdout,
            )
        if 'setup' not in opts.skip:
            term.step(
                'info',
                'host session',
                detail='restart only already-open agent sessions to load changed MCP config',
                persistent=True,
                stream=sys.stdout,
            )
