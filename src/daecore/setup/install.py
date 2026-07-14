"""One-shot bootstrap: `daecore install` runs the full new-workspace flow.

Orchestrates the six individual verbs (init → warm → setup → absorb →
refresh → doctor) so the repeatable package bootstrap reaches a working,
agent-wired, indexed workspace with a single workspace command. Each step is
delegated to the corresponding `cmd_*` handler so power users running
the verbs individually see the same behaviour.

Idempotent: re-running on an already-configured workspace re-checks
each step, only acting when something has drifted. Failures in earlier
steps don't auto-abort later ones — the orchestrator reports a
summary and exits 1 if any required step failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import envconf, term
from daecore.observability.rotate import append_with_rotation as _rotate_append
from daecore.paths import home
from daecore.setup.fs_probe import (
    detect_virtualized_path,
    write_virtualization_ack,
)

# Steps and their default skip flags. Ordering matters — earlier steps
# create state that later steps consume (init → workspace config ack; warm →
# embedder cache; setup → host hooks; absorb → register cwd as workspace #1;
# refresh → build the registered workspace's index; doctor reads everything
# above to verify). `absorb` must precede `refresh`: registration is what makes
# the --rebuild-global refresh have a workspace to build.
STEP_NAMES = ('init', 'warm', 'setup', 'absorb', 'refresh', 'doctor')
_CMD_WARM_REQUIRED_ATTRS = ('config',)
_CMD_REFRESH_REQUIRED_ATTRS = (
    'full',
    'dry_run',
    'verbose',
    'config',
    'delta',
    'sources',
)
_CMD_DOCTOR_REQUIRED_ATTRS = ('json', 'config')
_REFRESH_WORKSPACE_ID_ENV = 'DAECORE_REFRESH_WORKSPACE_ID'
_INSTALL_CONFIG_FINGERPRINT_ENV = 'DAECORE_INSTALL_CONFIG_FINGERPRINT'


def probe_path_safety(path: Path):
    """Lazy test seam for the active-store filesystem probe."""
    from daecore.storage.fs_safety import probe_path_safety as _probe

    return _probe(path)


@dataclass(frozen=True)
class InstallOptions:
    """Resolved flags for one `daecore install` run."""

    skip: frozenset[str]
    yes: bool
    refresh_templates: bool
    project_root: Path
    config_path: Path | None
    host: tuple[str, ...]
    scope: str | None
    allow_editable_runtime: bool = False
    force_virtualized_fs: bool = False
    confirm_detected: bool = False
    plan_file: Path | None = None
    interactive_host_selection: bool = False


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
    memory_ok: bool = False
    error: str | None = None

    @property
    def verified(self) -> bool:
        return (
            self.initialized
            and not self.missing_tools
            and not self.unexpected_tools
            and self.health_ok
            and self.memory_ok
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
class AcceleratorApplyOutcome:
    """Approved runtime-remediation result and cold-step execution posture."""

    ok: bool
    fresh_runtime_required: bool = False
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
    """Read-only accelerator decision frozen into the install intent."""

    runtime_plan: Any | None = None
    notice: str | None = None
    refusal: str | None = None


@dataclass(frozen=True)
class InitInstallPlan:
    """Exact daecore.toml acknowledgement/backup action."""

    path: Path
    action: str
    expected_exists: bool
    expected_hash: str | None
    backup_path: Path | None = None
    detail: str = ''
    refusal: str | None = None


@dataclass(frozen=True)
class RuntimeConfigPlan:
    """Frozen model/source configuration consumed by warm and refresh."""

    config: Any | None = None
    source_path: Path | None = None
    source_exists: bool = False
    source_hash: str | None = None
    ambient_config: Path | None = None
    embed_env: str | None = None
    reranker_env: str | None = None
    fingerprint: str | None = None
    refusal: str | None = None


@dataclass(frozen=True)
class WorkspaceIntakePlan:
    """Read-only workspace registration decision bounded to one root."""

    status: str
    root: Path
    detail: str
    entry: Any | None = None


@dataclass(frozen=True)
class RefreshInstallPlan:
    """Approved single-workspace refresh blast-radius ceiling."""

    root: Path
    workspace_id: str
    runtime_config: RuntimeConfigPlan
    registry: Any | None = None
    workspace_configs: tuple[tuple[str, Any], ...] = ()
    frozen_inputs: Any | None = None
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
    init: InitInstallPlan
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
    'init': (),
    'accelerator': ('init',),
    'filesystem': ('init',),
    'native-memory': ('filesystem',),
    'drift-audit': ('filesystem',),
    'warm': ('init', 'accelerator', 'filesystem'),
    'setup': ('init', 'filesystem'),
    'absorb': ('init', 'filesystem'),
    'refresh': ('warm', 'absorb'),
    'daemon+mcp': ('warm', 'setup', 'absorb', 'refresh', 'native-memory'),
    'doctor': ('daemon+mcp',),
}


def _freeze_install_dependencies(
    nodes: tuple[str, ...],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Freeze only edges whose endpoints exist in this selected plan."""
    selected = set(nodes)
    return tuple(
        (
            node,
            tuple(
                dependency
                for dependency in _INSTALL_NODE_DEPENDENCIES.get(node, ())
                if dependency in selected
            ),
        )
        for node in nodes
    )


def _blocked_install_dependencies(
    plan: InstallPlan,
    node: str,
    results: list[StepResult],
) -> tuple[str, ...]:
    """Return selected prerequisites that did not complete successfully."""
    observed = {result.name: result.status for result in results}
    return tuple(
        dependency
        for dependency in plan.dependency_map.get(node, ())
        if observed.get(dependency) != 'ok'
    )


def _install_setup_unmet_postconditions(
    setup_plan: Any | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (approved_preserves, unsafe_refusals) for selected host files."""
    if setup_plan is None:
        return (), ()
    from daecore.setup.merge import MergeAction

    preserved: list[str] = []
    refused: list[str] = []
    for host_plan in setup_plan.host_plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            target = str(getattr(
                item,
                'target_path',
                getattr(item.merge_plan, 'target_path', '(unknown target)'),
            ))
            if action is MergeAction.ORPHAN_FILE_NO_MARKER:
                refused.append(target)
            elif (
                action is MergeAction.CUSTOMIZED
                and not (
                    setup_plan.options.refresh_templates
                    or setup_plan.options.force
                )
            ):
                preserved.append(target)
    return tuple(preserved), tuple(refused)


def build_parser() -> argparse.ArgumentParser:
    """Argparse surface for `daecore install`. Reused by tests + delegate."""
    from daecore.cli.help_screens import DesignedVerbParser

    p = DesignedVerbParser(
        prog='daecore install',
        description=(
            'Bootstrap a working Daecore install in one shot -- '
            'init, warm, setup, absorb, refresh, doctor.'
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
    p.add_argument('--config', type=Path, help='Path to daecore.toml.')
    p.add_argument(
        '--check-records',
        action='store_true',
        help=(
            'Scan ~/.daecore/memory/records.jsonl for flagged records '
            '(_daecore_scanner_flagged=true) and unscanned records '
            '(_daecore_scanner_unavailable=true). Exits 0 when none found, 1 if any.'
        ),
    )
    return p


def _count_flagged_records() -> int:
    """Count records in records.jsonl carrying a scanner-flagged verdict.

    Checks both the top-level `_daecore_scanner_flagged` and the persisted
    `metadata.scanner_flagged` field. The latter is the canonical durable
    location after the write-queue drain path persists scanner verdicts;
    the top-level check preserves compatibility with any records written
    before the field moved into metadata.
    """
    _mem_home = envconf.get('DAECORE_MEMORY_HOME')
    records_path = (
        Path(_mem_home).expanduser() / 'records.jsonl'
        if _mem_home
        else home() / 'memory' / 'records.jsonl'
    )
    if not records_path.exists():
        return 0
    count = 0
    try:
        for line in records_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get('_daecore_scanner_flagged') is True:
                    count += 1
                    continue
                meta = obj.get('metadata') if isinstance(obj.get('metadata'), dict) else None
                if meta and meta.get('scanner_flagged') is True:
                    count += 1
            except json.JSONDecodeError:
                pass
    except OSError:
        pass
    return count


def _count_unavailable_records() -> int:
    """Count records in records.jsonl written while the scanner was unavailable.

    Checks both the top-level `_daecore_scanner_unavailable` and the persisted
    `metadata.scanner_unavailable` field. The top-level marker is set by
    server.py:remember() on ImportError; the metadata field is the canonical
    durable form written by the write-queue drain path. Both are checked for
    compatibility with records written before the field moved into metadata.
    """
    _mem_home = envconf.get('DAECORE_MEMORY_HOME')
    records_path = (
        Path(_mem_home).expanduser() / 'records.jsonl'
        if _mem_home
        else home() / 'memory' / 'records.jsonl'
    )
    if not records_path.exists():
        return 0
    count = 0
    try:
        for line in records_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get('_daecore_scanner_unavailable') is True:
                    count += 1
                    continue
                meta = obj.get('metadata') if isinstance(obj.get('metadata'), dict) else None
                if meta and meta.get('scanner_unavailable') is True:
                    count += 1
            except json.JSONDecodeError:
                pass
    except OSError:
        pass
    return count


def cmd_check_records(argv: list[str] | None = None) -> int:
    """Scan records.jsonl for scanner-flagged and scanner-unavailable entries.

    Exits 0 when neither flagged nor unscanned records are found, 1 if any
    are found. Unscanned records were admitted while the security extras were
    not installed; they carry `_daecore_scanner_unavailable` / `metadata.scanner_unavailable`.
    """
    flagged = _count_flagged_records()
    unavailable = _count_unavailable_records()
    if flagged == 0 and unavailable == 0:
        term.step(
            'ok',
            'check-records',
            detail='0 flagged records, 0 unscanned records -- OK',
            stream=sys.stdout,
        )
        return 0
    parts = []
    if flagged:
        parts.append(f'{flagged} flagged record(s) found — review ~/.daecore/quarantine/')
    if unavailable:
        parts.append(
            f'{unavailable} unscanned record(s) found — install security extras '
            'and re-index or re-remember affected content'
        )
    term.step(
        'warn',
        'check-records',
        detail=f'{"; ".join(parts)}.',
        stream=sys.stdout,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry — parses argv and runs the orchestrator."""
    args = build_parser().parse_args(argv)
    if args.check_records:
        return cmd_check_records()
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
        config_path=args.config,
        host=tuple(args.host),
        scope=args.scope,
        allow_editable_runtime=bool(args.allow_editable_runtime),
        force_virtualized_fs=bool(args.force_virtualized_fs),
        confirm_detected=bool(args.confirm_detected),
        plan_file=args.plan,
        interactive_host_selection=interactive_host_selection,
    )
    return run_install(opts)


def _resolve_setup_plan(opts: InstallOptions) -> tuple[Any | None, str | None]:
    """Freeze install-time setup targets, payloads, relay, and migration actions."""
    if 'setup' in opts.skip:
        return None, None
    try:
        from daecore.setup.cli import (
            CliOptions,
            resolve_setup_plan,
        )

        resolved = resolve_setup_plan(
            CliOptions(
                hosts=opts.host,
                plan_file=opts.plan_file,
                dry_run=False,
                yes=True,
                force=False,
                refresh_templates=opts.refresh_templates,
                check=False,
                emit_plan=False,
                scope=opts.scope,
                project_root=opts.project_root,
                config_path=opts.config_path,
                interactive=opts.interactive_host_selection,
                prompt_on_tty=False,
                allow_editable_runtime=opts.allow_editable_runtime,
            ),
            connected=True,
        )
        if isinstance(resolved, int):
            return None, f'setup plan resolution exited {resolved}'
        return resolved, None
    except Exception as exc:  # noqa: BLE001 - preflight becomes a refusal
        return None, f'{type(exc).__name__}: {exc}'


def _resolve_setup_hosts(opts: InstallOptions) -> tuple[tuple[str, ...], str | None]:
    """Compatibility projection of the concrete install-time setup plan."""
    resolved, error = _resolve_setup_plan(opts)
    if error or resolved is None:
        return (), error
    return resolved.selected_hosts, None


def _print_install_plan(plan: InstallPlan) -> None:
    """Render the frozen choices, blast-radius ceilings, and postconditions."""
    selected_sources = plan.native_memory.selected
    rows: list[tuple[str, str]] = [
        ('steps', ' -> '.join(plan.nodes) if plan.nodes else '(none)'),
        (
            'workspace config',
            f'{plan.init.action}: {plan.init.path}',
        ),
        (
            'models',
            f'{plan.runtime_config.config.embedder_model} / '
            f'{plan.runtime_config.config.reranker_model}',
        ),
        (
            'source ceiling',
            f'{len(plan.runtime_config.config.sources)} configured rule(s)',
        ),
        ('hosts', ', '.join(plan.setup_hosts) if plan.setup_hosts else '(none)'),
        (
            'host actions',
            f'{plan.setup.write_count} concrete target(s)'
            if plan.setup is not None
            else '(none)',
        ),
        ('scope', plan.options.scope or 'documented host defaults'),
        (
            'accelerator',
            (
                f'install {getattr(plan.accelerator.runtime_plan, "package", "recommended runtime")}'
                if plan.accelerator.runtime_plan is not None
                else 'current runtime retained'
            ),
        ),
        ('native memory', f'{len(selected_sources)} selected source(s)'),
        (
            'workspace intake',
            f'{plan.workspace_intake.status}: {plan.workspace_intake.detail}',
        ),
        (
            'refresh target',
            (
                f'{plan.refresh.workspace_id} ({plan.refresh.root}); '
                f'{plan.refresh.action}: {plan.refresh.detail}'
                if plan.refresh is not None
                else '(skipped)'
            ),
        ),
        (
            'template policy',
            'approve displayed managed replacements'
            if plan.options.refresh_templates
            else 'preserve customized managed regions',
        ),
        ('postconditions', 'guarded daemon -> MCP initialize/tools/health -> doctor'),
    ]
    if plan.fs.finding is not None:
        rows.append(('filesystem advisory', f'acknowledge {plan.fs.finding.kind}'))
    if plan.drift_audit.orphan_names:
        rows.append(
            ('automatic repair', f'{len(plan.drift_audit.orphan_names)} orphan target(s)'),
        )
    if plan.orphan_manifest is not None:
        rows.append(('recovery bundle', 'retain marker until readiness is verified'))
    term.panel('resolved plan', rows, stream=sys.stdout)


def _approve_install_plan(plan: InstallPlan) -> tuple[bool, int]:
    """Approve the frozen install intent; source selection has already occurred."""
    from daecore.cli.approval import ApprovalStatus, approve_binary

    decision = approve_binary(
        prompt='Apply this resolved install plan?',
        assume_yes=plan.options.yes,
        dry_run=False,
        stream=sys.stderr,
    )
    if decision.approved:
        return True, 0
    if decision.detail:
        term.step(
            'fail',
            'install approval refused',
            detail=decision.detail,
            stream=sys.stderr,
        )
    term.aborted(
        'install aborted; no planned mutation was applied.',
        stream=sys.stderr,
    )
    return False, 2 if decision.status == ApprovalStatus.REFUSED else 1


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
    `daecore uninstall`) and run the memory-store schema auto-detect so a
    `daecore uninstall && daecore install` round-trip is lossless. The detect
    step refuses a newer-schema *plaintext* store up-front (before any partial
    state mutation); an encrypted bundle is adopted in place and its store's own
    load path fail-closes on a schema it cannot read, so a newer-schema
    encrypted store degrades loudly at first use rather than at install.
    """
    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        recover_uninstall_transaction,
    )

    recovery = recover_uninstall_transaction()
    if recovery.status in {RecoveryStatus.FAILED, RecoveryStatus.PENDING}:
        flow.stage('preflight', 'Prior uninstall recovery', detail='refused')
        term.step(
            'fail',
            'install cannot supersede a recovery-required uninstall',
            detail=recovery.reason,
            stream=sys.stderr,
        )
        return 1
    if recovery.status in {RecoveryStatus.RECOVERED, RecoveryStatus.ROLLED_BACK}:
        flow.stage('preflight', 'Prior uninstall recovery', detail=recovery.reason)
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
        flow.stage('preflight', 'Filesystem safety', detail='refused')
        term.step(
            'fail',
            'filesystem safety preflight refused install',
            detail=fs_plan.refusal.strip(),
            stream=sys.stderr,
        )
        return 1
    flow.stage('preflight', 'Filesystem safety', detail='passed')
    # Adopt an orphaned memory bundle (from a prior `daecore uninstall`) BEFORE
    # provisioning. The legacy plaintext detector below is blind to the
    # encrypted store, so suppress its "no store" banner once we've adopted —
    # the two lines would otherwise contradict each other.
    orphan_manifest = _adopt_orphaned_bundle()
    try:
        detected = _detect_and_report_memory_store(quiet=orphan_manifest is not None)
    except Exception as exc:  # noqa: BLE001 - safety preflight fails closed
        flow.stage('preflight', 'Memory-store compatibility', detail='refused')
        term.step(
            'fail',
            'memory-store detection failed',
            detail=f'{type(exc).__name__}: {exc}; nothing was changed',
            stream=sys.stderr,
        )
        return 1
    # Scope default auto-detect — disclose chosen default + opt-out.
    try:
        from pathlib import Path as _Path

        from daecore.config import auto_detect_scope_mode, count_distinct_scopes

        _mem_home = envconf.get('DAECORE_MEMORY_HOME')
        _records = (
            _Path(_mem_home).expanduser() / 'records.jsonl'
            if _mem_home
            else home() / 'memory' / 'records.jsonl'
        )
        _scope_count = count_distinct_scopes(_records)
        _scope_mode = auto_detect_scope_mode(_records)
        term.step(
            'info',
            'scope default',
            detail=(
                f'auto-detected -> {_scope_mode!r} '
                f'({_scope_count} distinct scope(s) in store); '
                'override with [scope] mode = "strict|relaxed|all" in daecore.toml'
            ),
            stream=sys.stdout,
        )
    except Exception:
        pass
    if detected is not None and detected.install_should_refuse:
        flow.stage('preflight', 'Memory-store compatibility', detail='refused')
        term.step(
            'fail',
            'memory-store compatibility refused install',
            detail=detected.detail or detected.verdict,
            stream=sys.stderr,
        )
        return 1
    flow.stage('preflight', 'Memory-store compatibility', detail='passed')

    init_plan = _resolve_init_install_plan(opts)
    if init_plan.refusal:
        flow.stage('preflight', 'Workspace config', detail='refused')
        term.step('fail', 'init preflight failed', detail=init_plan.refusal, stream=sys.stderr)
        return 1
    runtime_config = _resolve_runtime_config_plan(opts, init_plan)
    if runtime_config.refusal:
        flow.stage('preflight', 'Runtime config', detail='refused')
        term.step(
            'fail', 'runtime config preflight failed',
            detail=runtime_config.refusal, stream=sys.stderr,
        )
        return 1
    flow.stage(
        'preflight',
        'Runtime config',
        detail=(
            f'{runtime_config.config.embedder_model}; '
            f'{len(runtime_config.config.sources)} source rule(s)'
        ),
    )

    # Resolve the accelerator node before approval. Runtime replacement is an
    # apply action, not a preflight write: declining the whole plan must leave
    # the Python environment untouched. If an approved replacement lands, a
    # fresh process resolves the remaining concrete actions from the same
    # frozen choices and blast-radius ceilings.
    accelerator_needed = next(
        (n for n in STEP_NAMES if n in ('warm', 'refresh') and n not in opts.skip),
        None,
    )
    accelerator_plan = (
        _resolve_accelerator_install_plan(opts)
        if accelerator_needed is not None
        else AcceleratorInstallPlan()
    )
    if accelerator_plan.refusal is not None:
        flow.stage('preflight', 'Accelerator runtime', detail='refused')
        term.step(
            'fail',
            'accelerator preflight failed',
            detail=accelerator_plan.refusal,
            stream=sys.stderr,
        )
        return 1
    flow.stage(
        'preflight',
        'Accelerator runtime',
        detail=(
            f'will install {getattr(accelerator_plan.runtime_plan, "package", "recommended runtime")}'
            if accelerator_plan.runtime_plan is not None
            else 'current runtime accepted'
        ),
    )

    if opts.interactive_host_selection:
        flow.stage(
            'resolved',
            'Select agent hosts',
            detail='space toggles selection · enter confirms',
        )
    setup_plan, setup_error = _resolve_setup_plan(opts)
    if setup_error:
        flow.stage('preflight', 'Host setup', detail='refused')
        term.step(
            'fail',
            'setup preflight failed',
            detail=setup_error,
            stream=sys.stderr,
        )
        return 1
    setup_hosts = setup_plan.selected_hosts if setup_plan is not None else ()

    # Native source selection is intentionally separate from binary approval.
    # It is read-only until the whole plan below is approved.
    native_plan = _resolve_native_memory_plan(opts)
    drift_plan = _resolve_drift_audit_plan(opts.project_root)
    workspace_plan = (
        WorkspaceIntakePlan('skipped', opts.project_root, '--skip flag')
        if 'absorb' in opts.skip
        else _resolve_workspace_intake_plan(opts)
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
        refresh_plan = replace(
            refresh_plan,
            action='skip-current' if refresh_current else 'refresh',
            detail=refresh_detail,
        )
        if refresh_plan.action == 'refresh':
            from daecore.retrieval.indexer import _workspace_refresh_requires_global
            from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
            from daecore.workspace.registry import Registry, load_registry

            registry = load_registry()
            intake_entry = workspace_plan.entry
            if (
                intake_entry is not None
                and workspace_plan.status in {'register', 'deferred'}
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
                workspace_ids = tuple(
                    entry.workspace_id
                    for entry in (
                        registry.workspaces if global_build else (target_entry,)
                    )
                )
                try:
                    with term.task(
                        'freezing approved refresh sources',
                        stream=sys.stderr,
                    ):
                        frozen_inputs = resolve_frozen_refresh_inputs(
                            registry,
                            workspace_ids,
                            embedder_model=projected_config.embedder_model,
                        )
                except Exception as exc:  # noqa: BLE001 - approval must fail closed
                    flow.stage('preflight', 'Refresh source snapshot', detail='refused')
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
    nodes = tuple(name for name in selected_steps if name == 'init')
    if accelerator_plan.runtime_plan is not None:
        nodes += ('accelerator',)
    nodes += ('filesystem', 'native-memory', 'drift-audit')
    nodes += tuple(
        name
        for name in selected_steps
        if name not in {'init', 'doctor'}
    )
    nodes += ('daemon+mcp',)
    if 'doctor' in selected_steps:
        nodes += ('doctor',)
    dependencies = _freeze_install_dependencies(nodes)
    plan = InstallPlan(
        options=resolved_opts,
        fs=fs_plan,
        init=init_plan,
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
    init_stale = _validate_init_install_plan(plan.init)
    config_stale = _validate_runtime_config_plan(plan.runtime_config)
    if init_stale or config_stale:
        detail = init_stale or config_stale or 'unknown preimage mismatch'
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
    flow.stage('apply', 'Apply approved plan', detail='unchanged intent DAG')
    results: list[StepResult] = []
    if 'init' in opts.skip:
        results.append(StepResult(name='init', status='skipped', note='--skip flag'))
        _print_step_skipped('init')
    else:
        _print_step_header('init')
        init_rc = _apply_init_install_plan(plan.init)
        results.append(StepResult(
            name='init',
            status='ok' if init_rc == 0 else 'failed',
            rc=init_rc,
        ))
        if init_rc != 0:
            flow.finish('failed', detail='requested init action was not applied')
            _cleanup_install_refresh_inputs(plan)
            return 1
    accelerator_outcome = _apply_accelerator_install_plan(
        plan.accelerator,
        plan.options,
    )
    if 'accelerator' in plan.nodes:
        results.append(StepResult(
            name='accelerator',
            status='ok' if accelerator_outcome.ok else 'failed',
            rc=0 if accelerator_outcome.ok else 1,
            note=accelerator_outcome.detail,
        ))
    if not accelerator_outcome.ok:
        flow.finish('failed', detail=accelerator_outcome.detail)
        _cleanup_install_refresh_inputs(plan)
        return 1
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

    def execute_step(name: str) -> StepResult:
        _print_step_header(name)
        try:
            if name != 'init':
                init_post_stale = _validate_init_install_plan(
                    plan.init,
                    after_apply=True,
                )
                if init_post_stale:
                    return StepResult(
                        name=name,
                        status='failed',
                        rc=1,
                        note=init_post_stale,
                    )
            if name == 'warm':
                if accelerator_outcome.fresh_runtime_required:
                    rc = _run_step_in_fresh_runtime(
                        name,
                        approved_opts,
                        runtime_config=plan.runtime_config,
                    )
                else:
                    rc = _apply_warm_install_plan(plan.runtime_config)
            elif name == 'absorb':
                rc = _apply_workspace_intake_plan(
                    plan.workspace_intake,
                    approved_opts,
                )
            elif name == 'setup':
                rc = _apply_resolved_setup_plan(
                    plan.setup,
                    allow_completed_uninstall=True,
                )
            elif name == 'refresh':
                rc = _apply_refresh_install_plan(
                    plan.refresh,
                    approved_opts,
                    fresh_runtime=accelerator_outcome.fresh_runtime_required,
                )
            elif name == 'doctor':
                rc = _apply_doctor_install_plan(
                    approved_opts,
                    plan.runtime_config,
                )
            else:
                runner = _STEP_RUNNERS[name]
                rc = runner(approved_opts)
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
    for name in (step for step in STEP_NAMES if step not in ('init', 'doctor')):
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

    install_transaction_id, tombstone_error = _install_tombstone_for_readiness()
    if 'doctor' not in opts.skip:
        flow.stage('verify', 'Live readiness', detail='daemon -> MCP -> doctor')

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
        results.append(StepResult(
            name='daemon+mcp',
            status='ok' if daemon_ok else 'failed',
            rc=0 if daemon_ok else 1,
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


def _install_tombstone_for_readiness() -> tuple[str | None, str | None]:
    """Resolve the exact completed uninstall an approved install may revive."""
    from daecore.daemon.uninstall_transaction import (
        TransactionIntegrityError,
        completed_uninstall_allows_install_start,
        read_uninstall_transaction,
    )

    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError as exc:
        return None, f'uninstall recovery journal is invalid: {exc}'
    if (
        record is None
        or record.phase != 'complete'
        or record.disposition not in {'uninstalled', 'purged'}
    ):
        return None, None
    if completed_uninstall_allows_install_start(
        record.transaction_id,
        require_home=home(),
    ):
        return record.transaction_id, None
    return None, (
        'completed uninstall recovery fence does not match the rebuilt '
        'Daecore home; daemon startup remains disabled'
    )


def _release_uninstall_tombstone_after_readiness(
    transaction_id: str,
) -> str | None:
    """Clear the exact uninstall fence only after live readiness succeeds."""
    from daecore.daemon.uninstall_transaction import clear_completed_uninstall

    if clear_completed_uninstall(
        transaction_id=transaction_id,
        require_home=home(),
    ):
        term.step(
            'ok',
            'uninstall recovery fence',
            detail='cleared after daemon, MCP, and doctor readiness',
            persistent=True,
            stream=sys.stdout,
        )
        return None
    return (
        'could not clear the completed uninstall recovery fence after rebuilding '
        'the Daecore home; daemon startup remains disabled'
    )


def _detect_and_report_memory_store(*, quiet: bool = False):
    """Run memory-store presence/compatibility checks and print the banner.

    Returns the DetectedStore on success (so `run_install` can branch
    on `install_should_refuse`). The schema detector covers the legacy
    plaintext layout. When that layout is absent, the shared pure presence
    probe distinguishes the current encrypted layout from a genuinely fresh
    home. Probe failures propagate to the bootstrap safety gate and refuse
    before mutation. ``quiet`` suppresses the banner after an encrypted-bundle
    adoption has already announced the restore.
    """
    from daecore.paths import store_presence
    from daecore.storage.detect import (
        detect_existing_store,
        render_install_notice,
    )
    detected = detect_existing_store()
    notice = render_install_notice(detected)
    if not detected.present:
        presence, detail = store_presence()
        if presence == 'error':
            raise OSError(
                'current memory-store presence probe failed: '
                f'{detail or "unknown filesystem error"}'
            )
        if presence == 'present':
            notice = (
                '[daecore install] existing encrypted memory store detected '
                '— preserving and validating it during install.'
            )
    if not quiet:
        term.step(
            'info',
            'memory store',
            detail=notice,
            stream=sys.stdout,
        )
    return detected


def _adopt_orphaned_bundle() -> dict | None:
    """Inspect an orphaned memory bundle left by uninstall and announce it.

    Uninstall reduces the home to the encrypted store + sealed key + an
    `orphaned.json` manifest; install probes that manifest BEFORE
    provisioning and announces the restore loudly. The manifest remains in
    place until live daemon + MCP readiness is verified, so a partial or failed
    reinstall remains recoverable and visibly orphaned.

    The store is adopted STRUCTURALLY — the provisioning steps build a fresh
    index/config/runtime around the surviving store and never delete it — so a
    missing or malformed manifest degrades only the announcement, never the
    data. Best-effort: any failure is logged and install proceeds.
    """
    try:
        from daecore.setup.uninstall import (
            read_orphaned_manifest,
        )
        manifest = read_orphaned_manifest()
        if manifest is None:
            return None
        count = manifest.get('record_count')
        saved = manifest.get('created_at')
        saved_txt = f', saved {saved[:10]}' if isinstance(saved, str) and saved else ''
        count_txt = f'{count} records' if isinstance(count, int) else 'prior memory'
        term.step(
            'ok',
            'restored memory store',
            detail=f'{count_txt}{saved_txt}',
            persistent=True,
            stream=sys.stdout,
        )
        return manifest
    except Exception as exc:  # noqa: BLE001 — adoption is best-effort, never blocks install
        term.step(
            'warn',
            'orphaned-bundle adoption skipped',
            detail=str(exc),
            stream=sys.stderr,
        )
        return None


def _finalize_orphaned_bundle(
    manifest: dict | None,
    readiness: InstallReadiness,
) -> PlanApplyOutcome | None:
    """Clear the orphan marker only after a complete live-readiness proof.

    A failed marker removal leaves the recovered store intact and visible, but
    it is still an incomplete install finalization and must not be reported as
    fully ready.
    """
    if manifest is None or not readiness.verified:
        return None
    try:
        from daecore.setup.uninstall import delete_orphaned_manifest

        delete_orphaned_manifest()
        term.step(
            'ok',
            'restored memory store finalized',
            detail='live readiness verified',
            persistent=True,
            stream=sys.stdout,
        )
        return PlanApplyOutcome(True, 'orphaned manifest cleared')
    except Exception as exc:  # noqa: BLE001 - data remains safe and visibly orphaned
        detail = f'could not clear orphaned manifest ({exc})'
        term.step(
            'warn',
            'restored memory store remains intact',
            detail=detail,
            stream=sys.stderr,
        )
        return PlanApplyOutcome(False, detail)


def _resolve_native_memory_plan(opts: InstallOptions) -> NativeMemoryPlan:
    """Discover and select native-memory sources without writing consent/data."""
    try:
        from daecore.memory.native_import import (
            consent_state,
            discover_native_memory_sources,
            has_consent,
        )
    except Exception as exc:  # noqa: BLE001
        return NativeMemoryPlan(
            error=f'native import unavailable ({exc})',
        )

    try:
        sources = discover_native_memory_sources(project_root=opts.project_root)
    except Exception as exc:  # noqa: BLE001
        return NativeMemoryPlan(error=f'discovery failed ({exc})')
    if not sources:
        term.step(
            'skip',
            'external memory',
            detail='no importable Claude/Codex native memory detected',
            stream=sys.stdout,
        )
        return NativeMemoryPlan()

    _print_native_memory_sources(sources)
    state = consent_state()
    selected = [source for source in sources if has_consent(source, state)]
    new_sources = [source for source in sources if not has_consent(source, state)]
    newly_selected: list[Any] = []
    if new_sources:
        newly_selected = _confirm_native_memory_sources(opts, new_sources)
        selected.extend(newly_selected)

    if not selected:
        term.step(
            'skip',
            'external memory',
            detail='detected sources were not imported',
            stream=sys.stdout,
        )
    return NativeMemoryPlan(
        discovered=tuple(sources),
        selected=tuple(selected),
        newly_selected=tuple(newly_selected),
    )


def _apply_native_memory_plan(
    plan: NativeMemoryPlan,
    *,
    project_root: Path,
) -> PlanApplyOutcome:
    """Persist consent and import exactly the preselected native sources."""
    if plan.error:
        term.step(
            'warn',
            'external-memory intake unavailable',
            detail=f'{plan.error}; continuing',
            stream=sys.stderr,
        )
        return PlanApplyOutcome(False, plan.error)
    if not plan.selected:
        return PlanApplyOutcome(True, 'no native-memory sources selected')

    from daecore.memory.native_import import (
        import_native_memory_sources,
        record_consent,
    )

    consent_errors: list[str] = []
    for source in plan.newly_selected:
        try:
            record_consent(source, enabled=True)
        except Exception as exc:  # noqa: BLE001
            consent_errors.append(f'{source.path}: {exc}')
            term.step(
                'warn',
                'external-memory consent was not persisted',
                detail=f'{source.path}: {exc}',
                stream=sys.stderr,
            )

    try:
        report = import_native_memory_sources(
            project_root,
            list(plan.selected),
            touch_unchanged=False,
        )
    except Exception as exc:  # noqa: BLE001
        term.step(
            'warn',
            'external-memory import failed',
            detail=f'{exc}; continuing',
            stream=sys.stderr,
        )
        return PlanApplyOutcome(False, f'external-memory import was not persisted: {exc}')
    term.step(
        'ok',
        'external memory import',
        detail=(
            f'{report.records_imported} new, {report.records_updated} updated, '
            f'{report.records_archived} archived, '
            f'{report.records_pruned} pruned, '
            f'{report.skipped_unchanged} unchanged, '
            f'{report.skipped_tombstoned} tombstoned skip(s)'
        ),
        stream=sys.stdout,
    )
    if report.scanner_flagged or report.scanner_unavailable:
        term.step(
            'warn',
            'external memory scanner',
            detail=(
                f'{report.scanner_flagged} flagged, '
                f'{report.scanner_unavailable} admitted unscanned'
            ),
            stream=sys.stdout,
        )
    if report.errors:
        term.step(
            'warn',
            'external memory import',
            detail=f'{len(report.errors)} file error(s); continuing',
            stream=sys.stderr,
        )
    problems = consent_errors + [str(error) for error in report.errors]
    return PlanApplyOutcome(
        not problems,
        '; '.join(problems) if problems else 'selected native-memory sources imported',
    )


def _run_native_memory_import(opts: InstallOptions) -> None:
    """Compatibility wrapper for the resolve-then-apply native intake path."""
    plan = _resolve_native_memory_plan(opts)
    _apply_native_memory_plan(plan, project_root=opts.project_root)


def _print_native_memory_sources(sources) -> None:
    rows: list[tuple[str, str, str]] = []
    for source in sources:
        label = 'Claude Code' if source.kind == 'claude-code' else 'Codex'
        counts = ', '.join(
            f'{name}={count}' for name, count in sorted(source.prefix_counts.items())
        )
        detail = f'{len(source.files)} file(s) at {source.path}'
        if counts:
            detail += f'; {counts}'
        rows.append(('info', label, detail))
    term.step('info', 'external memory detected', stream=sys.stdout)
    term.report(rows, stream=sys.stdout)


def _confirm_native_memory_sources(
    opts: InstallOptions,
    sources,
) -> list:
    if opts.confirm_detected:
        return list(sources)
    if opts.yes:
        term.step(
            'warn',
            'external memory',
            detail=(
                '--yes does not select among detected sources; pass '
                '--confirm-detected to import every newly detected source'
            ),
            stream=sys.stdout,
        )
        return []
    if not sys.stdin.isatty():
        term.step(
            'warn',
            'external memory',
            detail=(
                'non-interactive terminal; pass --confirm-detected to import '
                'newly detected native memories'
            ),
            stream=sys.stdout,
        )
        return []
    return _prompt_native_memory_sources(sources)


def _prompt_native_memory_sources(sources) -> list:
    try:
        import questionary

        from daecore.term._questionary import (
            CHECKLIST_INSTRUCTION,
            checklist_style,
            checklist_title,
        )

        labels = [
            ('Claude Code' if source.kind == 'claude-code' else 'Codex',
             f'{len(source.files)} file' + ('s' if len(source.files) != 1 else ''),
             str(source.path),
             source)
            for source in sources
        ]
        name_width = max(len(name) for name, _meta, _detail, _source in labels)
        meta_width = max(len(meta) for _name, meta, _detail, _source in labels)
        choices = [
            questionary.Choice(
                title=checklist_title(
                    name,
                    meta,
                    detail,
                    name_width=name_width,
                    meta_width=meta_width,
                ),
                value=source,
                checked=True,
            )
            for name, meta, detail, source in labels
        ]
        with term.suspend_live_output(stream=sys.stderr):
            answer = questionary.checkbox(
                'Select native memory sources:',
                choices=choices,
                instruction=CHECKLIST_INSTRUCTION,
                style=checklist_style(),
            ).ask()
        if answer is None:
            raise KeyboardInterrupt
        return list(answer)
    except Exception:  # noqa: BLE001
        selected = []
        for source in sources:
            label = f'{source.kind}: {len(source.files)} file(s) at {source.path}'
            try:
                approved = term.confirm(
                    f'Import {label}?',
                    stream=sys.stderr,
                )
            except (EOFError, RuntimeError):
                return selected
            except KeyboardInterrupt:
                raise
            if approved:
                selected.append(source)
        return selected


def _resolve_drift_audit_plan(project_root: Path) -> DriftAuditPlan:
    """Find exact orphan hook targets without mutating settings or audit logs."""
    try:
        return DriftAuditPlan(tuple(_orphan_target_filenames(project_root)))
    except Exception as exc:  # noqa: BLE001 - fail-open automatic repair
        return DriftAuditPlan(error=f'{type(exc).__name__}: {exc}')


def _apply_drift_audit_plan(
    project_root: Path,
    plan: DriftAuditPlan,
) -> PlanApplyOutcome:
    """Apply the frozen best-effort repair and return its honest outcome."""
    audit_entry: dict = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'project_root': str(project_root),
        'scrubbed_settings_blocks': [],
        'scrubbed_dispatcher_lines': [],
        'errors': [],
    }
    if plan.error:
        audit_entry['errors'].append(plan.error)
        term.step(
            'warn',
            'drift-audit aborted',
            detail=plan.error,
            stream=sys.stderr,
        )
    else:
        try:
            if plan.orphan_names:
                blocks, lines = _autofix_orphans(
                    project_root,
                    list(plan.orphan_names),
                )
            else:
                blocks, lines = [], []
            audit_entry['scrubbed_settings_blocks'] = blocks
            audit_entry['scrubbed_dispatcher_lines'] = lines
            if blocks or lines:
                term.step(
                    'ok',
                    'drift-audit auto-fixed',
                    detail=(
                        f'{len(blocks)} settings.json block(s) + '
                        f'{sum(c for _, c in lines)} dispatcher line(s)'
                    ),
                    stream=sys.stdout,
                )
        except Exception as exc:  # noqa: BLE001 — drift-audit is best-effort
            audit_entry['errors'].append(f'{type(exc).__name__}: {exc}')
            term.step(
                'warn',
                'drift-audit aborted',
                detail=str(exc),
                stream=sys.stderr,
            )

    if (audit_entry['scrubbed_settings_blocks']
            or audit_entry['scrubbed_dispatcher_lines']
            or audit_entry['errors']):
        _append_audit_log(audit_entry)
    if audit_entry['errors']:
        return PlanApplyOutcome(
            False,
            'best-effort audit did not complete: '
            + '; '.join(audit_entry['errors']),
        )
    blocks = audit_entry['scrubbed_settings_blocks']
    lines = audit_entry['scrubbed_dispatcher_lines']
    if blocks or lines:
        return PlanApplyOutcome(
            True,
            f'auto-fixed {len(blocks)} settings block(s) and '
            f'{sum(count for _, count in lines)} dispatcher line(s)',
        )
    return PlanApplyOutcome(True, 'no orphan host wiring found')


def _drift_audit(project_root: Path) -> PlanApplyOutcome:
    """Compatibility wrapper for the resolve-then-apply automatic repair."""
    return _apply_drift_audit_plan(
        project_root,
        _resolve_drift_audit_plan(project_root),
    )


def _orphan_target_filenames(project_root: Path) -> list[str]:
    """Discover hook-file basenames referenced by sentinel-owned blocks /
    dispatcher entries whose target no longer exists on disk."""
    # Names referenced by a sentinel-bearing settings block are owned by that
    # `_daecore_owned` sentinel — the durable ownership anchor that SURVIVES a
    # hook being retired from the canonical filename list. Names seen only in a
    # chain dispatcher carry no sentinel, so they fall back to the
    # filename-convention heuristic. Anchoring settings-sourced names on the
    # sentinel (rather than the live filename list) is what lets the audit clean
    # up a *retired* hook's orphan block instead of skipping it.
    sentinel_owned: set[str] = set()
    convention_named: set[str] = set()
    settings_path = project_root / '.claude' / 'settings.json'
    if settings_path.is_file():
        try:
            data = json.loads(settings_path.read_text(encoding='utf-8'))
            hooks_section = data.get('hooks')
            if isinstance(hooks_section, dict):
                for entries in hooks_section.values():
                    if not isinstance(entries, list):
                        continue
                    for entry in entries:
                        if not isinstance(entry, dict) or '_daecore_owned' not in entry:
                            continue
                        for cmd in entry.get('hooks', []) or []:
                            if not isinstance(cmd, dict):
                                continue
                            command = str(cmd.get('command', ''))
                            for token in command.split('"'):
                                stem = token.strip().rsplit('/', 1)[-1].rsplit('\\', 1)[-1]
                                if stem.endswith('.js'):
                                    sentinel_owned.add(stem)
        except (OSError, json.JSONDecodeError):
            pass
    chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if chains_dir.is_dir():
        try:
            for dispatcher in chains_dir.glob('*.js'):
                text = dispatcher.read_text(encoding='utf-8', errors='replace')
                for token in text.split("'"):
                    if token.startswith('../') and '/' in token:
                        stem = token.rsplit('/', 1)[-1]
                        if stem:
                            convention_named.add(stem if stem.endswith('.js') else stem + '.js')
        except OSError:
            pass

    # Orphan = referenced but no longer present at project scope.
    # The references audited here are all project-anchored:
    # settings.json uses `${CLAUDE_PROJECT_DIR}/.claude/hooks/...` and
    # chains/*.js uses `../<sub>/<stem>`. A same-named user-scope file
    # at `~/.claude/hooks/<sub>/<name>` does not satisfy these paths.
    from daecore.setup.uninstall import is_daecore_owned_hook

    orphans: list[str] = []
    for name in sentinel_owned | convention_named:
        # Sentinel-owned names need no filename check (the block sentinel proves
        # ownership even for a retired hook); sentinel-less chain refs fall back
        # to the naming-convention heuristic.
        if name not in sentinel_owned and not is_daecore_owned_hook(name):
            continue
        candidates = [
            project_root / '.claude' / 'hooks' / sub / name
            for sub in ('session', 'prompt', 'stop', 'pre')
        ]
        if not any(c.is_file() for c in candidates):
            orphans.append(name)
    return orphans


def _autofix_orphans(
    project_root: Path, orphan_names: list[str],
) -> tuple[list[str], list[tuple[str, int]]]:
    """Delegate scrubbing to the migrate auto-repair helpers.

    Builds synthetic `Path` objects for every known hook subdirectory; the
    paths don't need to exist (they were just deleted, which is the whole
    point of this audit), but exact-path matching still needs the correct
    project-anchored candidates.
    """
    from daecore.setup.auto_repair import (
        scrub_dispatcher_orphan_entries,
        scrub_settings_json_orphan_blocks,
    )
    synth_paths = [
        project_root / '.claude' / 'hooks' / subdir / name
        for name in orphan_names
        for subdir in ('session', 'prompt', 'stop', 'pre')
    ]
    block_count = scrub_settings_json_orphan_blocks(project_root, synth_paths)
    line_count = scrub_dispatcher_orphan_entries(project_root, synth_paths)
    blocks = orphan_names if block_count else []
    lines = [('<aggregate>', line_count)] if line_count else []
    return blocks, lines


def _append_audit_log(entry: dict) -> None:
    """Append `entry` to `~/.daecore/install_audit.jsonl`. Best-effort —
    silent on write failures so audit never blocks install."""
    log_dir = home()
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / 'install_audit.jsonl'
        _rotate_append(log_path, json.dumps(entry) + '\n')
    except OSError:
        pass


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
    # Layer 4 injection scanner disclosure.
    # Static disclosure (scanner always ships); the flagged-records warning
    # is elevated to a fail line once the workspace has flagged records.
    flagged = _count_flagged_records()
    if flagged > 0:
        term.step(
            'fail',
            'Layer 4 injection scanner: flagged records',
            detail=f'review canonical memory paths · '
                   f'`daecore install --check-records` ({flagged} flagged)',
            stream=sys.stdout,
        )
    else:
        term.step(
            'ok',
            'Layer 4 injection scanner active',
            detail='no flagged records detected',
            stream=sys.stdout,
        )


def _resolve_accelerator_install_plan(opts: InstallOptions) -> AcceleratorInstallPlan:
    """Resolve the runtime-provider node without changing the environment."""
    from daecore.inference.accelerator import (
        accelerator_notice,
        choose_runtime_install,
        detect_accelerator_status,
    )

    try:
        status = detect_accelerator_status()
        notice = accelerator_notice(status)
        runtime_plan = choose_runtime_install(status)
    except Exception as exc:  # noqa: BLE001 - a required preflight fails closed
        return AcceleratorInstallPlan(
            refusal=f'{type(exc).__name__}: {exc}',
        )

    return AcceleratorInstallPlan(
        runtime_plan=runtime_plan,
        notice=notice,
    )


def _apply_accelerator_install_plan(
    plan: AcceleratorInstallPlan,
    opts: InstallOptions,
) -> AcceleratorApplyOutcome:
    """Apply the approved provider change without discarding the install DAG.

    ONNX-loaded steps run later in explicit cold subprocesses. The parent keeps
    every already-resolved setup, intake, and import object alive, so a runtime
    provider swap cannot turn into a second install-plan resolution.
    """
    if plan.refusal is not None:
        return AcceleratorApplyOutcome(False, detail=plan.refusal)
    if plan.runtime_plan is None:
        return AcceleratorApplyOutcome(True)

    from daecore.doctor.remediation import (
        RemediationContext,
        _apply_gpu_runtime_plan,
    )

    if plan.notice:
        term.step(
            'info',
            'Accelerator',
            detail=plan.notice,
            stream=sys.stdout,
        )
    outcome = _apply_gpu_runtime_plan(
        RemediationContext(project_root=opts.project_root, yes=True),
        plan.runtime_plan,
    )
    if outcome.status == 'noop':
        term.step('ok', 'Accelerator', detail=outcome.detail, stream=sys.stdout)
        return AcceleratorApplyOutcome(True, detail=outcome.detail)
    if outcome.status != 'fixed':
        term.step(
            'fail',
            'Accelerator remediation did not complete',
            detail=f'{outcome.status} -- {outcome.detail}',
            stream=sys.stderr,
        )
        return AcceleratorApplyOutcome(False, detail=outcome.detail)
    term.step('ok', 'Accelerator', detail=outcome.detail, stream=sys.stdout)
    term.step(
        'info',
        'Accelerator runtime changed',
        detail='warm and refresh will run in a fresh interpreter',
        stream=sys.stdout,
    )
    return AcceleratorApplyOutcome(
        True,
        fresh_runtime_required=True,
        detail=outcome.detail,
    )


def _run_step_in_fresh_runtime(
    name: str,
    opts: InstallOptions,
    *,
    expected_workspace_id: str | None = None,
    runtime_config: RuntimeConfigPlan | None = None,
    refresh_inputs=None,
) -> int:
    """Run an ONNX-loading approved node in a cold interpreter."""
    argv = [sys.executable, '-m', 'daecore']
    config_arg = (
        runtime_config.source_path
        if runtime_config is not None
        else opts.config_path
    )
    if config_arg:
        argv.extend(['--config', str(config_arg)])
    if name == 'warm':
        argv.extend(['runtime', 'warm'])
    elif name == 'refresh':
        argv.append('refresh')
    else:
        raise ValueError(f'unsupported fresh-runtime install step: {name}')
    env = os.environ.copy()
    if expected_workspace_id is not None:
        env[_REFRESH_WORKSPACE_ID_ENV] = expected_workspace_id
    if runtime_config is not None and runtime_config.fingerprint:
        env[_INSTALL_CONFIG_FINGERPRINT_ENV] = runtime_config.fingerprint
    if refresh_inputs is not None:
        env['DAECORE_INSTALL_REFRESH_SNAPSHOT'] = str(
            refresh_inputs.manifest_path
        )
        env['DAECORE_INSTALL_REFRESH_SNAPSHOT_SHA256'] = (
            refresh_inputs.manifest_sha256
        )
    try:
        with term.suspend_live_output(stream=sys.stdout):
            completed = subprocess.run(
                argv,
                cwd=opts.project_root,
                env=env,
                check=False,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        term.step(
            'fail',
            f'fresh-runtime {name} failed to start',
            detail=str(exc),
            stream=sys.stderr,
        )
        return 1
    return int(completed.returncode)


def _print_step_header(name: str) -> None:
    # A lightweight section marker, not a second banner: the install banner
    # owns the one `◆` header for the whole command (matching the house
    # one-header-per-verb style); each step is a `[name]` section line above
    # its delegated output.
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


def _ensure_install_daemon(
    *,
    install_transaction_id: str | None = None,
) -> tuple[str | None, str | None]:
    """Return a trusted daemon MCP URL, spawning through the guarded launcher.

    The launcher owns daemon identity checks, spawn-budget handling, and the
    external uninstall-maintenance exclusion. Reusing that path keeps install
    from growing a second, less-safe daemon bootstrap implementation.
    """
    daemon_mode = str(envconf.get('DAECORE_DAEMON_MODE') or 'auto').strip().lower()
    if daemon_mode == 'off':
        return (
            None,
            'DAECORE_DAEMON_MODE=off disables the daemon required for full install '
            'readiness; unset it or choose auto/force, then re-run install',
        )
    try:
        from daecore.scripts import mcp_launcher

        url, host, port, explicit_url = mcp_launcher._resolve_daemon_url()
        if mcp_launcher._daemon_alive_and_trusted(
            host,
            port,
            explicit_url=explicit_url,
        ):
            return url, None
        if mcp_launcher._tcp_alive(host, port):
            # A same-version wheel/pipx reinstall changes the package
            # fingerprint while the already-running daemon still serves the
            # previous files. The launcher's normal auto route replaces that
            # trusted Daecore-but-stale process; install must use the same
            # ownership-proven recovery instead of waiting against an occupied
            # port until the spawn budget expires.
            if not mcp_launcher._recover_untrusted_daemon(host, port):
                return (
                    None,
                    f'daemon at {host}:{port} is live but does not match the '
                    'installed runtime and could not be replaced safely',
                )
        spawn_ready = (
            mcp_launcher._spawn_and_wait_with_backoff(
                host,
                port,
                explicit_url,
                install_transaction_id=install_transaction_id,
            )
            if install_transaction_id is not None
            else mcp_launcher._spawn_and_wait_with_backoff(host, port, explicit_url)
        )
        if spawn_ready:
            return url, None
        return None, f'daemon did not become ready at {host}:{port}'
    except Exception as exc:  # noqa: BLE001 - converted to structured readiness
        return None, f'{type(exc).__name__}: {exc}'


def _probe_mcp_readiness(url: str) -> McpReadinessProbe:
    """Initialize MCP, list tools, and call health over one live session."""
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

    async def _probe() -> McpReadinessProbe:
        import anyio
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        with anyio.fail_after(30):
            async with streamablehttp_client(url) as (read, write, _session_id):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    names = tuple(sorted(tool.name for tool in listed.tools))
                    actual = set(names)
                    missing = tuple(sorted(PUBLIC_MCP_TOOL_NAMES.difference(actual)))
                    unexpected = tuple(sorted(actual.difference(PUBLIC_MCP_TOOL_NAMES)))
                    if 'health' in missing:
                        return McpReadinessProbe(
                            initialized=True,
                            tool_names=names,
                            missing_tools=missing,
                            unexpected_tools=unexpected,
                            error=(
                                'MCP tools/list is missing required tools: '
                                + ', '.join(missing)
                            ),
                        )
                    result = await session.call_tool('health', {})
                    is_error = bool(
                        getattr(result, 'isError', False)
                        or getattr(result, 'is_error', False)
                    )
                    text_parts = [
                        str(item.text)
                        for item in getattr(result, 'content', ())
                        if getattr(item, 'text', None) is not None
                    ]
                    health_text = '\n'.join(text_parts)
                    memory_ok = bool(
                        re.search(r'(?m)^\s*memory_path:\s*\S+', health_text)
                        and re.search(r'(?m)^\s*memories:\s*\d+\s+records', health_text)
                        and not re.search(r'(?m)^\s*memory:\s*unavailable', health_text)
                    )
                    errors: list[str] = []
                    if missing:
                        errors.append(
                            'MCP tools/list is missing required tools: '
                            + ', '.join(missing)
                        )
                    if unexpected:
                        errors.append(
                            'MCP tools/list contains unexpected tools: '
                            + ', '.join(unexpected)
                        )
                    if is_error:
                        errors.append('health tool returned an error')
                    if not memory_ok:
                        errors.append('health did not prove a usable memory plane')
                    return McpReadinessProbe(
                        initialized=True,
                        tool_names=names,
                        missing_tools=missing,
                        unexpected_tools=unexpected,
                        health_ok=not is_error,
                        health_text=health_text,
                        memory_ok=memory_ok,
                        error='; '.join(errors) if errors else None,
                    )

    try:
        import logging

        import anyio

        # The MCP SDK and httpx log successful handshake/request traffic at
        # INFO. That is useful for library debugging but is internal transport
        # noise in the install lifecycle. Raise only those two library channels
        # for the bounded probe, then restore their exact prior levels so an
        # embedding host's logging policy is untouched.
        sdk_loggers = (
            logging.getLogger('httpx'),
            logging.getLogger('mcp.client.streamable_http'),
        )
        prior_levels = tuple(logger.level for logger in sdk_loggers)
        try:
            for logger in sdk_loggers:
                logger.setLevel(max(logger.level, logging.WARNING))
            return anyio.run(_probe)
        finally:
            for logger, level in zip(sdk_loggers, prior_levels, strict=True):
                logger.setLevel(level)
    except Exception as exc:  # noqa: BLE001 - readiness must report, not crash
        return McpReadinessProbe(error=f'{type(exc).__name__}: {exc}')


def _install_retry_command(opts: InstallOptions) -> str:
    """Render a retry that preserves every explicit install choice."""
    argv = ['daecore', 'install']
    for step in sorted(opts.skip):
        argv.extend(['--skip', step])
    if opts.refresh_templates:
        argv.append('--refresh-templates')
    if opts.plan_file is None:
        for host in opts.host:
            argv.extend(['--host', host])
    if opts.scope:
        argv.extend(['--scope', opts.scope])
    if opts.allow_editable_runtime:
        argv.append('--allow-editable-runtime')
    if opts.force_virtualized_fs:
        argv.append('--force-virtualized-fs')
    if opts.confirm_detected:
        argv.append('--confirm-detected')
    if opts.plan_file is not None:
        argv.extend(['--plan', str(opts.plan_file)])
    if opts.yes:
        argv.append('--yes')
    argv.extend(['--project-root', str(opts.project_root)])
    if opts.config_path:
        argv.extend(['--config', str(opts.config_path)])

    def quote(value: str) -> str:
        return value if value and not re.search(r'[\s"]', value) else (
            '"' + value.replace('"', '\\"') + '"'
        )

    return ' '.join(quote(str(value)) for value in argv)


def _verify_install_readiness(
    opts: InstallOptions,
    results: list[StepResult],
    *,
    corpus_applicable: bool | None = False,
    runtime_config: RuntimeConfigPlan | None = None,
    install_transaction_id: str | None = None,
) -> InstallReadiness:
    """Prove daemon + MCP readiness, preserving failure versus partial."""
    from daecore.cli import exit_codes

    failed = [result.name for result in results if result.status == 'failed']
    if failed:
        return InstallReadiness(
            'failed',
            False,
            1,
            f'steps requiring attention: {", ".join(failed)}',
            _install_retry_command(opts),
        )

    skipped = [result.name for result in results if result.status == 'skipped']
    blocked = [result.name for result in results if result.status == 'blocked']
    if skipped:
        return InstallReadiness(
            'partial',
            False,
            exit_codes.PARTIAL,
            (
                f'requested skips: {", ".join(skipped)}'
                + (f'; blocked dependants: {", ".join(blocked)}' if blocked else '')
            ),
            _install_retry_command(opts),
        )
    if blocked:
        return InstallReadiness(
            'failed',
            False,
            exit_codes.FAILED,
            f'blocked steps without a completed prerequisite: {", ".join(blocked)}',
            _install_retry_command(opts),
        )

    with term.task('verify daemon readiness', stream=sys.stdout) as task:
        if install_transaction_id is None:
            url, daemon_error = _ensure_install_daemon()
        else:
            url, daemon_error = _ensure_install_daemon(
                install_transaction_id=install_transaction_id,
            )
        if url is None:
            detail = daemon_error or 'daemon did not start'
            task.stop('fail', detail=detail)
            return InstallReadiness(
                'failed', False, 1, detail, _install_retry_command(opts),
            )
        task.stop(detail=url)

    with term.task('verify MCP initialize, tools, and health', stream=sys.stdout) as task:
        probe = _probe_mcp_readiness(url)
        if not probe.verified:
            detail = probe.error or 'incomplete MCP readiness evidence'
            task.stop('fail', detail=detail)
            return InstallReadiness(
                'failed', False, 1, detail, _install_retry_command(opts),
            )
        task.stop(detail=f'{len(probe.tool_names)} tools; health ok')

    if runtime_config is not None:
        with term.task('verify stored fingerprints', stream=sys.stdout) as task:
            try:
                config = _runtime_config_after_intake(runtime_config)
                converged, detail = _wait_for_install_convergence(config)
            except Exception as exc:  # noqa: BLE001 - readiness must stay structured
                converged = False
                detail = (
                    'could not verify stored fingerprints: '
                    f'{type(exc).__name__}: {exc}'
                )
            if not converged:
                task.stop('fail', detail=detail)
                return InstallReadiness(
                    'failed', False, 1, detail, _install_retry_command(opts),
                )
            task.stop(detail=detail)

    match = re.search(r'(?m)^\s*chunk_count:\s*(\d+)\s*$', probe.health_text)
    chunk_count = int(match.group(1)) if match else 0
    index_ready = bool(
        chunk_count > 0
        and re.search(r'(?m)^\s*index_status:\s*ready\s*$', probe.health_text)
    )
    if index_ready:
        return InstallReadiness(
            'ready',
            True,
            0,
            f'daemon + MCP + indexed corpus verified ({chunk_count} chunks)',
        )
    if corpus_applicable is not False:
        detail = (
            'an applicable workspace corpus was approved, but live health '
            'did not prove a populated ready index'
            if corpus_applicable is True
            else 'workspace indexability could not be proven; refusing a memory-ready verdict'
        )
        return InstallReadiness(
            'failed',
            False,
            exit_codes.FAILED,
            detail,
            _install_retry_command(opts),
        )
    return InstallReadiness(
        'memory-ready',
        True,
        0,
        'daemon + MCP + memory surface verified; no indexed corpus is available',
    )


def _pending_install_reconciliations(config) -> tuple:
    """Return the live stored-vs-package reconciliation plan without mutation."""
    from daecore.cli.reconcile_commands import (
        _eligible_rules,
        _package_fingerprints,
        _stored_fingerprints_for,
    )
    from daecore.cli.update_reconcile import plan_reconciliations

    rules = _eligible_rules(config)
    stored = _stored_fingerprints_for(config)
    package = _package_fingerprints(rules, config)
    return tuple(plan_reconciliations(stored, package, rules=rules))


def _wait_for_install_convergence(
    config,
    *,
    timeout_sec: float = 45.0,
    poll_sec: float = 0.25,
) -> tuple[bool, str]:
    """Wait read-only for daemon-owned cheap convergence before claiming ready.

    The install process never runs reconciliation here. It only observes the
    daemon's already-enabled cheap auto-convergence pass. Expensive rules stay
    operator-owned and fail immediately instead of turning install readiness
    into an implicit rebuild approval.
    """
    deadline = time.monotonic() + max(0.0, timeout_sec)
    while True:
        pending = _pending_install_reconciliations(config)
        if not pending:
            return True, 'stored fingerprints match the installed package'
        operator_owned = tuple(
            rule.name for rule in pending if getattr(rule, 'cost', None) != 'cheap'
        )
        if operator_owned:
            return False, (
                'operator reconciliation required: '
                f'{", ".join(operator_owned)}; run `daecore reconcile`'
            )
        if time.monotonic() >= deadline:
            names = ', '.join(rule.name for rule in pending)
            return False, (
                'timed out waiting for daemon-owned fingerprint convergence '
                f'({names}); run `daecore reconcile`'
            )
        time.sleep(max(0.01, poll_sec))


def _install_corpus_applicability(plan: InstallPlan) -> bool | None:
    """Classify whether this approved install owed a populated corpus index.

    ``deferred`` is the one branch whose concrete indexability exists only
    after the approved init predecessor lands. Re-resolving that read-only
    predicate is permitted by the intent DAG; it cannot widen host/source
    choices or mutate registration.
    """
    status = plan.workspace_intake.status
    if status == 'not-indexable':
        return False
    if status in {'skipped', 'error'}:
        return None
    if status != 'deferred':
        return True
    post_init = _resolve_workspace_intake_plan(plan.options)
    if post_init.status == 'not-indexable':
        return False
    if post_init.status == 'deferred':
        return None
    return True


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

    The setup plan tells us whether startup-loaded configuration changed; it
    does not tell us whether an external IDE or agent session reloaded it.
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
    # No second `◆` banner — the install banner owns the only header. A light
    # section marker introduces the consolidated step roll-up; the `✔`/`✗`
    # summary footer below closes the command.
    term.step('info', 'install summary', stream=sys.stdout)
    _status_map = {
        'ok': 'ok',
        'advisory': 'warn',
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


def _resolve_fs_install_plan(opts: InstallOptions) -> FsInstallPlan:
    """Resolve filesystem safety without persisting the advisory acknowledgement."""
    verdict = probe_path_safety(home())
    if verdict.status == 'safe':
        return FsInstallPlan()

    if verdict.status == 'indeterminate':
        return FsInstallPlan(refusal=(
            '  Refusing install: could not verify the Daecore home filesystem. '
            f'rule={verdict.rule}; {verdict.detail}; final path: {verdict.final_path}. '
            '--force-virtualized-fs does not override an indeterminate probe. '
            'Move it with `daecore store relocate --to <local path>`.'
        ))

    if not verdict.overridable:
        return FsInstallPlan(refusal=(
            '  Refusing install: Daecore home is on a network/cloud-backed or '
            'otherwise hard-refused filesystem. '
            f'rule={verdict.rule}; {verdict.detail}; final path: {verdict.final_path}. '
            'The --force-virtualized-fs override does not apply to '
            'network/cloud-backed locations. Move it with '
            '`daecore store relocate --to <local path>`.'
        ))

    finding = detect_virtualized_path(verdict.final_path)
    if finding is None:
        return FsInstallPlan(refusal=(
            '  Refusing install: filesystem probe returned an overridable '
            f'{verdict.rule} verdict without a matching advisory finding. '
            f'{verdict.detail}'
        ))
    if opts.force_virtualized_fs:
        return FsInstallPlan(finding=finding)
    return FsInstallPlan(refusal=(
        '  Refusing install: Daecore home is under a known virtualized filesystem. '
        f'{finding.detail} Pass --force-virtualized-fs to acknowledge data-integrity '
        f'risk and continue. {finding.action_hint}'
    ))


def _apply_fs_install_plan(plan: FsInstallPlan) -> int | None:
    """Apply only the acknowledgement frozen into a safe filesystem plan."""
    if plan.refusal:
        term.step(
            'fail',
            'filesystem safety refused install',
            detail=plan.refusal.strip(),
            stream=sys.stderr,
        )
        return 1
    if plan.finding is None:
        return None
    ack_path = write_virtualization_ack(plan.finding)
    term.step(
        'warn',
        'virtualized filesystem risk acknowledged',
        detail=f'{plan.finding.kind}; doctor signal: {ack_path}',
        stream=sys.stdout,
    )
    return None


def _run_fs_virtualization_preflight(opts: InstallOptions) -> int | None:
    """Compatibility wrapper for the resolve-then-apply filesystem gate."""
    return _apply_fs_install_plan(_resolve_fs_install_plan(opts))


def _read_path_preimage(path: Path) -> tuple[bool, str | None, bytes | None]:
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return False, None, None
    return True, hashlib.sha256(payload).hexdigest(), payload


def _resolve_init_install_plan(opts: InstallOptions) -> InitInstallPlan:
    """Resolve the exact config acknowledgement/backup before approval."""
    import tomllib

    path = (opts.config_path or (opts.project_root / 'daecore.toml')).resolve()
    try:
        exists, content_hash, payload = _read_path_preimage(path)
    except OSError as exc:
        return InitInstallPlan(
            path, 'refuse', True, None,
            refusal=f'could not read {path}: {exc}',
        )
    if 'init' in opts.skip:
        return InitInstallPlan(path, 'skipped', exists, content_hash)
    if not exists:
        return InitInstallPlan(path, 'absent', False, None)
    assert payload is not None
    try:
        tomllib.loads(payload.decode('utf-8'))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        base = path.with_suffix(f'.toml.malformed.{time.time_ns()}')
        backup = base
        counter = 1
        while backup.exists():
            backup = Path(f'{base}.{counter}')
            counter += 1
        return InitInstallPlan(
            path,
            'backup-malformed',
            True,
            content_hash,
            backup_path=backup,
            detail=f'{type(exc).__name__}: {exc}',
        )
    return InitInstallPlan(path, 'keep-valid', True, content_hash)


def _default_runtime_config(project_root: Path):
    from daecore.config.loader import (
        _companion_paths_probe,
        _build_config,
        _load_default_from_package,
    )

    data = _load_default_from_package(_companion_paths_probe(project_root))
    return _build_config(data, None, project_root)


def _resolve_runtime_config_plan(
    opts: InstallOptions,
    init_plan: InitInstallPlan,
) -> RuntimeConfigPlan:
    """Freeze the config, model ids, and source globs used downstream."""
    ambient = envconf.get('DAECORE_CONFIG')
    embed_env = envconf.get('DAECORE_EMBED_MODEL')
    reranker_env = envconf.get('DAECORE_RERANKER')
    try:
        ambient_path = (
            Path(ambient).expanduser().resolve()
            if ambient and Path(ambient).expanduser().exists()
            else None
        )
        init_will_remove_selected_source = (
            init_plan.action == 'backup-malformed'
            and (
                opts.config_path is not None
                or ambient_path is None
                or ambient_path == init_plan.path
            )
        )
        if init_will_remove_selected_source:
            config = _default_runtime_config(opts.project_root)
        else:
            from daecore.config import load_config

            with term.suspend_live_output(stream=sys.stderr):
                config = load_config(opts.config_path, repo_root=opts.project_root)

        source_path = getattr(config, 'config_path', None)
        source_exists = False
        source_hash = None
        if source_path is not None:
            source_path = Path(source_path).resolve()
            source_exists, source_hash, _payload = _read_path_preimage(source_path)
            if not source_exists:
                raise OSError(f'resolved config disappeared: {source_path}')

        from daecore import storage

        storage._check_model_allowed(
            config.embedder_model,
            storage.ALLOWED_EMBEDDER_MODELS,
            'embedder',
        )
        storage._check_model_allowed(
            config.reranker_model,
            storage.ALLOWED_RERANKER_MODELS,
            'reranker',
        )
        from daecore.setup.config_guard import runtime_config_fingerprint

        return RuntimeConfigPlan(
            config=config,
            source_path=source_path,
            source_exists=source_exists,
            source_hash=source_hash,
            ambient_config=ambient,
            embed_env=embed_env,
            reranker_env=reranker_env,
            fingerprint=runtime_config_fingerprint(config),
        )
    except Exception as exc:  # noqa: BLE001 - config failure is a hard preflight
        return RuntimeConfigPlan(
            ambient_config=ambient,
            embed_env=embed_env,
            reranker_env=reranker_env,
            refusal=f'{type(exc).__name__}: {exc}',
        )


def _validate_init_install_plan(
    plan: InitInstallPlan,
    *,
    after_apply: bool = False,
) -> str | None:
    expected_exists = (
        False if after_apply and plan.action == 'backup-malformed'
        else plan.expected_exists
    )
    expected_hash = None if not expected_exists else plan.expected_hash
    try:
        actual_exists, actual_hash, _payload = _read_path_preimage(plan.path)
    except OSError as exc:
        return f'could not validate config preimage: {exc}'
    if actual_exists != expected_exists:
        return f'{plan.path}: existence changed after install plan resolution'
    if actual_hash != expected_hash:
        return f'{plan.path}: content changed after install plan resolution'
    if not after_apply and plan.backup_path is not None and plan.backup_path.exists():
        return f'{plan.backup_path}: planned backup destination is no longer free'
    return None


def _validate_runtime_config_plan(plan: RuntimeConfigPlan) -> str | None:
    if plan.refusal:
        return plan.refusal
    if envconf.get('DAECORE_CONFIG') != plan.ambient_config:
        return 'DAECORE_CONFIG changed after install plan resolution'
    if envconf.get('DAECORE_EMBED_MODEL') != plan.embed_env:
        return 'DAECORE_EMBED_MODEL changed after install plan resolution'
    if envconf.get('DAECORE_RERANKER') != plan.reranker_env:
        return 'DAECORE_RERANKER changed after install plan resolution'
    if plan.source_path is None:
        return None
    try:
        exists, content_hash, _payload = _read_path_preimage(plan.source_path)
    except OSError as exc:
        return f'could not validate runtime config: {exc}'
    if exists != plan.source_exists or content_hash != plan.source_hash:
        return f'{plan.source_path}: runtime config changed after approval'
    return None


def _apply_init_install_plan(plan: InitInstallPlan) -> int:
    """Apply one frozen init action with compare-and-swap semantics.

    Daecore no longer emits a daecore.toml at install. Indexing is driven by
    pure convention discovery -- the corpus-admission cascade walks the repo,
    admits its knowledge docs, and the registry records the workspace. A
    daecore.toml is now an OPTIONAL power-user override: when present and valid
    it still wins (the indexer loads it first), so this step only has to leave a
    valid one in place and clear a malformed one out of the way.

    Outcomes:
      - valid daecore.toml present -> kept as the power-user override; note it.
      - malformed daecore.toml present -> backed up (renamed) so it stops
        shadowing convention discovery; the operator can recover the original.
        If the rename fails, the malformed file is left in place and the
        indexer's own bad-toml->autodetect fallback handles it on refresh.
      - no daecore.toml -> nothing to do; convention discovery governs.
    """
    stale = _validate_init_install_plan(plan)
    if stale:
        term.step('fail', 'init plan is stale', detail=stale, stream=sys.stderr)
        return 1
    if plan.refusal:
        term.step('fail', 'init preflight refused', detail=plan.refusal, stream=sys.stderr)
        return 1
    if plan.action == 'skipped':
        term.step('skip', 'daecore.toml', detail='--skip flag', stream=sys.stdout)
        return 0
    if plan.action == 'absent':
        term.step(
            'skip',
            'daecore.toml',
            detail=(
                f'not present at {plan.path}; using convention discovery '
                '(admission cascade); no file written'
            ),
            stream=sys.stdout,
        )
        return 0
    if plan.action == 'keep-valid':
        term.step(
            'ok',
            'daecore.toml present',
            detail=(
                f'{plan.path}; kept as the power-user override; convention '
                'discovery is bypassed for this workspace'
            ),
            stream=sys.stdout,
        )
        return 0
    if plan.action == 'backup-malformed' and plan.backup_path is not None:
        try:
            plan.path.rename(plan.backup_path)
            term.step(
                'warn',
                'daecore.toml is malformed',
                detail=(
                    f'{plan.path} ({plan.detail}); renamed to '
                    f'{plan.backup_path.name}; convention discovery (admission cascade) '
                    'now governs this workspace; no daecore.toml was written'
                ),
                stream=sys.stdout,
            )
        except OSError as exc:
            term.step(
                'fail', 'could not apply approved config backup',
                detail=str(exc), stream=sys.stderr,
            )
            return 1
        return 0
    term.step('fail', 'unknown init plan action', detail=plan.action, stream=sys.stderr)
    return 1


def _run_init(opts: InstallOptions) -> int:
    """Compatibility wrapper for standalone tests and internal callers."""
    return _apply_init_install_plan(_resolve_init_install_plan(opts))


def _run_warm(opts: InstallOptions) -> int:
    """Pre-fetch embedder + reranker bundles into the local cache."""
    from daecore import cli as topcli
    warm_args = argparse.Namespace(config=str(opts.config_path) if opts.config_path else None)
    return _safe_call(
        topcli.cmd_warm,
        warm_args,
        required_attrs=_CMD_WARM_REQUIRED_ATTRS,
    )


def _apply_warm_install_plan(plan: RuntimeConfigPlan) -> int:
    """Warm the exact approved model ids without reloading configuration."""
    stale = _validate_runtime_config_plan(plan)
    if stale:
        term.step('fail', 'runtime config is stale', detail=stale, stream=sys.stderr)
        return 1
    from daecore import cli as topcli

    return _safe_call(
        lambda args: topcli.cmd_warm(
            args,
            config_override=plan.config,
            connected=True,
        ),
        argparse.Namespace(config=None),
        required_attrs=_CMD_WARM_REQUIRED_ATTRS,
    )


def _apply_resolved_setup_plan(
    plan: Any | None,
    *,
    allow_completed_uninstall: bool = False,
) -> int:
    """Apply the exact setup object covered by install's top-level approval."""
    if plan is None:
        term.step(
            'skip',
            'host setup',
            detail='no supported agent hosts resolved during preflight; nothing to wire',
            stream=sys.stdout,
        )
        return 0
    from daecore.setup.cli import apply_setup_plan

    if not plan.has_actions:
        term.step(
            'skip',
            'host setup',
            detail='already current; nothing to do',
            stream=sys.stdout,
        )
        # NOOP host artifacts remain required postconditions. The shared
        # apply boundary revalidates their frozen preimages without writing.
        return apply_setup_plan(
            plan,
            connected=True,
            allow_completed_uninstall=allow_completed_uninstall,
        )
    return apply_setup_plan(
        plan,
        connected=True,
        allow_completed_uninstall=allow_completed_uninstall,
    )


def _run_setup(opts: InstallOptions) -> int:
    """Compatibility wrapper over install's concrete setup subplan boundary."""
    plan, error = _resolve_setup_plan(opts)
    if error:
        term.step('fail', 'setup preflight failed', detail=error, stream=sys.stderr)
        return 1
    return _apply_resolved_setup_plan(plan)


def _resolve_workspace_intake_plan(opts: InstallOptions) -> WorkspaceIntakePlan:
    """Resolve workspace identity and indexability without registering it."""
    root = opts.project_root
    config_path = opts.config_path or (root / 'daecore.toml')
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import WorkspaceEntry, load_registry

    identity = identify_workspace(root)

    def entry(source_origin: str) -> WorkspaceEntry:
        return WorkspaceEntry(
            workspace_id=identity.workspace_id,
            display_name=identity.display_name,
            root_path=identity.root_path,
            git_remote=identity.git_remote,
            sources_origin=source_origin,
            added_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        )

    if config_path.exists():
        from daecore.config import load_config
        from daecore.retrieval.indexer import _collect_source_files

        try:
            with term.suspend_live_output(stream=sys.stderr):
                config = load_config(config_path, repo_root=root)
            resolved_count = len(_collect_source_files(config)) if config.sources else 0
        except Exception as exc:  # noqa: BLE001
            return WorkspaceIntakePlan(
                'deferred',
                root,
                f'config must be re-evaluated after init: {exc}',
                entry('toml'),
            )
        if resolved_count == 0:
            return WorkspaceIntakePlan(
                'not-indexable',
                root,
                'daecore.toml resolves to no indexable files',
            )
        source_origin = 'toml'
    else:
        from daecore.admission import classify_workspace

        try:
            report = classify_workspace(root, embed_fn=None)
        except Exception as exc:  # noqa: BLE001
            return WorkspaceIntakePlan(
                'error',
                root,
                f'convention discovery failed: {exc}',
            )
        if not report.admitted:
            return WorkspaceIntakePlan(
                'not-indexable',
                root,
                'no indexable docs found via convention discovery',
            )
        source_origin = 'autodetect'

    existing = load_registry()
    if existing is not None and existing.get(identity.workspace_id) is not None:
        return WorkspaceIntakePlan(
            'already-registered',
            root,
            f'{identity.workspace_id} ({identity.display_name})',
        )
    return WorkspaceIntakePlan(
        'register',
        root,
        f'{identity.workspace_id} ({identity.display_name})',
        entry(source_origin),
    )


def _apply_workspace_intake_plan(
    plan: WorkspaceIntakePlan,
    opts: InstallOptions | None = None,
) -> int:
    """Apply the exact workspace registration frozen into the install plan."""
    if plan.status == 'deferred':
        if plan.entry is None or opts is None:
            term.step(
                'fail',
                'deferred workspace intake lacks a frozen identity',
                stream=sys.stderr,
            )
            return 1
        from daecore.workspace.identity import identify_workspace

        current = identify_workspace(plan.root)
        if current.workspace_id != plan.entry.workspace_id:
            term.step(
                'fail',
                'workspace identity changed after install approval',
                detail=(
                    f'approved={plan.entry.workspace_id}; '
                    f'current={current.workspace_id}'
                ),
                stream=sys.stderr,
            )
            return 1
        config_path = opts.config_path or (plan.root / 'daecore.toml')
        if config_path.exists():
            from daecore.config import load_config
            from daecore.retrieval.indexer import _collect_source_files

            try:
                with term.suspend_live_output(stream=sys.stderr):
                    config = load_config(config_path, repo_root=plan.root)
                indexable = bool(config.sources and _collect_source_files(config))
            except Exception as exc:  # noqa: BLE001 - predecessor did not converge
                term.step(
                    'fail',
                    'workspace config remains invalid after init',
                    detail=str(exc),
                    stream=sys.stderr,
                )
                return 1
            source_origin = 'toml'
        else:
            from daecore.admission import classify_workspace

            try:
                indexable = bool(classify_workspace(plan.root, embed_fn=None).admitted)
            except Exception as exc:  # noqa: BLE001 - structured intake failure
                term.step(
                    'fail',
                    'convention discovery failed after init',
                    detail=str(exc),
                    stream=sys.stderr,
                )
                return 1
            source_origin = 'autodetect'
        if not indexable:
            term.step(
                'skip',
                'workspace has no indexable content after init',
                detail='skipping workspace intake',
                stream=sys.stdout,
            )
            return 0
        from daecore.workspace.registry import load_registry

        registry = load_registry()
        if registry is not None and registry.get(plan.entry.workspace_id) is not None:
            term.step(
                'skip',
                'workspace already registered',
                detail=f'{plan.entry.display_name}; skipping intake',
                stream=sys.stdout,
            )
            return 0
        plan = replace(
            plan,
            status='register',
            entry=replace(plan.entry, sources_origin=source_origin),
        )
    if plan.status == 'register' and plan.entry is not None:
        from daecore.workspace.registry import register_workspace

        register_workspace(plan.entry)
        term.step(
            'ok',
            'registered workspace',
            detail=f'{plan.entry.workspace_id} ({plan.entry.display_name})',
            stream=sys.stdout,
        )
        return 0
    if plan.status == 'already-registered':
        term.step(
            'skip',
            'workspace already registered',
            detail=f'{plan.detail}; skipping intake',
            stream=sys.stdout,
        )
        return 0
    if plan.status == 'not-indexable':
        term.step(
            'skip',
            plan.detail,
            detail='skipping workspace intake',
            stream=sys.stdout,
        )
        return 0
    if plan.status == 'error':
        term.step(
            'fail',
            'workspace intake preflight failed',
            detail=plan.detail,
            stream=sys.stderr,
        )
        return 1
    return 1


def _confirm_absorb_workspace(opts: InstallOptions, root: Path) -> bool:
    """Approve the already-resolved deferred workspace-intake node."""
    from daecore.cli.approval import ApprovalStatus, approve_binary

    decision = approve_binary(
        prompt=f'Trust and index this workspace ({root})?',
        assume_yes=opts.yes,
        dry_run=False,
        stream=sys.stderr,
    )
    if decision.approved:
        approval_source = '--yes' if opts.yes else 'interactive approval'
        term.step(
            'ok',
            'workspace intake approved',
            detail=f'{approval_source}; absorbing this workspace ({root})',
            persistent=True,
            stream=sys.stdout,
        )
        return True
    if decision.status is ApprovalStatus.REFUSED:
        term.step(
            'warn',
            'workspace intake refused on a non-interactive terminal',
            detail='pass --yes, or run `daecore absorb` later',
            stream=sys.stdout,
        )
    return False


def _run_absorb(opts: InstallOptions) -> int:
    """Confirm-gated intake of the current workspace as registered workspace #1.

    Registers the project root in the global registry so the subsequent refresh
    step rebuilds its index. Registration alone is performed here (the
    lightweight, idempotent registry write) — the actual index build is the
    refresh step's job, so we never build twice. A declined or skipped confirm
    leaves the registry untouched; `_run_refresh` then skips gracefully.

    When no daecore.toml is present the same autodetect path that `cmd_absorb`
    uses runs: the admission cascade classifies the workspace via convention
    discovery, and the workspace is registered with sources_origin='autodetect'
    when at least one file is admitted. Convention-only workspaces (no toml) are
    the canonical default and must not be silently skipped.
    """
    config_path = opts.config_path or (opts.project_root / 'daecore.toml')
    root = opts.project_root

    if config_path.exists():
        # Parity with `cmd_absorb`: a daecore.toml whose [[sources]] resolve to
        # zero files must not register a dead workspace — it would build a 0-chunk
        # global index the EmptyRebuildError guard cannot catch on a fresh N=1
        # install. Gate on resolved files (the same expand_paths the build uses)
        # before prompting.
        from daecore.config import load_config
        from daecore.retrieval.indexer import _collect_source_files
        try:
            with term.suspend_live_output(stream=sys.stderr):
                _cfg = load_config(config_path, repo_root=root)
            _n_resolved = len(_collect_source_files(_cfg)) if _cfg.sources else 0
        except Exception as e:  # noqa: BLE001
            term.step(
                'warn',
                'daecore.toml is present but invalid',
                detail=f'{e}; skipping workspace intake',
                stream=sys.stdout,
            )
            return 0
        if _n_resolved == 0:
            term.step(
                'skip',
                'daecore.toml resolves to no indexable files',
                detail='skipping workspace intake',
                stream=sys.stdout,
            )
            return 0
    else:
        # No daecore.toml: mirror `cmd_absorb`'s convention-discovery gate.
        # Stage-1 of the admission cascade (embed_fn=None) is a cheap admit/reject
        # count — the full build re-runs the cascade with the embedder. When
        # nothing is admitted the workspace has no indexable content; skip without
        # error rather than registering an empty entry.
        from daecore.admission import classify_workspace
        try:
            report = classify_workspace(root, embed_fn=None)
            indexable = len(report.admitted) > 0
        except Exception as e:  # noqa: BLE001
            term.step(
                'warn',
                'convention discovery failed',
                detail=f'{e}; skipping workspace intake',
                stream=sys.stdout,
            )
            return 0
        if not indexable:
            term.step(
                'skip',
                'no indexable docs found via convention discovery',
                detail='skipping workspace intake',
                stream=sys.stdout,
            )
            return 0

    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import (
        WorkspaceEntry,
        load_registry,
        register_workspace,
    )

    root = opts.project_root
    ident = identify_workspace(root)

    # Idempotent: an already-registered workspace needs no re-prompt and no
    # re-write (re-running install must not nag).
    existing = load_registry()
    if existing is not None and existing.get(ident.workspace_id) is not None:
        term.step(
            'skip',
            'workspace already registered',
            detail=f'{ident.display_name}; skipping intake',
            stream=sys.stdout,
        )
        return 0

    if not _confirm_absorb_workspace(opts, root):
        term.step(
            'skip',
            'workspace not absorbed',
            detail='refresh will be skipped',
            stream=sys.stdout,
        )
        return 0

    register_workspace(
        WorkspaceEntry(
            workspace_id=ident.workspace_id,
            display_name=ident.display_name,
            root_path=ident.root_path,
            git_remote=ident.git_remote,
            sources_origin=('toml' if config_path.exists() else 'autodetect'),
            added_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        )
    )
    term.step(
        'ok',
        'registered workspace',
        detail=f'{ident.workspace_id} ({ident.display_name})',
        persistent=True,
        stream=sys.stdout,
    )
    return 0


def _refresh_install_plan_currentness(
    plan: RefreshInstallPlan,
) -> tuple[bool, str]:
    """Prove whether install can skip a workspace rebuild without mutation.

    The proof is deliberately conservative: the serving generation must exist,
    its config/timestamp freshness check must pass, and this workspace's stored
    corpus source-path set must exactly match the currently resolved set. Any
    read or schema error resolves to a refresh, never to a false no-op.
    """
    config = plan.runtime_config.config
    if config is None:
        return False, 'runtime config is unavailable'
    try:
        from daecore import storage
        from daecore.retrieval.indexer import (
            _current_source_file_map,
            _discovery_candidate_inventory,
            _index_is_stale,
            _indexed_at_threshold,
            _ws_discovery_inventory_key,
        )
        from daecore.retrieval.workspace_resolution import _resolve_workspace_config
        from daecore.storage.index_generations import resolve_index_path
        from daecore.workspace.registry import load_registry

        serving = resolve_index_path(Path(config.index_path))
        if not serving.exists():
            return False, 'no serving index exists'
        if _index_is_stale(config):
            return False, 'serving index config or source timestamps are stale'
        registry = load_registry()
        entry = registry.get(plan.workspace_id) if registry is not None else None
        if entry is None:
            return False, 'workspace is not registered'
        workspace_config = _resolve_workspace_config(
            entry,
            embedder_model=config.embedder_model,
            embed_for_admission=False,
            manifest_index_path=serving,
        )
        if workspace_config is None:
            return False, 'workspace source set could not be resolved'
        current_file_map = _current_source_file_map(workspace_config)
        current_paths = set(current_file_map)
        conn = storage.open_db_readonly(str(config.index_path))
        try:
            indexed_at = _indexed_at_threshold(conn)
            rows = conn.execute(
                "SELECT DISTINCT source_path FROM chunks "
                "WHERE memory_class = 'corpus' AND workspace_id = ? "
                "AND source_path IS NOT NULL AND source_path <> ''",
                (plan.workspace_id,),
            ).fetchall()
            stored_discovery_inventory = (
                storage.get_meta(
                    conn,
                    _ws_discovery_inventory_key(plan.workspace_id),
                )
                if bool(getattr(
                    getattr(workspace_config, 'discovery', None),
                    'cascade',
                    False,
                ))
                else None
            )
        finally:
            conn.close()
        if indexed_at is None:
            return False, 'serving index freshness timestamp is unavailable'
        indexed_paths = {str(row['source_path']) for row in rows}
        added = current_paths - indexed_paths
        removed = indexed_paths - current_paths
        if added or removed:
            return False, (
                f'workspace source set changed '
                f'(added={len(added)}, removed={len(removed)})'
            )
        modified = 0
        for path in current_file_map.values():
            try:
                if path.stat().st_mtime > indexed_at:
                    modified += 1
            except OSError:
                return False, f'workspace source could not be revalidated: {path}'
        if modified:
            return False, f'{modified} workspace source file(s) changed after indexing'
        discovery_changed, discovery_detail = _new_discovery_inputs_since_indexed(
            workspace_config,
            stored_inventory=stored_discovery_inventory,
            inventory_fn=_discovery_candidate_inventory,
        )
        if discovery_changed:
            return False, discovery_detail
        return True, 'serving index already matches sources and config'
    except Exception as exc:  # noqa: BLE001 - uncertainty requires refresh
        return False, f'index currentness could not be proven: {type(exc).__name__}: {exc}'


def _new_discovery_inputs_since_indexed(
    workspace_config,
    *,
    stored_inventory: str | None,
    inventory_fn,
) -> tuple[bool, str]:
    """Compare the live walker inputs with the build-persisted exact inventory.

    The serving generation's source manifest is the authoritative, exact set
    that build-time admission selected. Re-running embed-gated admission during
    install planning would load models and may populate the persistent prototype
    cache before approval. The candidate inventory is captured before Stage-2,
    so stable rejected inputs remain a no-op while added, removed, or
    content-changed candidates force authoritative admission regardless of
    their preserved mtimes.
    """
    discovery = getattr(workspace_config, 'discovery', None)
    if not bool(getattr(discovery, 'cascade', False)):
        return False, ''
    try:
        stored = json.loads(stored_inventory) if stored_inventory else None
    except (TypeError, ValueError):
        stored = None
    if (
        not isinstance(stored, dict)
        or stored.get('schema_version') != 2
        or stored.get('complete') is not True
        or not isinstance(stored.get('candidates'), list)
    ):
        return True, 'workspace discovery candidate inventory is unavailable'
    try:
        current = inventory_fn(workspace_config)
    except Exception as exc:  # noqa: BLE001 - uncertainty requires refresh
        return True, (
            'workspace discovery candidate inventory could not be revalidated: '
            f'{type(exc).__name__}: {exc}'
        )
    if current.get('ignore_sha256') != stored.get('ignore_sha256'):
        return True, '.daecoreignore changed after indexing'
    if (
        current.get('schema_version') != 2
        or current.get('complete') is not True
        or not isinstance(current.get('candidates'), list)
    ):
        return True, 'workspace discovery candidate inventory could not be proven complete'
    try:
        stored_candidates = {
            str(item['path']): str(item['sha256'])
            for item in stored['candidates']
        }
        current_candidates = {
            str(item['path']): str(item['sha256'])
            for item in current['candidates']
        }
    except (KeyError, TypeError, ValueError):
        return True, 'workspace discovery candidate inventory is unavailable'
    added = current_candidates.keys() - stored_candidates.keys()
    removed = stored_candidates.keys() - current_candidates.keys()
    content_changed = sum(
        stored_candidates[path] != current_candidates[path]
        for path in stored_candidates.keys() & current_candidates.keys()
    )
    if added or removed or content_changed:
        detail = f'added={len(added)}, removed={len(removed)}'
        if content_changed:
            detail += f', content={content_changed}'
        return True, (
            'workspace discovery candidate inventory changed '
            f'({detail})'
        )
    return False, ''


def _runtime_config_after_intake(runtime_config: RuntimeConfigPlan):
    """Project the approved config onto the registry produced by intake.

    Workspace registration is an approved predecessor action. Its only
    downstream config effect is the derived global registry signature; model,
    source, path, and environment choices remain the exact frozen values.
    """
    config = runtime_config.config
    if config is None or not getattr(config, 'is_global', False):
        return config
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    return _runtime_config_for_registry(runtime_config, registry)


def _runtime_config_for_registry(runtime_config: RuntimeConfigPlan, registry):
    """Project only the derived registry signature onto a frozen config."""
    config = runtime_config.config
    if config is None or not getattr(config, 'is_global', False):
        return config
    from daecore.config.loader import _compute_registry_signature

    signature = _compute_registry_signature(registry, config.embedder_model)
    if signature == config.registry_signature:
        return config
    return replace(config, registry_signature=signature)


def _apply_refresh_install_plan(
    plan: RefreshInstallPlan | None,
    opts: InstallOptions,
    *,
    fresh_runtime: bool,
) -> int:
    """Apply the approved single-workspace refresh ceiling."""
    try:
        return _apply_refresh_install_plan_inner(
            plan,
            opts,
            fresh_runtime=fresh_runtime,
        )
    finally:
        _cleanup_install_refresh_inputs(plan)


def _cleanup_install_refresh_inputs(plan) -> None:
    """Release an install plan's private source copies; safe after any branch."""
    refresh = getattr(plan, 'refresh', None)
    if refresh is None and isinstance(plan, RefreshInstallPlan):
        refresh = plan
    frozen_inputs = getattr(refresh, 'frozen_inputs', None)
    if frozen_inputs is not None:
        frozen_inputs.cleanup()


def _apply_refresh_install_plan_inner(
    plan: RefreshInstallPlan | None,
    opts: InstallOptions,
    *,
    fresh_runtime: bool,
) -> int:
    """Apply one plan while the wrapper owns snapshot cleanup."""
    if plan is None:
        term.step('skip', 'workspace refresh', detail='not planned', stream=sys.stdout)
        return 0
    config_stale = _validate_runtime_config_plan(plan.runtime_config)
    if config_stale:
        term.step(
            'fail', 'runtime config is stale', detail=config_stale, stream=sys.stderr,
        )
        return 1
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import load_registry

    current = identify_workspace(plan.root)
    if current.workspace_id != plan.workspace_id:
        term.step(
            'fail',
            'workspace identity changed after install approval',
            detail=f'approved={plan.workspace_id}; current={current.workspace_id}',
            stream=sys.stderr,
        )
        return 1
    registry = load_registry()
    if registry is None or registry.get(plan.workspace_id) is None:
        if plan.action == 'skip-current':
            term.step(
                'fail',
                'workspace registration changed after install approval',
                detail='the approved current-index no-op is stale; rerun install',
                stream=sys.stderr,
            )
            return 1
        term.step(
            'skip',
            'approved workspace is not registered',
            detail='absorb declined or found no indexable content; skipping refresh',
            stream=sys.stdout,
        )
        return 0
    if plan.registry is not None and registry != plan.registry:
        term.step(
            'fail',
            'workspace registry changed after install approval',
            detail='rerun install to resolve a new refresh plan',
            stream=sys.stderr,
        )
        return 1
    if plan.frozen_inputs is not None:
        try:
            plan.frozen_inputs.validate()
            from daecore.retrieval.indexer import _validated_build_source_plan

            for _workspace_id, workspace_config in plan.workspace_configs:
                _validated_build_source_plan(workspace_config)
        except Exception as exc:  # noqa: BLE001 - uncertain approval inputs fail closed
            term.step(
                'fail',
                'refresh inputs changed after install approval',
                detail=f'{type(exc).__name__}: {exc}; rerun install',
                stream=sys.stderr,
            )
            return 1
    if plan.action == 'skip-current':
        current_now, detail = _refresh_install_plan_currentness(plan)
        if not current_now:
            term.step(
                'fail',
                'workspace index changed after install approval',
                detail=f'{detail}; rerun install to approve the refresh',
                stream=sys.stderr,
            )
            return 1
        term.step(
            'skip',
            'workspace index already current',
            detail=detail,
            stream=sys.stdout,
        )
        return 0

    config = (
        _runtime_config_for_registry(plan.runtime_config, plan.registry)
        if plan.registry is not None
        else _runtime_config_after_intake(plan.runtime_config)
    )
    if fresh_runtime:
        return _run_step_in_fresh_runtime(
            'refresh',
            opts,
            expected_workspace_id=plan.workspace_id,
            runtime_config=replace(plan.runtime_config, config=config),
            refresh_inputs=plan.frozen_inputs,
        )
    # Refresh/indexer internals still emit a small amount of direct stderr.
    # Suspend the stdout lifecycle rail across the inherited command so those
    # legacy diagnostics cannot write through its active row.
    refresh_kwargs = {
        'expected_workspace_id': plan.workspace_id,
        'config_override': config,
        'connected': True,
    }
    if plan.workspace_configs:
        refresh_kwargs.update(
            workspace_config_overrides=dict(plan.workspace_configs),
            registry_override=plan.registry,
        )
    with term.suspend_live_output(stream=sys.stderr):
        return _run_refresh(opts, **refresh_kwargs)


def _run_refresh(
    opts: InstallOptions,
    *,
    expected_workspace_id: str | None = None,
    config_override=None,
    connected: bool = False,
    workspace_config_overrides=None,
    registry_override=None,
) -> int:
    """Index only the install plan's approved workspace.

    Works for both toml-configured and convention-only (no daecore.toml)
    workspaces: when no toml is present, config=None lets load_config resolve
    to global/registry mode rather than raising on a missing explicit path.
    """
    config_path = opts.config_path or (opts.project_root / 'daecore.toml')
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import load_registry

    identity = identify_workspace(opts.project_root)
    if expected_workspace_id is not None and identity.workspace_id != expected_workspace_id:
        term.step(
            'fail',
            'workspace identity changed after install approval',
            detail=f'approved={expected_workspace_id}; current={identity.workspace_id}',
            stream=sys.stderr,
        )
        return 1
    registry = load_registry()
    if registry is None or registry.get(identity.workspace_id) is None:
        term.step(
            'skip',
            'approved workspace is not registered',
            detail=(
                'absorb declined or skipped; skipping refresh; run '
                '`daecore absorb` to index this workspace'
            ),
            stream=sys.stdout,
        )
        return 0
    from daecore import cli as topcli
    # cmd_refresh signature: needs full / dry_run / verbose / config attrs.
    # Pass config=None when no daecore.toml exists: load_config treats an
    # explicit-but-missing path as a hard error, but None safely resolves to
    # global/registry mode — the correct behaviour for convention-only workspaces.
    refresh_args = argparse.Namespace(
        full=False,
        dry_run=False,
        verbose=False,
        config=str(config_path) if config_path.exists() else None,
        workspace_root=opts.project_root,
        delta=False,
        sources=None,
        rebuild_global=False,
    )
    refresh_kwargs = {
        'config_override': config_override,
        'connected': connected,
    }
    if workspace_config_overrides is not None:
        refresh_kwargs['workspace_config_overrides'] = workspace_config_overrides
    if registry_override is not None:
        refresh_kwargs['registry_override'] = registry_override
    return _safe_call(
        lambda args: topcli.cmd_refresh(args, **refresh_kwargs),
        refresh_args,
        required_attrs=_CMD_REFRESH_REQUIRED_ATTRS,
    )


def _run_doctor(opts: InstallOptions) -> int:
    """Final health check — non-zero exit propagates."""
    from daecore import cli as topcli
    doctor_args = argparse.Namespace(
        json=False,
        config=str(opts.config_path) if opts.config_path else None,
    )
    return _safe_call(
        topcli.cmd_doctor,
        doctor_args,
        required_attrs=_CMD_DOCTOR_REQUIRED_ATTRS,
    )


def _apply_doctor_install_plan(
    opts: InstallOptions,
    runtime_config: RuntimeConfigPlan,
) -> int:
    """Run final doctor on the approved config's post-intake projection."""
    stale = _validate_runtime_config_plan(runtime_config)
    if stale:
        term.step('fail', 'runtime config is stale', detail=stale, stream=sys.stderr)
        return 1
    from daecore import cli as topcli

    doctor_args = argparse.Namespace(
        json=False,
        config=None,
        project_root=opts.project_root,
    )
    config = _runtime_config_after_intake(runtime_config)
    return _safe_call(
        lambda args: topcli.cmd_doctor(
            args,
            config_override=config,
            connected=True,
        ),
        doctor_args,
        required_attrs=_CMD_DOCTOR_REQUIRED_ATTRS,
    )


def _safe_call(fn, ns, *, required_attrs: tuple[str, ...] = ()) -> int:
    """Coerce non-int return values to 0/1 so the orchestrator stays uniform.

    Strict policy:
    - missing required Namespace attrs -> 1 + warn on stderr
    - None  -> 0  (idiomatic "no explicit return == success")
    - int   -> int as-is
    - other -> 1 + warn on stderr (treat unexpected return as failure)
    """
    missing = [name for name in required_attrs if not hasattr(ns, name)]
    if missing:
        term.step(
            'warn',
            f"step {getattr(fn, '__name__', fn)!r} received incomplete argparse namespace",
            detail=f'missing {missing!r}; treating as failure',
            stream=sys.stderr,
        )
        return 1
    try:
        rc = fn(ns)
    except AttributeError as exc:
        term.step(
            'warn',
            f"step {getattr(fn, '__name__', fn)!r} raised AttributeError",
            detail=f'argparse namespace shape: {exc}; treating as failure',
            stream=sys.stderr,
        )
        return 1
    if rc is None:
        return 0
    if isinstance(rc, int) and not isinstance(rc, bool):
        return rc
    term.step(
        'warn',
        f"step {getattr(fn, '__name__', fn)!r} returned unexpected type",
        detail=f'{type(rc).__name__!r}: {rc!r}; treating as failure',
        stream=sys.stderr,
    )
    return 1


_STEP_RUNNERS = {
    'init': _run_init,
    'warm': _run_warm,
    'setup': _run_setup,
    'absorb': _run_absorb,
    'refresh': _run_refresh,
    'doctor': _run_doctor,
}
