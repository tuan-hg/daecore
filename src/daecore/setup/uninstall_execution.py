"""Apply approved uninstall intent and verify committed recovery quietly.

The caller owns approval. This executor owns transaction leases, mutation
ordering, frozen preimages, and the data-before-keys destruction boundary.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import file_probe, term
from daecore._exclusive_lock import lock_fault
from daecore.term import diagnostic_text, reason

if TYPE_CHECKING:
    from daecore.security.key_material import KeyDeletionPlan
    from daecore.setup.uninstall import UninstallItem


@dataclass(frozen=True)
class ApprovedUninstallPlan:
    items: tuple[UninstallItem, ...]
    dry_run: bool
    purge: bool
    system_home: Path
    frozen_record_count: int | None = None
    frozen_manifest_version: str | None = None
    frozen_manifest_created_at: str | None = None
    frozen_key_plan: KeyDeletionPlan | None = None
    frozen_store_targets: tuple[Path, ...] = ()


@dataclass(frozen=True)
class UninstallNotice:
    level: str
    label: str
    detail: str
    error_stream: bool = False
    persistent: bool = False


@dataclass(frozen=True)
class UninstallResult:
    success: bool
    detail: str
    refusal: dict | None = None


def execute_uninstall(
    plan: ApprovedUninstallPlan, *,
    checkpoint: Callable[[str], None] | None = None,
    completed_steps: tuple[str, ...] = (),
    on_notice: Callable[[UninstallNotice], None] | None = None,
) -> UninstallResult:
    """Apply frozen intent, with the same ordering during command and recovery."""
    items = plan.items
    dry_run = plan.dry_run
    purge = plan.purge
    system_home = plan.system_home
    frozen_record_count = plan.frozen_record_count
    frozen_manifest_version = plan.frozen_manifest_version
    frozen_manifest_created_at = plan.frozen_manifest_created_at
    frozen_key_plan = plan.frozen_key_plan
    frozen_store_targets = plan.frozen_store_targets
    from daecore.daemon.runtime import uninstall_hint

    package_hint = uninstall_hint()

    def notify(level, label, *, detail='', error_stream=False, persistent=False):
        if on_notice is not None:
            on_notice(UninstallNotice(level, label, detail, error_stream, persistent))

    from daecore.security.key_material import (
        execute_key_deletion,
    )
    from daecore.setup.uninstall import (
        apply_uninstall,
        reduce_home_to_bundle,
        remove_bundle_custody,
        remove_bundle_payload,
        remove_home_root,
        validate_uninstall_plan,
        write_orphaned_manifest,
    )
    completed = set(completed_steps)

    def complete_step(step: str) -> None:
        if checkpoint is not None:
            checkpoint(step)
        completed.add(step)

    stale_targets = validate_uninstall_plan(items)
    if stale_targets:
        for failure in stale_targets:
            notify(
                'fail',
                'Approved uninstall plan is stale',
                detail=f'{failure.item.target_path}: {failure.detail}',
                error_stream=True,
            )
        return UninstallResult(False, 'approved uninstall did not complete')

    # 1. Stop the daemon so it releases any handle inside the home tree.
    if dry_run:
        notify('skip', 'Stop Daecore', detail='dry-run', error_stream=False)
    elif 'daemon-stopped' in completed:
        notify('skip', 'Stop Daecore', detail='already completed', error_stream=False)
    else:
        stop_status, stop_detail = _stop_daemon_for_uninstall(system_home)
        if stop_status == 'failed':
            notify(
                'fail', 'Stop Daecore', detail=stop_detail, error_stream=True,
            )
            return UninstallResult(False, 'approved uninstall did not complete')
        notify(
            'ok' if stop_status == 'stopped' else 'skip', 'Stop Daecore',
            detail=stop_detail, error_stream=False,
        )
        complete_step('daemon-stopped')

    # 2. Use only the record count frozen before approval.
    record_count = frozen_record_count

    # 3. Host-config cleanup — the sentinel-preserving contract.
    host_reports = apply_uninstall(items, dry_run=dry_run)
    host_errors = any(report.status == 'error' for report in host_reports)
    if not dry_run and not host_errors:
        complete_step('host-unwired')

    # 4. Reduce the installation home to the bundle; `runtime/` is routed
    #    through the busy-interpreter-tolerant remover so the running Windows
    #    venv can't crash the sweep.
    if not dry_run and 'home-reduced' in completed:
        system_reports = []
    else:
        system_reports = reduce_home_to_bundle(
            system_home, dry_run=dry_run,
            remove_runtime=lambda p: _remove_runtime_root(p, dry_run=dry_run),
        )
        if not dry_run and not any(r.status == 'error' for r in system_reports):
            complete_step('home-reduced')
    # A refused reduction (blast-radius guard: dangerous root / no ownership
    # marker) means the directory was NOT treated as a Daecore home — no
    # manifest may be written into it and no bundle rows may be claimed.
    reduction_refused = any(
        r.item.kind == 'refuse-home-reduction' for r in system_reports
    )

    # 5. Purge crosses irreversible boundaries in data-safe order: encrypted
    #    payload first while its key still exists, then the exact frozen key
    #    targets, then the custody directory and home root. A failure before
    #    payload absence is proved leaves every key intact.
    key_outcomes: dict[str, str] = {}
    payload_failed = False
    key_material_failed = False
    custody_failed = False
    manifest_ok = True
    manifest_detail = ''
    if purge and not reduction_refused:
        blocking_cleanup = host_errors or any(
            report.status in {'error', 'skip'} for report in system_reports
        )
        if blocking_cleanup and not dry_run:
            payload_failed = True
        else:
            if dry_run:
                system_reports.extend(
                    remove_bundle_payload(system_home, dry_run=True)
                )
            elif 'payload-removed' not in completed:
                payload_reports = remove_bundle_payload(system_home, dry_run=False)
                system_reports.extend(payload_reports)
                payload_failed = any(
                    report.status == 'error'
                    or report.item.kind == 'purge-store-residue'
                    for report in payload_reports
                )
                if not payload_failed:
                    from daecore.memory.canonical.erasure_ledger import (
                        ERASURE_LEDGER_FILENAME,
                    )

                    remaining_payload = []
                    for path in frozen_store_targets:
                        try:
                            path.lstat()
                        except FileNotFoundError:
                            continue
                        except OSError as exc:
                            remaining_payload.append(
                                f'{path} ({reason(exc)})'
                            )
                        else:
                            remaining_payload.append(str(path))
                    remaining_payload.extend(
                        str(path)
                        for path in (
                            system_home / ERASURE_LEDGER_FILENAME,
                            system_home / f'{ERASURE_LEDGER_FILENAME}-wal',
                            system_home / f'{ERASURE_LEDGER_FILENAME}-shm',
                        )
                        if file_probe.path_exists(path)
                    )
                    if remaining_payload:
                        payload_failed = True
                        notify(
                            'fail',
                            'Encrypted payload',
                            detail=(
                                'still present: ' + ', '.join(remaining_payload)
                            ),
                            error_stream=True,
                        )
                if not payload_failed:
                    complete_step('payload-removed')

            if not payload_failed and not dry_run:
                if 'key-material-removed' not in completed:
                    if frozen_key_plan is None or frozen_key_plan.refused:
                        key_material_failed = True
                    else:
                        from daecore.operations.contract import Authority, Effect
                        from daecore.operations.registry import (
                            INTERNAL_OPERATION_TYPES,
                        )
                        from daecore.operations.runtime import (
                            domain_authority_scope,
                        )

                        with domain_authority_scope(
                            internal_operation_type=INTERNAL_OPERATION_TYPES[
                                'key-material-management'
                            ],
                            authority=Authority.KEY_MATERIAL,
                            effect=Effect.DESTROY,
                        ):
                            deletion = execute_key_deletion(frozen_key_plan)
                        key_outcomes = deletion.as_dict()
                        key_material_failed = not deletion.complete
                        if not key_material_failed:
                            complete_step('key-material-removed')

                if not key_material_failed:
                    if 'custody-removed' not in completed:
                        custody_reports = remove_bundle_custody(
                            system_home, dry_run=False,
                        )
                        system_reports.extend(custody_reports)
                        custody_failed = any(
                            report.status == 'error'
                            for report in custody_reports
                        )
                        if not custody_failed:
                            complete_step('custody-removed')
                    if not custody_failed and 'home-removed' not in completed:
                        home_report = remove_home_root(system_home, dry_run=False)
                        system_reports.append(home_report)
                        custody_failed = home_report.status == 'error'
                        if not custody_failed:
                            complete_step('home-removed')
            elif dry_run:
                system_reports.extend(
                    remove_bundle_custody(system_home, dry_run=True)
                )
                system_reports.append(remove_home_root(system_home, dry_run=True))
    elif not reduction_refused:
        if not dry_run and 'manifest-written' in completed:
            manifest_ok = True
            manifest_detail = 'already completed'
        else:
            manifest_ok, manifest_detail = write_orphaned_manifest(
                system_home,
                version=frozen_manifest_version or 'unknown',
                record_count=record_count,
                dry_run=dry_run,
                created_at=frozen_manifest_created_at,
            )
            if not dry_run and manifest_ok:
                complete_step('manifest-written')

    # Receipt — summarised (the reduce sweeps dozens of files); anomalies loud:
    # errors fail, and every skip (a refusal to delete — sentinel missing, a
    # linked path) renders its own line so nothing left behind goes unsaid.
    all_reports = host_reports + system_reports
    errors = [r for r in all_reports if r.status == 'error']
    warns = [r for r in all_reports if r.status == 'warn']
    skips = [r for r in all_reports if r.status == 'skip']
    host_removed = sum(1 for r in host_reports if r.status == 'removed')
    sys_removed = sum(1 for r in system_reports if r.status == 'removed')

    notify(
        'info' if dry_run else 'ok', 'Host wiring',
        detail=(
            f'would unwire {term.count(host_removed, "artifact")}'
            if dry_run
            else f'{term.count(host_removed, "artifact")} unwired'
        ),
        error_stream=False,
    )
    if not reduction_refused:
        notify(
            'info' if dry_run else 'ok',
            'System removal' if dry_run else 'System removed',
            detail=(
                f'{"would remove " if dry_run else ""}{term.count(sys_removed, "path")} — '
                'runtime, index, model caches, config/registry, backups'
            ),
            error_stream=False,
        )
    for r in skips:
        notify('skip', r.item.target_path.name, detail=r.detail, error_stream=False)
    for r in warns:
        notify('warn', r.item.target_path.name, detail=r.detail, error_stream=False)
    for r in errors:
        notify('fail', r.item.target_path.name, detail=r.detail, error_stream=False)

    if purge and not reduction_refused:
        if dry_run:
            notify(
                'info', 'Memory bundle',
                detail='would purge store, keys, and manifest', error_stream=False,
            )
        elif payload_failed:
            notify(
                'fail', 'Encrypted payload',
                detail=(
                    'purge stopped before key deletion; key material was '
                    'retained so any surviving encrypted data remains readable'
                ),
                error_stream=False,
            )
        elif key_material_failed:
            failed = sorted(
                label for label, state in key_outcomes.items()
                if state == 'failed'
            )
            notify(
                'fail', 'Key material',
                detail=(
                    'encrypted payload is gone, but key residue remains'
                    + (f': {", ".join(failed)}' if failed else '')
                    + '; repair the provider and retry cleanup'
                ),
                error_stream=False,
            )
        elif custody_failed:
            notify(
                'fail', 'Home cleanup',
                detail=(
                    'memory payload and planned keys were removed, but '
                    'non-content home residue remains; retry cleanup'
                ),
                error_stream=False,
            )
        else:
            notify(
                'ok', 'Memory bundle',
                detail='purged — store, keys, and manifest removed', error_stream=False,
            )
            removed = sum(state == 'removed' for state in key_outcomes.values())
            notify(
                'ok', 'Key material',
                detail=(
                    f'{term.count(removed, "planned item")} removed'
                    if key_outcomes
                    else 'no persistent key material was present'
                ),
                error_stream=False,
            )
    elif not reduction_refused:
        count_txt = (
            term.count(record_count, 'record') if record_count is not None
            else 'record count unavailable'
        )
        if manifest_ok:
            notify(
                'info' if dry_run else 'ok', 'Memory bundle',
                detail=(
                    f'would preserve {count_txt} at {system_home / "projects"}'
                    if dry_run
                    else f'preserved — {count_txt} at {system_home / "projects"}'
                ),
                error_stream=False,
            )
        else:
            notify(
                'warn', 'Memory bundle',
                detail=f'store preserved but manifest not written ({manifest_detail})',
                error_stream=False,
            )
        notify(
            'info' if dry_run else 'ok',
            'Keychain',
            detail=(
                'would preserve; bundle remains decryptable'
                if dry_run
                else 'preserved — bundle stays decryptable'
            ),
            error_stream=False,
        )

    # Honest exit: every irreversible boundary has its own failure bit. A
    # linked physical store also fails even when its logical link was removed.
    store_residue = purge and any(
        r.item.kind == 'purge-store-residue' for r in system_reports
    )
    ok = (
        not errors
        and manifest_ok
        and not payload_failed
        and not key_material_failed
        and not custody_failed
        and not store_residue
    )
    if not dry_run and ok:
        complete_step('final-state-verified')
    if dry_run:
        verdict = 'would uninstall' if ok else 'uninstall preview could not complete'
    elif purge:
        verdict = (
            'purge incomplete — encrypted payload could not be fully removed'
            if payload_failed else
            'purge incomplete — key material remains after payload erasure'
            if key_material_failed else
            'purge incomplete — non-content home residue remains'
            if custody_failed else
            'purge incomplete — store residue survived; see the warning above'
            if store_residue else
            'uninstalled and purged' if ok else 'purge incomplete'
        )
    else:
        verdict = 'uninstalled' if ok else 'uninstall incomplete'
    notify(
        'ok' if ok else 'fail',
        'Uninstall result',
        detail=verdict,
        error_stream=False,
    )
    if not dry_run and ok:
        if purge:
            note = (
                f'This Daecore home was fully removed. {package_hint} '
                'Reinstall before running `daecore setup` for a fresh start.'
            )
        else:
            note = (
                'Memory bundle preserved — `daecore setup` will adopt it. Other workspaces '
                f'were de-registered from the global registry. {package_hint}'
            )
        notify(
            'info',
            'Next step',
            detail=note,
            persistent=True,
            error_stream=False,
        )
    return UninstallResult(ok, verdict)



def _remove_runtime_root(runtime_root: Path, *, dry_run: bool):
    """Remove `~/.daecore/runtime/` -- every side-by-side venv plus the
    `current`/`current.rollback` pointers.

    On Windows the CURRENTLY-RUNNING process may itself be executing out of
    a runtime venv (`daecore uninstall` invoked via `runtime/current` rather
    than the tool seed venv); the busy interpreter file cannot be unlinked
    while this process holds it open. Removal is best-effort and never
    raises for that case -- whatever survives is reported back as a `warn`
    status with a hint to retry after the process exits, so the rest
    of uninstall still completes instead of crashing.
    """
    from daecore.setup.uninstall import UninstallItem, UninstallReport

    item = UninstallItem(
        target_path=runtime_root,
        kind='remove-runtime-root',
        rationale='Side-by-side runtime venvs (daecore-<version>/, current, current.rollback)',
    )
    if not file_probe.path_exists(runtime_root):
        return UninstallReport(item=item, status='noop', detail=f'{runtime_root} absent')
    if dry_run:
        return UninstallReport(
            item=item, status='removed', detail=f'dry-run: would remove {runtime_root}',
        )
    import os
    import shutil
    import stat

    from daecore.filesystem_walk import physical_path

    def keep_going(function, failed, _exc):
        # A read-only entry is made writable and retried; one still in use stays for the report below.
        if function in (os.unlink, os.rmdir):
            try:
                os.chmod(failed, stat.S_IWRITE)
                function(failed)
            except OSError:
                pass

    # Uninstall removes every runtime, including one without use tracking that retirement would keep.
    try:
        if file_probe.path_is_symlink(runtime_root) or file_probe.path_is_junction(runtime_root):
            runtime_root.unlink()  # A linked root is removed as a link; its target is never entered.
        else:
            shutil.rmtree(physical_path(runtime_root), onexc=keep_going)
    except OSError:
        pass  # Whatever survives is reported below.
    if not file_probe.path_exists(runtime_root):
        return UninstallReport(item=item, status='removed', detail=f'removed {runtime_root}')
    return UninstallReport(
        item=item, status='warn',
        detail=(
            f'{runtime_root} partially removed -- some runtime files are still in use. '
            'Close remaining Daecore processes and run `daecore uninstall` again.'
        ),
    )



def _stop_daemon_for_uninstall(system_home: Path) -> tuple[str, str]:
    """Stop the daemon and prove the singleton is absent before mutation."""
    from daecore._exclusive_lock import probe_lock_held
    from daecore.daemon.activation import request_daemon_stop
    from daecore.daemon_lock import read_lock_owner

    stopped = request_daemon_stop()
    lock_path = Path(system_home) / 'daemon.lock'
    owner = read_lock_owner(lock_path)
    if owner is not None:
        return (
            'failed',
            f'Daecore is still running as pid {owner[0]}; nothing was removed',
        )
    if file_probe.path_exists(lock_path):
        try:
            with open(lock_path, 'a+') as handle:
                if probe_lock_held(handle):
                    return (
                        'failed',
                        'Daecore still holds its lock, but the owner is not verifiable; '
                        'nothing was removed',
                    )
        except OSError as exc:
            return (
                'failed',
                f'cannot verify that Daecore stopped: {reason(exc)}; '
                'nothing was removed',
            )
    if stopped:
        return 'stopped', 'Daecore stopped'
    return 'absent', 'Daecore was not running'



def recover_committed_uninstall(record, checkpoint):
    """Apply and verify one committed external uninstall journal.

    Recovery is intentionally quiet: guarded callers such as ``serve`` emit
    one structured recovery result, not an interleaving of human uninstall
    chrome. The journal contains no host payload bytes; reconstruction uses
    the frozen pre/post hashes and fails closed on any third state.
    """
    import json

    from daecore.daemon.uninstall_transaction import (
        reconstruct_host_plan,
        verify_host_postimages,
        verify_store_terminal_states,
    )
    from daecore.paths import memory_store_dirs
    from daecore.setup.uninstall import (
        BUNDLE_MANIFEST_FILENAME,
        MANIFEST_SCHEMA,
        reduce_home_to_bundle,
    )

    intent = record.intent
    try:
        items = reconstruct_host_plan(intent)
        purge = bool(intent['purge'])
        system_home = Path(str(intent['system_home']))
        manifest = intent['manifest']
        if not isinstance(manifest, dict):
            raise ValueError('manifest intent is not an object')
        from daecore.security.key_material import (
            credential_backend_available,
            key_deletion_plan_from_dict,
        )
        from daecore.setup.uninstall import prove_bundle_adoptable

        frozen_key_plan = None
        frozen_store_targets = tuple(
            Path(str(target['physical_path']))
            for target in intent['store_targets']
        )
        if purge:
            frozen_key_plan = key_deletion_plan_from_dict(
                intent['key_deletion'], home=system_home,
            )
            if frozen_key_plan.refused:
                raise ValueError(frozen_key_plan.refusal)
            if (
                frozen_key_plan.requires_credential_backend
                and not credential_backend_available()
                and 'payload-removed' not in record.completed_steps
            ):
                raise ValueError(
                    'the credential store is unavailable; encrypted payload '
                    'was left in place for a safe retry'
                )
        else:
            current_bundle_proof = prove_bundle_adoptable(system_home)
            if current_bundle_proof.as_dict() != intent['bundle_proof']:
                raise ValueError(
                    'the preserved memory bundle diverged from the committed proof'
                )
    except Exception as exc:  # noqa: BLE001 - corrupt journals fail closed
        return 1, f'cannot reconstruct committed uninstall intent: {exc}'

    result = execute_uninstall(
        ApprovedUninstallPlan(
            items=tuple(items), dry_run=False, purge=purge, system_home=system_home,
            frozen_record_count=manifest.get('record_count'),
            frozen_manifest_version=str(manifest.get('version') or 'unknown'),
            frozen_manifest_created_at=str(manifest.get('created_at') or ''),
            frozen_key_plan=frozen_key_plan, frozen_store_targets=frozen_store_targets,
        ),
        checkpoint=checkpoint, completed_steps=record.completed_steps,
    )
    if not result.success:
        if purge:
            stores_ok, stores_detail = verify_store_terminal_states(intent)
            if not stores_ok:
                return 1, stores_detail
        return 1, 'committed uninstall apply did not converge'

    hosts_ok, hosts_detail = verify_host_postimages(intent)
    if not hosts_ok:
        return 1, hosts_detail
    if purge:
        if file_probe.path_exists(system_home):
            return 1, f'purge postcondition failed: {system_home} still exists'
        stores_ok, stores_detail = verify_store_terminal_states(intent)
        if not stores_ok:
            return 1, stores_detail
        try:
            store_residue = [
                path for path in memory_store_dirs(system_home) if file_probe.path_exists(path)
            ]
        except OSError as exc:
            return 1, f'cannot verify memory store purge: {exc}'
        if store_residue:
            return 1, 'purge postcondition failed: a memory store still exists'
        return 0, 'purge postconditions verified'

    manifest_path = system_home / BUNDLE_MANIFEST_FILENAME
    try:
        actual_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        return 1, f'orphaned bundle manifest is not verifiable: {exc}'
    expected_manifest = {
        'schema': MANIFEST_SCHEMA,
        'daecore_version': str(manifest.get('version') or 'unknown'),
        'created_at': str(manifest.get('created_at') or ''),
        'record_count': manifest.get('record_count'),
    }
    if actual_manifest != expected_manifest:
        return 1, 'orphaned bundle manifest diverged from committed intent'
    reduction_probe = reduce_home_to_bundle(
        system_home,
        dry_run=True,
        remove_runtime=lambda path: _remove_runtime_root(path, dry_run=True),
    )
    residual = [
        report for report in reduction_probe
        if report.status in {'removed', 'error'}
    ]
    if residual:
        return 1, 'uninstall postcondition failed: non-bundle home residue remains'
    return 0, 'uninstalled bundle postconditions verified'


def run_approved_uninstall(
    apply_plan: ApprovedUninstallPlan,
    transaction_intent: dict,
    *,
    home_safety,
    bundle_proof=None,
    on_notice: Callable[[UninstallNotice], None] | None = None,
) -> UninstallResult:
    """Own exclusion, revalidation, durable commitment and final verification.

    Approval belongs to the caller. All leases live outside the removable home
    and remain held through execution's final notices and verification. A
    committed journal remains authoritative if execution is interrupted.
    """
    from contextlib import ExitStack

    from daecore import exit_codes
    from daecore.relay_support.protocol import maintenance_refusal
    from daecore.setup.uninstall import revalidate_home_safety, validate_uninstall_plan

    if apply_plan.dry_run:
        raise ValueError('a preview cannot start an uninstall transaction')
    items = apply_plan.items
    purge = apply_plan.purge
    system_home = apply_plan.system_home
    frozen_key_plan = apply_plan.frozen_key_plan
    frozen_system_home_safety = home_safety
    frozen_bundle_proof = bundle_proof
    refusal_payload = None
    result_detail = 'uninstall did not reach final verification'

    def notify(level, label, *, detail='', error_stream=False, persistent=False):
        if on_notice is not None:
            on_notice(UninstallNotice(level, label, detail, error_stream, persistent))

    from daecore.daemon.uninstall_transaction import (
        begin_uninstall_transaction,
        commit_uninstall_transaction,
        complete_uninstall_transaction,
        fail_uninstall_transaction,
        mark_uninstall_step,
        verify_host_postimages,
        verify_store_terminal_states,
    )
    from daecore.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_host_config_lease,
        acquire_lifecycle_lease,
    )

    operation = 'purge' if purge else 'uninstall'
    with ExitStack() as resources:
        lifecycle_lease = None
        host_lease = None
        try:
            lifecycle_attempt = acquire_lifecycle_lease(
                LifecycleMode.MAINTENANCE,
                operation=operation,
            )
            lifecycle_lease = lifecycle_attempt.lease
            if lifecycle_lease is None:
                refusal_payload = maintenance_refusal(**lifecycle_attempt.decision.as_dict())
                result_detail = 'another lifecycle operation owns the control plane'
                return UninstallResult(False, result_detail, refusal=refusal_payload)
            resources.callback(lifecycle_lease.release)
            host_attempt = acquire_host_config_lease(operation=operation)
            host_lease = host_attempt.lease
            if host_lease is not None:
                resources.callback(host_lease.release)
        except (LifecycleGateError, OSError) as exc:
            if lock_fault(exc) is not None:
                raise  # A lock fault is the operator's to repair; the command boundary reports it.
            refusal_payload = maintenance_refusal(
                operation=operation,
                reason=f'lifecycle control unavailable: {reason(exc)}',
            )
            result_detail = 'maintenance exclusion could not be acquired'
            return UninstallResult(False, result_detail, refusal=refusal_payload)
        if host_lease is None:
            refusal_payload = {
                'kind': 'daecore.lifecycle.host-config', **host_attempt.decision.as_dict(),
            }
            result_detail = 'another host writer owns the control plane'
            return UninstallResult(False, result_detail, refusal=refusal_payload)
        transaction = None
        operation_context = None
        held_admission_lease = None
        bound_admission = False
        try:
            # Full-system removal is an OFFLINE operation: hold the exclusive
            # admission lease across the destructive window so no new store,
            # index, or host operation is admitted while the home is being
            # taken apart. Live holders finish first (the acquire waits for
            # them); afterwards ordinary admissions refuse with a retryable
            # after-maintenance decision until this process completes or the
            # journal-led recovery converges. Under CLI dispatch the admitted
            # `uninstall.system` context is offline-postured and the lease is
            # bound to it; a direct handler call without that context still
            # gets the identical cross-process exclusion.
            from daecore.operations.context import current_operation_context
            from daecore.operations.contract import Posture as _Posture
            from daecore.operations.lease import (
                acquire_operation_admission_lease,
            )

            operation_context = current_operation_context()
            held_admission_lease = acquire_operation_admission_lease(
                exclusive=True,
                timeout_sec=30.0,
            )
            if held_admission_lease is None:
                result_detail = 'active installation operations did not release admission for uninstall'
                return UninstallResult(False, result_detail)
            if (
                operation_context is not None
                and operation_context.descriptor.minimum_posture
                is _Posture.OFFLINE
            ):
                try:
                    operation_context.bind_admission_lease(
                        held_admission_lease,
                    )
                except BaseException:
                    held_admission_lease.release()
                    held_admission_lease = None
                    raise
                held_admission_lease = None
                bound_admission = True
            # The leases close the last plan/apply race. Revalidate once more
            # under authority, then durably publish prepared -> committed before
            # the daemon stop or first host write.
            locked_stale = validate_uninstall_plan(items)
            if locked_stale:
                detail = '; '.join(
                    f'{failure.item.target_path}: {failure.detail}'
                    for failure in locked_stale
                )
                notify('fail', 'Approved uninstall plan is stale', detail=detail, error_stream=True)
                return UninstallResult(False, result_detail)
            locked_home_refusals = []
            for label, proof in (('system home', frozen_system_home_safety),):
                if proof is None:
                    continue
                refusal = revalidate_home_safety(proof)
                if refusal is not None:
                    locked_home_refusals.append(f'{label}: {refusal}')
            if locked_home_refusals:
                notify('fail', 'Approved uninstall home is stale', detail='; '.join(locked_home_refusals), error_stream=True)
                result_detail = 'approved home identity changed; nothing was removed'
                return UninstallResult(False, result_detail)
            if frozen_key_plan is not None:
                from daecore.security.key_material import revalidate_key_deletion_plan

                key_refusal = revalidate_key_deletion_plan(
                    frozen_key_plan, home=system_home,
                )
                if key_refusal is not None:
                    notify('fail', 'Approved key plan is stale', detail=f'{key_refusal}; nothing was removed', error_stream=True)
                    result_detail = 'approved key material changed; nothing was removed'
                    return UninstallResult(False, result_detail)
            if frozen_bundle_proof is not None:
                from daecore.setup.uninstall import prove_bundle_adoptable

                try:
                    locked_bundle_proof = prove_bundle_adoptable(system_home)
                except (OSError, RuntimeError, ValueError) as exc:
                    notify('fail', 'Memory bundle changed before uninstall', detail=f'{exc}; nothing was removed', error_stream=True)
                    result_detail = 'the approved memory bundle is no longer adoptable'
                    return UninstallResult(False, result_detail)
                if locked_bundle_proof != frozen_bundle_proof:
                    notify('fail', 'Approved memory bundle is stale', detail='the store changed after approval; nothing was removed', error_stream=True)
                    result_detail = 'approved memory bundle changed; nothing was removed'
                    return UninstallResult(False, result_detail)
            transaction = begin_uninstall_transaction(transaction_intent)
            transaction = commit_uninstall_transaction(transaction)
            if bound_admission:
                # The durably committed journal is this operation's cutover
                # boundary: authoritative destruction is now sanctioned.
                operation_context._set_offline_phase('cutover')

            def checkpoint(step: str) -> None:
                assert transaction is not None
                mark_uninstall_step(transaction.transaction_id, step)

            applied = execute_uninstall(
                apply_plan, checkpoint=checkpoint, on_notice=on_notice,
            )
            apply_rc = exit_codes.OK if applied.success else exit_codes.FAILED
            if apply_rc == 0:
                hosts_ok, hosts_detail = verify_host_postimages(transaction_intent)
                if not hosts_ok:
                    apply_rc = exit_codes.FAILED
                    notify('fail', 'Host postcondition', detail=hosts_detail, error_stream=True)
            if apply_rc == 0 and purge:
                stores_ok, stores_detail = verify_store_terminal_states(transaction_intent)
                if not stores_ok:
                    apply_rc = exit_codes.FAILED
                    notify('fail', 'Store postcondition', detail=stores_detail, error_stream=True)
            if apply_rc == 0:
                disposition = 'purged' if purge else 'uninstalled'
                complete_uninstall_transaction(
                    transaction.transaction_id,
                    disposition=disposition,
                )
            else:
                fail_uninstall_transaction(
                    transaction.transaction_id,
                    reason='uninstall apply or final verification failed',
                )
            result_detail = (
                'Daecore home and memory removed' if purge and apply_rc == 0
                else 'installation removed; recoverable memory bundle retained'
                if apply_rc == 0 else 'post-uninstall checks found remaining state'
            )
            return UninstallResult(apply_rc == exit_codes.OK, result_detail)
        except Exception as exc:  # noqa: BLE001 - journal keeps post-commit state recoverable
            if transaction is not None:
                try:
                    from daecore.daemon.uninstall_transaction import (
                        read_uninstall_transaction,
                    )

                    current_transaction = read_uninstall_transaction()
                    if (
                        current_transaction is not None
                        and current_transaction.transaction_id == transaction.transaction_id
                        and current_transaction.phase != 'prepared'
                    ):
                        fail_uninstall_transaction(
                            transaction.transaction_id,
                            reason=diagnostic_text(exc),
                        )
                except Exception:  # noqa: BLE001 - retain the primary failure
                    pass
            if lock_fault(exc) is not None:
                raise  # A lock fault is the operator's to repair; the command boundary reports it.
            notify('fail', 'Uninstall transaction',
                   detail=reason(exc), error_stream=True)
            return UninstallResult(False, 'uninstall did not complete; rerun to recover')
        finally:
            if bound_admission:
                operation_context.release_admission_lease()
            elif held_admission_lease is not None:
                held_admission_lease.release()
