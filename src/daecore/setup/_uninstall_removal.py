"""Run the same ordered removal phases for a command or journal recovery."""
from __future__ import annotations

import os

from daecore import file_probe, term
from daecore.term import reason

from . import uninstall_types as types
from ._uninstall_runtime import remove_root, stop_daemon


class RemovalExecution:
    def __init__(self, plan: types.ApprovedUninstallPlan, checkpoint, completed_steps, on_notice,
                 leave_runtime: bool = False):
        self.checkpoint = checkpoint
        self.on_notice = on_notice
        self.leave_runtime = leave_runtime
        self.items = plan.items
        self.dry_run = plan.dry_run
        self.purge = plan.purge
        self.system_home = plan.system_home
        self.frozen_record_count = plan.frozen_record_count
        self.frozen_manifest_version = plan.frozen_manifest_version
        self.frozen_manifest_created_at = plan.frozen_manifest_created_at
        self.frozen_key_plan = plan.frozen_key_plan
        self.frozen_store_targets = plan.frozen_store_targets
        from daecore.daemon.runtime import launcher_removal_command

        self.removal_command = launcher_removal_command()
        self.completed = set(completed_steps)

    def notify(self, level, label, *, detail='', error_stream=False, persistent=False, fix=None):
        if self.on_notice is not None:
            self.on_notice(types.UninstallNotice(level, label, detail, error_stream, persistent, fix))

    def complete_step(self, step: str) -> None:
        if self.checkpoint is not None:
            self.checkpoint(step)
        self.completed.add(step)

    def run(self) -> types.UninstallResult:
        refused = self._validate_targets()
        if refused is not None:
            return refused
        refused = self._stop_daemon()
        if refused is not None:
            return refused
        if os.name == 'nt' and not self.dry_run:
            from daecore.decoder_installation import Installation

            try:
                Installation(self.system_home).uninstall()
            except (OSError, RuntimeError) as error:
                self.notify('fail', 'Could not remove document decoder access', detail=reason(error), error_stream=True)
                return types.UninstallResult(False, 'approved uninstall did not complete')
        if self.purge:
            self._remove_moved_from_folders()
        self._unwire_and_reduce()
        self._initialize_outcomes()
        if self.purge and not self.reduction_refused:
            self._purge_bundle()
        elif not self.reduction_refused:
            self._retain_bundle()
        self._report_removals()
        if self.purge and not self.reduction_refused:
            self._report_purge()
        elif not self.reduction_refused:
            self._report_preserved_bundle()
        return self._finish()

    def _validate_targets(self):
        from daecore.setup.uninstall import validate_uninstall_plan

        stale_targets = validate_uninstall_plan(self.items)
        if stale_targets:
            for failure in stale_targets:
                self.notify(
                    'fail',
                    'Approved uninstall plan is stale',
                    detail=f'{failure.item.target_path}: {failure.detail}',
                    error_stream=True,
                )
            return types.UninstallResult(False, 'approved uninstall did not complete')

    def _stop_daemon(self):
        if self.dry_run:
            self.notify('skip', 'Stop Daecore', detail='dry-run', error_stream=False)
        elif 'daemon-stopped' in self.completed:
            self.notify('skip', 'Stop Daecore', detail='already completed', error_stream=False)
        else:
            stop_status, stop_detail = stop_daemon(self.system_home)
            if stop_status == 'failed':
                self.notify(
                    'fail', 'Stop Daecore', detail=stop_detail, error_stream=True,
                )
                return types.UninstallResult(False, 'approved uninstall did not complete')
            self.notify(
                'ok' if stop_status == 'stopped' else 'skip', 'Stop Daecore',
                detail=stop_detail, error_stream=False,
            )
            self.complete_step('daemon-stopped')

    def _remove_moved_from_folders(self):
        """Finish what home moves left outside the home: nothing runs after a purge to do it.

        Their removal checks the live installation, so it runs before the home is taken apart.
        What it cannot remove is named with its path, and the purge still completes. Preflight
        names these folders in the purge plan.
        """
        from daecore.daemon.relocation.retirement import left_by_moves, remove_for_purge

        if self.dry_run or 'moves-finished' in self.completed:
            return
        try:
            before = left_by_moves()
            left = remove_for_purge()
        except (OSError, RuntimeError, ValueError) as exc:
            self.notify('warn', 'Old folder', detail=f'what home moves left could not be checked: {reason(exc)}')
            return
        remaining = {folder.path for folder in left}
        for folder in before:
            if folder.path not in remaining:
                self.notify('ok', 'Old folder', detail=f'removed {folder.path}')
        for folder in left:
            self.notify('warn', 'Old folder', detail=(
                f"{folder.path} still holds Daecore's files ({folder.reason}); delete it once nothing is using it"
                if folder.moved_from else
                f'{folder.path} was kept ({folder.reason}); it may hold data from before an undone home move, '
                'so review it before deleting it'))
        if not left:
            self.complete_step('moves-finished')

    def _unwire_and_reduce(self):
        from daecore.setup.uninstall import apply_uninstall, reduce_home_to_bundle

        # 2. Use only the record count frozen before approval.
        self.record_count = self.frozen_record_count

        # 3. Host-config cleanup — the sentinel-preserving contract.
        self.host_reports = apply_uninstall(self.items, dry_run=self.dry_run)
        self.host_errors = any(report.status == 'error' for report in self.host_reports)
        if not self.dry_run and not self.host_errors:
            self.complete_step('host-unwired')

        # 4. Reduce the installation home to the bundle; `runtime/` is routed
        #    through the busy-interpreter-tolerant remover so the running Windows
        #    venv can't crash the sweep.
        if not self.dry_run and 'home-reduced' in self.completed:
            self.system_reports = []
        else:
            self.system_reports = reduce_home_to_bundle(
                self.system_home, dry_run=self.dry_run,
                remove_runtime=lambda p: remove_root(p, dry_run=self.dry_run, leave_for_launcher=self.leave_runtime),
            )
            # A runtime left for the launcher is not gone yet, so a recovery must still see this step as open.
            if not self.dry_run and not any(r.status in {'error', 'deferred'} for r in self.system_reports):
                self.complete_step('home-reduced')
        # A refused reduction (blast-radius guard: dangerous root / no ownership
        # marker) means the directory was NOT treated as a Daecore home — no
        # manifest may be written into it and no bundle rows may be claimed.
        self.reduction_refused = any(
            r.item.kind == 'refuse-home-reduction' for r in self.system_reports
        )

    def _initialize_outcomes(self):
        self.key_outcomes: dict[str, str] = {}
        self.payload_failed = False
        self.key_material_failed = False
        self.custody_failed = False
        self.manifest_ok = True
        self.manifest_detail = ''

    def _purge_bundle(self):
        # Do not cross the key boundary until every payload absence is proved.
        blocking_cleanup = self.host_errors or any(
            report.status in {'error', 'skip'} for report in self.system_reports
        )
        if blocking_cleanup and not self.dry_run:
            self.payload_failed = True
            return
        self._remove_payload()
        if not self.payload_failed and not self.dry_run:
            self._remove_keys()
            if not self.key_material_failed:
                self._remove_custody()
        elif self.dry_run:
            from daecore.setup.uninstall import remove_bundle_custody, remove_home_root

            self.system_reports.extend(remove_bundle_custody(self.system_home, dry_run=True))
            self.system_reports.append(remove_home_root(self.system_home, dry_run=True))

    def _remove_payload(self):
        from daecore.setup.uninstall import remove_bundle_payload

        if self.dry_run:
            self.system_reports.extend(
                remove_bundle_payload(self.system_home, dry_run=True)
            )
        elif 'payload-removed' not in self.completed:
            payload_reports = remove_bundle_payload(self.system_home, dry_run=False)
            self.system_reports.extend(payload_reports)
            self.payload_failed = any(
                report.status == 'error'
                or report.item.kind == 'purge-store-residue'
                for report in payload_reports
            )
            if not self.payload_failed:
                from daecore.memory.canonical.erasure_ledger import (
                    ERASURE_LEDGER_FILENAME,
                )

                remaining_payload = []
                for path in self.frozen_store_targets:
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
                        self.system_home / ERASURE_LEDGER_FILENAME,
                        self.system_home / f'{ERASURE_LEDGER_FILENAME}-wal',
                        self.system_home / f'{ERASURE_LEDGER_FILENAME}-shm',
                    )
                    if file_probe.path_exists(path)
                )
                if remaining_payload:
                    self.payload_failed = True
                    self.notify(
                        'fail',
                        'Encrypted payload',
                        detail=(
                            'still present: ' + ', '.join(remaining_payload)
                        ),
                        error_stream=True,
                    )
            if not self.payload_failed:
                self.complete_step('payload-removed')

    def _remove_keys(self):
        from daecore.security.key_material import execute_key_deletion

        if 'key-material-removed' not in self.completed:
            if self.frozen_key_plan is None or self.frozen_key_plan.refused:
                self.key_material_failed = True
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
                    deletion = execute_key_deletion(self.frozen_key_plan)
                self.key_outcomes = deletion.as_dict()
                self.key_material_failed = not deletion.complete
                if not self.key_material_failed:
                    self.complete_step('key-material-removed')

    def _remove_custody(self):
        from daecore.setup.uninstall import remove_bundle_custody, remove_home_root

        if 'custody-removed' not in self.completed:
            custody_reports = remove_bundle_custody(
                self.system_home, dry_run=False,
            )
            self.system_reports.extend(custody_reports)
            self.custody_failed = any(
                report.status == 'error'
                for report in custody_reports
            )
            if not self.custody_failed:
                self.complete_step('custody-removed')
        if not self.custody_failed and 'home-removed' not in self.completed:
            home_report = remove_home_root(self.system_home, dry_run=False, keep_runtime=self.leave_runtime)
            self.system_reports.append(home_report)
            self.custody_failed = home_report.status == 'error'
            # Left for the launcher, the home is not gone yet, so recovery must not count it as gone.
            if not self.custody_failed and not self.leave_runtime:
                self.complete_step('home-removed')

    def _retain_bundle(self):
        from daecore.setup.uninstall import write_orphaned_manifest

        if not self.dry_run and 'manifest-written' in self.completed:
            self.manifest_ok = True
            self.manifest_detail = 'already completed'
        else:
            self.manifest_ok, self.manifest_detail = write_orphaned_manifest(
                self.system_home,
                version=self.frozen_manifest_version or 'unknown',
                record_count=self.record_count,
                dry_run=self.dry_run,
                created_at=self.frozen_manifest_created_at,
            )
            if not self.dry_run and self.manifest_ok:
                self.complete_step('manifest-written')

    def _report_removals(self):
        # Receipt — summarised (the reduce sweeps dozens of files); anomalies loud:
        # errors fail, and every skip (a refusal to delete — sentinel missing, a
        # linked path) renders its own line so nothing left behind goes unsaid.
        all_reports = self.host_reports + self.system_reports
        self.errors = [r for r in all_reports if r.status == 'error']
        warns = [r for r in all_reports if r.status == 'warn']
        skips = [r for r in all_reports if r.status == 'skip']
        host_removed = sum(1 for r in self.host_reports if r.status == 'removed')
        sys_removed = sum(1 for r in self.system_reports if r.status == 'removed')

        self.notify(
            'info' if self.dry_run else 'ok', 'Host wiring',
            detail=(
                f'would unwire {term.count(host_removed, "artifact")}'
                if self.dry_run
                else f'{term.count(host_removed, "artifact")} unwired'
            ),
            error_stream=False,
        )
        if not self.reduction_refused:
            self.notify(
                'info' if self.dry_run else 'ok',
                'System removal' if self.dry_run else 'System removed',
                detail=(
                    f'{"would remove " if self.dry_run else ""}{term.count(sys_removed, "path")} — '
                    'runtime, index, model caches, config/registry, backups'
                ),
                error_stream=False,
            )
        for r in skips:
            self.notify('skip', r.item.target_path.name, detail=r.detail, error_stream=False)
        for r in warns:
            self.notify('warn', r.item.target_path.name, detail=r.detail, error_stream=False)
        for r in self.errors:
            self.notify('fail', r.item.target_path.name, detail=r.detail, error_stream=False)

    def _report_purge(self):
        if self.dry_run:
            self.notify(
                'info', 'Memory bundle',
                detail='would purge store, keys, and manifest', error_stream=False,
            )
        elif self.payload_failed:
            self.notify(
                'fail', 'Encrypted payload',
                detail=(
                    'purge stopped before key deletion; key material was '
                    'retained so any surviving encrypted data remains readable'
                ),
                error_stream=False,
            )
        elif self.key_material_failed:
            failed = sorted(
                label for label, state in self.key_outcomes.items()
                if state == 'failed'
            )
            self.notify(
                'fail', 'Key material',
                detail=(
                    'encrypted payload is gone, but key residue remains'
                    + (f': {", ".join(failed)}' if failed else '')
                    + '; repair the provider and retry cleanup'
                ),
                error_stream=False,
            )
        elif self.custody_failed:
            self.notify(
                'fail', 'Home cleanup',
                detail=(
                    'memory payload and planned keys were removed, but '
                    'non-content home residue remains; retry cleanup'
                ),
                error_stream=False,
            )
        else:
            self.notify(
                'ok', 'Memory bundle',
                detail='purged — store, keys, and manifest removed', error_stream=False,
            )
            removed = sum(state == 'removed' for state in self.key_outcomes.values())
            self.notify(
                'ok', 'Key material',
                detail=(
                    f'{term.count(removed, "planned item")} removed'
                    if self.key_outcomes
                    else 'no persistent key material was present'
                ),
                error_stream=False,
            )

    def _report_preserved_bundle(self):
        count_txt = (
            term.count(self.record_count, 'record') if self.record_count is not None
            else 'record count unavailable'
        )
        if self.manifest_ok:
            self.notify(
                'info' if self.dry_run else 'ok', 'Memory bundle',
                detail=(
                    f'would preserve {count_txt} at {self.system_home / "projects"}'
                    if self.dry_run
                    else f'preserved — {count_txt} at {self.system_home / "projects"}'
                ),
                error_stream=False,
            )
        else:
            self.notify(
                'warn', 'Memory bundle',
                detail=f'store preserved but manifest not written ({self.manifest_detail})',
                error_stream=False,
            )
        self.notify(
            'info' if self.dry_run else 'ok',
            'Keychain',
            detail=(
                'would preserve; bundle remains decryptable'
                if self.dry_run
                else 'preserved — bundle stays decryptable'
            ),
            error_stream=False,
        )

    def _finish(self):
        # Honest exit: every irreversible boundary has its own failure bit. A
        # linked physical store also fails even when its logical link was removed.
        store_residue = self.purge and any(
            r.item.kind == 'purge-store-residue' for r in self.system_reports
        )
        ok = (
            not self.errors
            and self.manifest_ok
            and not self.payload_failed
            and not self.key_material_failed
            and not self.custody_failed
            and not store_residue
        )
        if not self.dry_run and ok:
            self.complete_step('final-state-verified')
        if self.dry_run:
            verdict = 'would uninstall' if ok else 'uninstall preview could not complete'
        elif self.purge:
            verdict = (
                'purge incomplete — encrypted payload could not be fully removed'
                if self.payload_failed else
                'purge incomplete — key material remains after payload erasure'
                if self.key_material_failed else
                'purge incomplete — non-content home residue remains'
                if self.custody_failed else
                'purge incomplete — store residue survived; see the warning above'
                if store_residue else
                'uninstalled and purged' if ok else 'purge incomplete'
            )
        else:
            verdict = 'uninstalled' if ok else 'uninstall incomplete'
        self.notify(
            'ok' if ok else 'fail',
            'Uninstall result',
            detail=verdict,
            error_stream=False,
        )
        if not self.dry_run and ok:
            if self.purge:
                self.notify('info', 'Home removed', detail='a later `daecore setup` starts fresh', persistent=True)
            else:
                self.notify('info', 'Memory kept', persistent=True,
                            detail='a later `daecore setup` adopts it; other workspaces were de-registered')
            self._command_notice()
        return types.UninstallResult(ok, verdict, runtime_left=self.leave_runtime)

    def _command_notice(self):
        """The `daecore` command is the one thing left. The launcher waiting for this uninstall
        removes it once the runtime is gone; otherwise the person runs its installer's command."""
        from daecore.relay_support.environment import LAUNCHER_REMOVES_COMMAND, handoff_value

        command = self.removal_command or 'uv tool uninstall daecore or pipx uninstall daecore, whichever installed it'
        if self.leave_runtime and handoff_value(LAUNCHER_REMOVES_COMMAND) == '1':
            self.notify('info', 'Daecore command', persistent=True,
                        detail=f'removed once this command exits; if it stays, run `{command}`')
        else:
            self.notify('warn', 'Daecore command remains', fix=command, persistent=True)
