"""Run the same ordered removal phases for a command or journal recovery."""
from __future__ import annotations

import os

from daecore.term import reason

from . import uninstall_types as types
from ._uninstall_memory import KeptMemory, PurgedMemory
from ._uninstall_runtime import remove_root, stop_daemon

_DELETING_REST = 'Deleting the index, models and backups'


class RemovalExecution:
    """Take one approved plan apart in its fixed order. The journal records each step that finished."""

    def __init__(self, plan: types.ApprovedUninstallPlan, checkpoint, completed_steps, on_notice,
                 leave_runtime: bool = False):
        self.checkpoint = checkpoint
        self.on_notice = on_notice
        self.leave_runtime = leave_runtime
        self.items = plan.items
        self.dry_run = plan.dry_run
        self.purge = plan.purge
        self.system_home = plan.system_home
        self.completed = set(completed_steps)
        self.host_reports: list[types.UninstallReport] = []
        self.system_reports: list[types.UninstallReport] = []
        self._memory = PurgedMemory(self, plan) if plan.purge else KeptMemory(self, plan)

    def notify(self, level, label, *, detail='', error_stream=False, persistent=False):
        if self.on_notice is not None:
            self.on_notice(types.UninstallNotice(level, label, detail, error_stream, persistent))

    def starting(self, label: str) -> None:
        """Name the work that starts. A preview does none of it."""
        if self.on_notice is not None and not self.dry_run:
            self.on_notice(types.starting(label))

    def complete_step(self, step: str) -> None:
        if self.checkpoint is not None:
            self.checkpoint(step)
        self.completed.add(step)

    def run(self) -> types.UninstallResult:
        for allowed in (self._targets_are_current, self._stop_daemon, self._remove_document_reader):
            if not allowed():
                return types.UninstallResult(False, 'approved uninstall did not complete')
        if self.purge:
            self._remove_moved_from_folders()
        self._unwire()
        self._reduce()
        # A refused reduction (blast-radius guard: dangerous root / no ownership
        # marker) means the directory was NOT treated as a Daecore home — no
        # manifest may be written into it and no bundle rows may be claimed.
        refused = any(report.item.kind == 'refuse-home-reduction' for report in self.system_reports)
        if not refused:
            self._memory.apply()
        self._report_what_stayed()
        if not refused:
            self._memory.report_problem()
        return self._finish()

    def rest_is_gone(self) -> bool:
        """Whether everything around the memory went: no agent file failed and nothing in the home stayed."""
        return not self._has(self.host_reports, 'error') and not self._has(self.system_reports, 'error', 'skip')

    @staticmethod
    def _has(reports: list[types.UninstallReport], *statuses: str) -> bool:
        return any(report.status in statuses for report in reports)

    def _targets_are_current(self) -> bool:
        from daecore.setup.uninstall import validate_uninstall_plan

        stale_targets = validate_uninstall_plan(self.items)
        for failure in stale_targets:
            self.notify('fail', 'Approved uninstall plan is stale',
                        detail=f'{failure.item.target_path}: {failure.detail}', error_stream=True)
        return not stale_targets

    def _stop_daemon(self) -> bool:
        if self.dry_run:
            return True  # A preview stops nothing; its review says what uninstall would do.
        self.starting('Stopping Daecore')
        if 'daemon-stopped' in self.completed:
            self.notify('skip', 'Stop Daecore', detail='already completed')
            return True
        stop_status, stop_detail = stop_daemon(self.system_home)
        if stop_status == 'failed':
            self.notify('fail', 'Stop Daecore', detail=stop_detail, error_stream=True)
            return False
        if stop_status != 'stopped':
            self.notify('skip', 'Stop Daecore', detail=stop_detail)
        self.complete_step('daemon-stopped')
        return True

    def _remove_document_reader(self) -> bool:
        if os.name != 'nt' or self.dry_run:
            return True
        from daecore.decoder_installation import Installation

        self.starting('Removing the document reader')
        try:
            Installation(self.system_home).uninstall()
        except (OSError, RuntimeError) as error:
            self.notify('fail', 'Could not remove document decoder access', detail=reason(error), error_stream=True)
            return False
        return True

    def _remove_moved_from_folders(self):
        """Finish what home moves left outside the home: nothing runs after a purge to do it.

        Their removal checks the live installation, so it runs before the home is taken apart.
        What it cannot remove is named with its path, and the purge still completes. Preflight
        names these folders in the purge plan.
        """
        from daecore.daemon.relocation.retirement import left_by_moves, remove_for_purge

        if self.dry_run or 'moves-finished' in self.completed:
            return
        self.starting('Deleting old folders')
        try:
            before = left_by_moves()
            left = remove_for_purge()
        except (OSError, RuntimeError, ValueError) as exc:
            self.notify('warn', 'Old folder', detail=f'what home moves left could not be checked: {reason(exc)}')
            return
        self._report_moved_from_folders(before, left)
        if not left:
            self.complete_step('moves-finished')

    def _report_moved_from_folders(self, before, left) -> None:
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

    def _unwire(self) -> None:
        """Host-config cleanup — the sentinel-preserving contract."""
        from daecore.setup.uninstall import apply_uninstall

        self.starting('Disconnecting your agents')
        self.host_reports = apply_uninstall(self.items, dry_run=self.dry_run)
        if not self.dry_run and not self._has(self.host_reports, 'error'):
            self.complete_step('host-unwired')

    def _reduce(self) -> None:
        """Reduce the installation home to the bundle; `runtime/` is routed
        through the busy-interpreter-tolerant remover so the running Windows
        venv can't crash the sweep."""
        from daecore.setup.uninstall_home import reduce_home_to_bundle

        if not self.dry_run and 'home-reduced' in self.completed:
            return
        self.starting(_DELETING_REST)
        self.system_reports = reduce_home_to_bundle(
            self.system_home, dry_run=self.dry_run, remove_runtime=self._remove_runtime)
        # A runtime left for the launcher is not gone yet, so a recovery must still see this step as open.
        if not self.dry_run and not self._has(self.system_reports, 'error', 'deferred'):
            self.complete_step('home-reduced')

    def _remove_runtime(self, runtime_root):
        if not self.leave_runtime:
            self.starting('Deleting the program files')
        report = remove_root(runtime_root, dry_run=self.dry_run, leave_for_launcher=self.leave_runtime)
        self.starting(_DELETING_REST)
        return report

    def _report_what_stayed(self) -> None:
        """A row for every refusal to delete, such as a linked path, then the warnings, then the errors."""
        reports = self.host_reports + self.system_reports
        for status, level in (('skip', 'skip'), ('warn', 'warn'), ('error', 'fail')):
            for report in reports:
                if report.status == status:
                    self.notify(level, report.item.target_path.name, detail=report.detail)

    def _finish(self) -> types.UninstallResult:
        # Honest exit: every irreversible boundary can fail the whole removal.
        problem = self._memory.problem()
        ok = problem is None and not self._has(self.host_reports + self.system_reports, 'error')
        if self.dry_run:
            verdict = 'would uninstall' if ok else 'uninstall preview could not complete'
        else:
            verdict = self._memory.done if ok else problem or self._memory.incomplete
        if not ok:
            self.notify('fail', 'Uninstall result', detail=verdict)
        elif not self.dry_run:
            self.complete_step('final-state-verified')
            self._memory.report_done()
        return types.UninstallResult(ok, verdict, runtime_left=self.leave_runtime)
