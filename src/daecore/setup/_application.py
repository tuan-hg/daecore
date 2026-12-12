"""Apply one approved setup plan while retaining target records and writer custody."""
from __future__ import annotations

import hashlib
import sys

from daecore import term

from . import execute
from ._contracts import UNFINISHED_UNINSTALL, ResolvedSetupPlan
from ._planning import validate_setup_plan
from .execute import ApplyOutcome
from .interaction import show_failed_writes
from .merge.types import SetupError
from .plan import HostPlan


def apply_setup_plan(
    plan: ResolvedSetupPlan,
    *,
    flow=None,
    allow_completed_uninstall: bool = False,
) -> int:
    """Apply one approved plan under the user-wide host-writer lease.

    ``allow_completed_uninstall`` is reserved for the enclosing install DAG:
    it permits that already-approved rebuild to restore host wiring while the
    completed full-uninstall tombstone continues fencing every daemon spawn.
    Pending or failed recovery always blocks, and standalone setup never opts
    into this exception.
    """
    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        recover_uninstall_transaction,
    )

    recovery = recover_uninstall_transaction()
    blocked = recovery.status in {
        RecoveryStatus.FAILED,
        RecoveryStatus.PENDING,
    } or (
        recovery.status is RecoveryStatus.UNINSTALLED
        and not allow_completed_uninstall
    )
    if blocked:
        term.step(
            'fail',
            UNFINISHED_UNINSTALL,
            detail=(
                'run `daecore setup` to rebuild the uninstalled system'
                if recovery.status is RecoveryStatus.UNINSTALLED
                else recovery.reason
            ),
            stream=sys.stderr,
        )
        return 1
    from daecore.lifecycle_gate import acquire_host_config_lease

    try:
        attempt = acquire_host_config_lease(operation='setup')
    except OSError as exc:
        term.step(
            'fail', 'Agent files cannot be changed now',
            detail=term.reason(exc), stream=sys.stderr,
        )
        return 1
    if attempt.lease is None:
        term.step(
            'fail', 'Another program is changing agent files',
            detail=attempt.decision.reason, stream=sys.stderr,
        )
        return 1
    try:
        return _SetupApplication(plan, flow=flow).apply()
    finally:
        attempt.lease.release()



class _SetupApplication:
    """Keep the write sequence explicit while each phase owns its failure report."""

    def __init__(self, plan: ResolvedSetupPlan, *, flow=None):
        self.plan = plan
        self.opts = plan.options
        self.plans = list(plan.host_plans)
        self.relay_plan = plan.relay
        if self.relay_plan is None:
            raise ValueError('setup apply requires a fully resolved relay plan')
        self.relay_dependent_items = list(plan.relay_dependent_items)
        self.flow = flow

    def apply(self):
        if not self._validate() or not self._record_targets():
            return 1
        # Approval and the durable target record precede every host-side write.
        if self.flow is not None:
            self.flow.stage(
                'apply',
                'Applying setup plan',
                detail='publishing relay and host configuration',
            )
        relay_failed = self._publish_relay()
        report = self._write_hosts(relay_failed)
        show_failed_writes(report)
        rc = 0 if report.all_ok and not relay_failed else 1
        if not self._complete_record(report):
            rc = 1
        if rc == 0:
            rc = self._record_success()
        self._finish(report, rc, relay_failed)
        return rc

    def _validate(self):
        stale = validate_setup_plan(self.plan)
        if stale:
            term.step('fail', 'Agent files changed after the review', detail=stale, stream=sys.stderr)
            if self.flow is not None:
                self.flow.finish('failed', title='Setup did not finish', detail='nothing changed')
            return False
        return True

    def _record_targets(self):
        # Every target this run may write enters the record before any is
        # written, so an interrupted run never leaves a file a later version
        # cannot find to remove.
        from daecore.setup.record import read_record, write_record

        self.record_hosts, self.record_current = _recorded_inputs(self.plans)
        try:
            write_record((*read_record(), *self.record_current))
        except (OSError, SetupError) as exc:
            term.step('fail', "Setup's record of its files was not saved", detail=str(exc), stream=sys.stderr)
            if self.flow is not None:
                self.flow.finish('failed', title='Setup did not finish', detail='nothing changed')
            return False
        return True

    def _publish_relay(self):
        relay_failed = False
        if self.relay_plan.needs_write:
            from daecore.daemon import runtime

            relay_detail = str(self.relay_plan.destination)
            if self.relay_plan.payload is None:
                relay_failed = True
                relay_detail = 'setup plan carries no approved relay bytes'
            else:
                try:
                    # The approved bytes or nothing: custody refuses a source or a
                    # stable copy that changed since the plan froze them.
                    runtime.publish_selected_relay(
                        approved_sha256=hashlib.sha256(self.relay_plan.payload).hexdigest(),
                        expected_destination_sha256=self.relay_plan.destination_hash,
                    )
                except runtime.RuntimeCustodyError as exc:
                    relay_failed = True
                    relay_detail = str(exc)
            term.step(
                'fail' if relay_failed else 'ok',
                'Local MCP connection',
                detail=relay_detail,
                stream=sys.stdout,
            )
        elif self.relay_plan.error:
            term.step('warn', 'Local MCP connection', detail=self.relay_plan.error, stream=sys.stdout)
        return relay_failed

    def _write_hosts(self, relay_failed):
        # Each file that needs a relay that failed to publish gets its own failure row.
        relay_blocked_items = self.relay_dependent_items if relay_failed else []

        skip_customized = not self.opts.refresh_templates
        # Interactive [y]/[a] and --yes approve the same customized replacements.
        # Sidecars remain an apply primitive but are not a second CLI meaning of yes.
        sidecar_customized = False
        # Withhold any relay-blocked items from what actually reaches disk --
        # `apply_plans` never learns they existed, so it cannot write them by
        # falling through some other branch. Everything else in `plans` is
        # unaffected: a failed relay copy blocks only the writes that would
        # reference it.
        plans_to_apply = self.plans
        if relay_blocked_items:
            blocked_ids = {id(item) for _host_plan, item in relay_blocked_items}
            plans_to_apply = [
                HostPlan(
                    host=host_plan.host,
                    enabled=host_plan.enabled,
                    items=[it for it in host_plan.items if id(it) not in blocked_ids],
                    skip_reason=host_plan.skip_reason,
                    planning_error=host_plan.planning_error,
                )
                if any(id(it) in blocked_ids for it in host_plan.items)
                else host_plan
                for host_plan in self.plans
            ]

        # Disk writes for every planned host action. The interactive
        # refresh/confirm prompts already ran above, so this region is
        # prompt-free and the spinner is guaranteed to reach .stop().
        with term.task('Writing agent files', stream=sys.stdout) as _t:
            report = execute.apply_plans(
                plans_to_apply,
                skip_customized=skip_customized,
                sidecar_customized=sidecar_customized,
            )
            for _host_plan, item in relay_blocked_items:
                report.outcomes.append(
                    ApplyOutcome(
                        item=item,
                        status='failed',
                        error='not written, because the local MCP connection it needs was not published',
                    )
                )
            # The failed files follow with their reasons, and the verdict counts them.
            _t.stop('fail' if report.failed else 'ok',
                    detail=None if report.failed else term.count(report.written, 'file') + ' written')
        return report

    def _complete_record(self, report):
        from daecore.setup.interaction import KEPT
        from daecore.setup.record import read_record, updated_record, write_record

        # A retired entry leaves the record once removed or verified absent.
        # A declined removal also reports a no-op, but still needs a later review.
        settled = {id(outcome.item) for outcome in report.outcomes
                   if outcome.status in ('written', 'noop') and not outcome.item.merge_plan.metadata.get(KEPT)}
        unremoved = [
            item.retires
            for host_plan in self.plans
            if host_plan.enabled
            for item in host_plan.items
            if item.retires is not None and id(item) not in settled
        ]
        try:
            write_record(updated_record(read_record(), self.record_hosts, self.record_current, unremoved))
        except (OSError, SetupError) as exc:
            term.step('fail', "Setup's record of its files was not updated",
                      detail=f'{exc}; the earlier record still lists every file', stream=sys.stderr)
            return False
        return True

    def _record_success(self):
        try:
            from daecore import __version__
            from daecore.assurance_runtime.builtin import reconcile_builtin_intents

            reconcile_builtin_intents(
                source="setup",
                source_version=__version__,
                managed_capability_ids=frozenset({
                    "host.integrations",
                    "models.acceleration",
                }),
                enabled_capability_ids=frozenset({"host.integrations", "models.acceleration"}),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            term.step(
                'fail',
                'Assurance intent registry',
                detail=term.reason(exc),
                stream=sys.stderr,
            )
            return 1
        if self.plan.setup_hash is not None:
            from daecore.config import write_setup_config_stamp
            from daecore.workspace.config_transaction import accept_active_authority

            if not (
                write_setup_config_stamp(self.plan.setup_hash)
                and accept_active_authority(self.plan.setup_hash)
            ):
                term.step(
                    'warn',
                    'Setup application receipt was not saved',
                    detail='host changes succeeded; rerun setup after restoring ~/.daecore writes',
                    stream=sys.stderr,
                )
        return 0

    def _finish(self, report, rc, relay_failed):
        """Focused setup's one verdict: connected, connected in part with what remains, already connected, or
        did not finish."""
        if self.flow is None:
            return
        from .interaction import KEPT
        from .merge.types import MergeAction
        from .review import connection_review, joined, new_session, replace_edits, start_once, title

        refreshing = self.opts.refresh_templates
        agents = connection_review(self.plan, refresh_templates=refreshing).agents
        subject = 'Agent connections' if refreshing or not agents else joined(agents)
        if rc != 0:
            self.flow.finish('failed', title='Setup did not finish', detail=(
                term.count(report.failed, 'file') + ' not written' if report.failed
                else 'the local MCP connection was not published' if relay_failed
                else 'the files were written, but setup could not record that'))
            return
        remaining, unowned, changed = [], 0, []
        kept = sum(bool(item.merge_plan.metadata.get(KEPT))
                   for host_plan in self.plans if host_plan.enabled for item in host_plan.items)
        for host_plan in self.plans:
            if not host_plan.enabled:
                continue
            actions = [item.merge_plan.action for item in host_plan.items]
            if MergeAction.AWAITS_HOST_FILE in actions:
                remaining.append(start_once(host_plan.host))
            if MergeAction.CUSTOMIZED in actions and not refreshing:
                remaining.append(f'{title(host_plan.host)} keeps your edits; {replace_edits(host_plan.host)} to '
                                 'replace them')
            unowned += actions.count(MergeAction.ORPHAN_FILE_NO_MARKER)
            if any(item.merge_plan.is_writable for item in host_plan.items) and host_plan.host != 'shared':
                changed.append(host_plan.host)
        if unowned:
            remaining.append(term.count(unowned, 'file') + " Daecore cannot prove it owns stayed as it was")
        written = report.written + (1 if self.relay_plan.needs_write else 0)
        session = (new_session(changed[0]) if len(changed) == 1
                   else 'start a new session in each agent app' if changed else None)
        # Files the person chose to keep at the refresh prompt are their choice, not a problem.
        kept_note = f'you kept {term.count(kept, "file")} as it was' if kept == 1 else (
            f'you kept {term.count(kept, "file")} as they were' if kept else None)
        if remaining:
            self.flow.finish('partial', title=f'{subject} {"refreshed" if refreshing else "connected"} in part',
                             detail='; '.join(remaining))
        elif written:
            self.flow.finish('complete', title=f'{subject} {"refreshed" if refreshing else "connected"}',
                             detail=' · '.join(part for part in (term.count(written, 'file') + ' written', kept_note,
                                                                 session) if part))
        elif kept:
            self.flow.finish('complete', title=f'{subject} unchanged', detail=kept_note)
        else:
            self.flow.finish('complete', title=f'{subject} {"already current" if refreshing else "already connected"}',
                             detail='nothing changed')


def _recorded_inputs(plans: list[HostPlan]):
    """The hosts an approved plan reconciles and the current targets it keeps.

    Every host the planner evaluated is reconciled, including one managed
    refresh then skipped: none of its files holds Daecore content any longer,
    so its entries need not outlive this run. A host left out of the
    selection, or whose planning failed, keeps its entries.
    """
    from daecore.setup.record import declared_targets, target_key

    keys = {
        target_key(item.target_path)
        for host_plan in plans
        if host_plan.enabled
        for item in host_plan.items
        if item.retires is None
    }
    hosts = tuple(host_plan.host for host_plan in plans if host_plan.evaluated)
    return hosts, tuple(
        target for target in declared_targets(hosts) if target_key(target.target_path) in keys
    )
