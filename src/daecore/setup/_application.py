"""Apply one approved setup plan while retaining target records and writer custody."""
from __future__ import annotations

import hashlib
import sys

from daecore import term

from . import execute
from ._contracts import ResolvedSetupPlan
from ._planning import validate_setup_plan
from .execute import ApplyOutcome
from .interaction import print_apply_report
from .merge.types import SetupError
from .plan import HostPlan


def apply_setup_plan(
    plan: ResolvedSetupPlan,
    *,
    flow=None,
    connected: bool = False,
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
            'Setup blocked by uninstall state',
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
            'fail', 'Host configuration writer unavailable',
            detail=term.reason(exc), stream=sys.stderr,
        )
        return 1
    if attempt.lease is None:
        term.step(
            'fail', 'Host configuration writer busy',
            detail=attempt.decision.reason, stream=sys.stderr,
        )
        return 1
    try:
        return _SetupApplication(plan, flow=flow, connected=connected).apply()
    finally:
        attempt.lease.release()



class _SetupApplication:
    """Keep the write sequence explicit while each phase owns its failure report."""

    def __init__(self, plan: ResolvedSetupPlan, *, flow=None, connected=False):
        self.plan = plan
        self.opts = plan.options
        self.plans = list(plan.host_plans)
        self.relay_plan = plan.relay
        if self.relay_plan is None:
            raise ValueError('setup apply requires a fully resolved relay plan')
        self.relay_dependent_items = list(plan.relay_dependent_items)
        self.flow = flow
        self.connected = connected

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
        print_apply_report(report, render_verdict=not self.connected)
        rc = 0 if report.all_ok and not relay_failed else 1
        if not self._complete_record(report):
            rc = 1
        if rc == 0:
            rc = self._record_success()
        self._finish(report, rc)
        return rc

    def _validate(self):
        stale = validate_setup_plan(self.plan)
        if stale:
            term.step(
                'fail',
                'Setup plan is stale',
                detail=f'{stale}; nothing was changed',
                stream=sys.stderr,
            )
            if self.flow is not None:
                self.flow.finish(
                    'failed',
                    detail='approved host plan no longer matches disk; nothing changed',
                )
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
            term.step(
                'fail',
                'Setup target record',
                detail=f'{exc}; nothing was changed',
                stream=sys.stderr,
            )
            if self.flow is not None:
                self.flow.finish('failed', detail='setup target record could not be saved; nothing changed')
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
                'Stable relay',
                detail=relay_detail,
                stream=sys.stdout,
            )
        elif self.relay_plan.error:
            term.step('warn', 'Stable relay', detail=self.relay_plan.error, stream=sys.stdout)
        return relay_failed

    def _write_hosts(self, relay_failed):
        relay_blocked_items = self.relay_dependent_items if relay_failed else []
        if relay_blocked_items:
            hosts = ', '.join(sorted({hp.host for hp, _ in relay_blocked_items}))
            term.step(
                'fail', 'Relay path',
                detail='could not provision the stable MCP relay copy -- refusing '
                       f'to write relay-referencing config for: {hosts}',
                stream=sys.stdout,
            )

        skip_customized = not self.opts.refresh_templates and not self.opts.force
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
        with term.task('Applying host configurations', stream=sys.stdout) as _t:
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
                        error=(
                            'stable MCP relay copy is missing on disk; refusing to '
                            'write a config that would reference it'
                        ),
                    )
                )
            _t.stop(
                'fail' if report.failed else 'ok',
                detail=(
                    f'written={report.written} '
                    f'noop={report.noop} failed={report.failed}'
                ),
            )
        return report

    def _complete_record(self, report):
        from daecore.setup.record import read_record, updated_record, write_record

        # A retired target leaves the record only once its removal was written;
        # a declined, skipped or failed removal stays for the next run.
        written = {id(outcome.item) for outcome in report.outcomes if outcome.status == 'written'}
        unremoved = [
            item.retires
            for host_plan in self.plans
            if host_plan.enabled
            for item in host_plan.items
            if item.retires is not None and id(item) not in written
        ]
        try:
            write_record(updated_record(read_record(), self.record_hosts, self.record_current, unremoved))
        except (OSError, SetupError) as exc:
            term.step(
                'fail',
                'Setup target record',
                detail=f'{exc}; the earlier record still names every target',
                stream=sys.stderr,
            )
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

    def _finish(self, report, rc):
        if self.flow is not None:
            self.flow.stage(
                'verify',
                'Verifying host configuration',
                detail=(
                    f'written={report.written}; '
                    f'noop={report.noop}; failed={report.failed}'
                ),
            )
            self.flow.finish(
                'ready' if rc == 0 else 'failed',
                detail=(
                    f'host configuration verified; written={report.written}; '
                    f'unchanged={report.noop}'
                    if rc == 0
                    else 'required host actions remain unresolved'
                ),
            )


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
