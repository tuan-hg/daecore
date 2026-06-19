"""Apply setup plans and write files.

The CLI calls `apply_plans(plans)` after confirmation. Failures on
one host don't abort sibling hosts; the returned `ApplyReport` records
per-item status so the CLI can print a final summary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .merge import MergeAction, SetupError
from .plan import HostPlan, PlanItem


@dataclass
class ApplyOutcome:
    """One file's apply result.

    `status` is one of: `written`, `noop`, `skipped`, `failed`.
    `error` is populated only on `failed`.
    """

    item: PlanItem
    status: str
    error: str | None = None


@dataclass
class ApplyReport:
    """Aggregate report for one full `daecore setup` run."""

    outcomes: list[ApplyOutcome] = field(default_factory=list)

    @property
    def written(self) -> int:
        return sum(1 for o in self.outcomes if o.status == 'written')

    @property
    def noop(self) -> int:
        return sum(1 for o in self.outcomes if o.status == 'noop')

    @property
    def sidecars(self) -> int:
        return sum(1 for o in self.outcomes if o.status == 'sidecar')

    @property
    def failed(self) -> int:
        return sum(1 for o in self.outcomes if o.status == 'failed')

    @property
    def all_ok(self) -> bool:
        return self.failed == 0


def apply_plans(
    plans: list[HostPlan],
    *,
    dry_run: bool = False,
    skip_customized: bool = True,
    sidecar_customized: bool = False,
) -> ApplyReport:
    """Walk `plans` and write any items whose action requires it.

    `dry_run=True` records what would happen without touching disk.

    `sidecar_customized=True` writes the rendered template next to the
    customized file as `<target>.new` and refuses to overwrite the
    customized file itself — NOT a 3-way merge; the operator resolves
    the diff manually after the sidecar lands.  Takes precedence over
    `skip_customized` when both are set.

    `skip_customized=True` (the default for non-`--refresh-templates` paths)
    leaves CUSTOMIZED files in place with a status='skipped' record.
    """
    report = ApplyReport()
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action == MergeAction.NOOP:
                report.outcomes.append(ApplyOutcome(item=item, status='noop'))
                continue
            if action == MergeAction.ORPHAN_FILE_NO_MARKER:
                report.outcomes.append(
                    ApplyOutcome(
                        item=item,
                        status='skipped',
                        error=item.merge_plan.rationale or 'not safe to overwrite',
                    )
                )
                continue
            if action == MergeAction.CUSTOMIZED:
                if sidecar_customized:
                    outcome = _write_sidecar(item, dry_run=dry_run)
                    report.outcomes.append(outcome)
                    continue
                if skip_customized:
                    report.outcomes.append(
                        ApplyOutcome(
                            item=item,
                            status='skipped',
                            error=(
                                'customised since install; re-run with '
                                '--refresh-templates to resolve.'
                            ),
                        )
                    )
                    continue
            if dry_run:
                report.outcomes.append(ApplyOutcome(item=item, status='written'))
                continue
            try:
                _ensure_writable(item.target_path)
                item.engine.apply(item.target_path, item.merge_plan)
                report.outcomes.append(ApplyOutcome(item=item, status='written'))
            except SetupError as exc:
                report.outcomes.append(
                    ApplyOutcome(item=item, status='failed', error=str(exc))
                )
            except OSError as exc:
                report.outcomes.append(
                    ApplyOutcome(item=item, status='failed', error=f'I/O: {exc}')
                )
    return report


def _write_sidecar(item: PlanItem, *, dry_run: bool) -> ApplyOutcome:
    """Write ``<target>.new`` next to a CUSTOMIZED file.

    The sidecar carries the rendered template the engine would have
    installed; the customized file on disk is untouched.  Operator
    resolves the diff manually and removes ``.new`` once satisfied.

    Returns status='sidecar' on success, status='failed' on I/O error.
    """
    payload = item.merge_plan.payload
    if payload is None:
        return ApplyOutcome(
            item=item,
            status='failed',
            error='CUSTOMIZED plan carried no payload; cannot write sidecar',
        )
    sidecar_path = item.target_path.with_name(item.target_path.name + '.new')
    if dry_run:
        return ApplyOutcome(item=item, status='sidecar')
    try:
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        sidecar_path.write_text(payload, encoding='utf-8', newline='\n')
    except OSError as exc:
        return ApplyOutcome(item=item, status='failed', error=f'sidecar I/O: {exc}')
    return ApplyOutcome(item=item, status='sidecar')


def _ensure_writable(path: Path) -> None:
    """Create parent dirs if missing; raise OSError if path itself is not writable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not _is_writable(path):
        raise OSError(f'{path} is not writable.')


def _is_writable(path: Path) -> bool:
    try:
        with open(path, 'ab'):
            return True
    except OSError:
        return False
