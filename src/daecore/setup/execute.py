"""Apply setup plans and write files.

The CLI calls `apply_plans(plans)` after confirmation. Failures on
one host don't abort sibling hosts; the returned `ApplyReport` records
per-item status so the CLI can print a final summary.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from daecore import file_probe
from daecore.exception_text import SINCE_REVIEW
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.setup.merge._publish import write_latest
from daecore.setup.merge.types import UNPLACED_ACTIONS, MergeAction, MergePlan, SetupError

from .hosts import validate_opencode_configuration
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
    skip_customized: bool = True,
    sidecar_customized: bool = False,
) -> ApplyReport:
    """Walk `plans` and write any items whose action requires it.

    `sidecar_customized=True` writes the rendered template next to the
    customized file as `<target>.new` and refuses to overwrite the
    customized file itself — NOT a 3-way merge; the operator resolves
    the diff manually after the sidecar lands.  Takes precedence over
    `skip_customized` when both are set.

    `skip_customized=True` (the default for non-`--refresh-templates` paths)
    leaves CUSTOMIZED files in place with a status='skipped' record.
    """
    require_operation_authority(
        Authority.HOST_INTEGRATION,
        Effect.MUTATE,
    )
    report = ApplyReport()
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action == MergeAction.NOOP:
                try:
                    _apply_item(item, None)
                except SetupError as exc:
                    report.outcomes.append(ApplyOutcome(item=item, status='failed', error=str(exc)))
                    continue
                report.outcomes.append(ApplyOutcome(item=item, status='noop'))
                continue
            if action in UNPLACED_ACTIONS:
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
                    stale = _preimage_mismatch(item)
                    if stale:
                        report.outcomes.append(
                            ApplyOutcome(item=item, status='failed', error=stale)
                        )
                        continue
                    outcome = _write_sidecar(item)
                    report.outcomes.append(outcome)
                    continue
                if skip_customized:
                    report.outcomes.append(
                        ApplyOutcome(
                            item=item,
                            status='skipped',
                            error=(
                                'unmarked content differs from Daecore\'s entry; re-run '
                                'with --refresh-templates to review it.'
                            ),
                        )
                    )
                    continue
            # CUSTOMIZED is deliberately non-writable when an engine is
            # called directly: the plan alone does not prove that an
            # operator approved replacing their edits. Reaching this
            # branch with ``skip_customized=False`` is that approval.
            # Hand the engine an action-effective copy instead of
            # weakening its direct-call safety boundary or claiming a
            # write after a whole-file engine correctly did nothing.
            approved_plan = (
                replace(item.merge_plan, action=MergeAction.STALE_REFRESH)
                if action is MergeAction.CUSTOMIZED
                else item.merge_plan
            )
            try:
                written = _apply_item(item, approved_plan)
                report.outcomes.append(ApplyOutcome(item=item, status='written' if written else 'noop'))
            except SetupError as exc:
                report.outcomes.append(
                    ApplyOutcome(item=item, status='failed', error=str(exc))
                )
            except OSError as exc:
                report.outcomes.append(
                    ApplyOutcome(item=item, status='failed', error=f'I/O: {exc}')
                )
    return report


def validate_plan_preimages(
    plans: list[HostPlan],
    *,
    include_customized: bool,
) -> str | None:
    """Validate target uniqueness and every approved setup preimage."""
    seen_targets: dict[str, Path] = {}
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            if host_plan.host == 'opencode' and item.retires is None and item.engine.name == 'json-patch':
                try:
                    validate_opencode_configuration(item.target_path)
                except (SetupError, OSError, ValueError) as exc:
                    return str(exc)
            target_key = os.path.normcase(str(item.target_path.resolve(strict=False)))
            prior = seen_targets.get(target_key)
            if prior is not None:
                return (
                    f'{item.target_path}: setup plan targets the same file more than once '
                    f'(also {prior}); refusing ambiguous writes'
                )
            seen_targets[target_key] = item.target_path
            action = item.merge_plan.action
            if action in UNPLACED_ACTIONS:
                continue
            if action == MergeAction.CUSTOMIZED and not include_customized:
                continue
            try:
                _settle(item, None)()
            except SetupError as exc:
                return f'{item.target_path}: {exc}'
    return None


# A file other programs also write can change while setup runs, as Claude Code's `~/.claude.json` does
# about twice a minute. The review approved only Daecore's entry in it, so for these actions setup plans
# the same change again on the latest bytes, keeps everything else, and refuses when Daecore's entry is
# not as the review read it or the action changed. An approved replacement of a person's own edit
# (CUSTOMIZED) and a file that appeared or vanished still need exactly the bytes the review read.
_MERGED_AGAIN = frozenset({MergeAction.NOOP, MergeAction.MERGE_SECTION, MergeAction.MERGE_KEYS,
                           MergeAction.STALE_REFRESH})
_LOST_SWAPS = 3


def _settle(item: PlanItem, plan: MergePlan | None):
    """Check the target against the review; then return the write of ``plan``, or ``None`` with nothing to write.

    A file Daecore owns outright must still hold the bytes the review read. In a file other programs also
    write, only Daecore's entry is held to the review.
    """
    def settle():
        stale = _preimage_mismatch(item)
        if not stale:
            return None if plan is None else _write(item, plan, item.expected_content_hash)
        if not _merges_again(item) or stale != SINCE_REVIEW['content']:
            raise SetupError(stale)
        try:
            current = item.target_path.read_bytes()
            replanned, entry = item.replan(current.decode('utf-8'))
        except FileNotFoundError:
            raise SetupError(SINCE_REVIEW['existence']) from None
        except OSError as exc:
            raise SetupError(f'could not validate target preimage: {exc}') from exc
        except UnicodeDecodeError as exc:
            raise SetupError(f'it is no longer UTF-8 text: {exc.reason}') from exc
        if replanned.action is MergeAction.NOOP:
            return None  # It already holds what the review approved.
        if replanned.action is not item.merge_plan.action or entry != item.reviewed_entry:
            raise SetupError(SINCE_REVIEW['entry'])
        return None if plan is None else _write(item, replanned, hashlib.sha256(current).hexdigest())
    return settle


def _merges_again(item: PlanItem) -> bool:
    return item.replan is not None and item.merge_plan.action in _MERGED_AGAIN


def _write(item: PlanItem, plan: MergePlan, preimage: str | None):
    def write() -> None:
        _ensure_writable(item.target_path)
        item.engine.apply(item.target_path, plan, preimage=preimage)
    return write


def _apply_item(item: PlanItem, plan: MergePlan | None) -> bool:
    return write_latest(_settle(item, plan), attempts=_LOST_SWAPS if _merges_again(item) else 1)


def _preimage_mismatch(item: PlanItem) -> str | None:
    """Return a fail-closed stale-plan reason for one target, else ``None``."""
    error = getattr(item, 'preimage_error', None)
    if error:
        return str(error)
    expected_exists = getattr(item, 'expected_exists', None)
    if expected_exists is None:
        return 'setup plan is missing a target preimage; refusing stale write'
    path = item.target_path
    try:
        if (item.engine.name == 'skill-file'
                or item.retires is not None and 'shared.skill.daecore-management@1' in item.retires.removal.sentinels):
            from daecore.setup.merge.skill_file import validate_skill_path

            validate_skill_path(path)
        actual_exists = file_probe.path_exists(path)
        if actual_exists != expected_exists:
            return SINCE_REVIEW['existence']
        if not actual_exists:
            return None
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return f'could not validate target preimage: {exc}'
    if actual_hash != getattr(item, 'expected_content_hash', None):
        return SINCE_REVIEW['content']
    return None


def _write_sidecar(item: PlanItem) -> ApplyOutcome:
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
    try:
        from daecore._atomic_file import publish_bytes

        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        if not publish_bytes(sidecar_path, payload.encode('utf-8'), overwrite=False):
            raise OSError('sidecar already exists; preserve or remove it before retrying')
    except OSError as exc:
        return ApplyOutcome(item=item, status='failed', error=f'sidecar I/O: {exc}')
    return ApplyOutcome(item=item, status='sidecar')


def _ensure_writable(path: Path) -> None:
    """Raise OSError if an existing target is not writable; never create one.

    The probe opens without ``O_CREAT``, so a target deleted since planning
    stays deleted and publication reports that change. Publication creates a
    new file's missing directories itself.
    """
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise OSError(f'{path} is not writable.') from exc
    os.close(descriptor)
