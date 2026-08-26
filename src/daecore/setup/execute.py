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

from daecore._atomic_file import atomic_write_bytes
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect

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
                stale = _preimage_mismatch(item)
                if stale:
                    report.outcomes.append(
                        ApplyOutcome(item=item, status='failed', error=stale)
                    )
                    continue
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
                                'customised since install; re-run with '
                                '--refresh-templates to resolve.'
                            ),
                        )
                    )
                    continue
            stale = _preimage_mismatch(item)
            if stale:
                report.outcomes.append(
                    ApplyOutcome(item=item, status='failed', error=stale)
                )
                continue
            try:
                _ensure_writable(item.target_path)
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
                item.engine.apply(item.target_path, approved_plan)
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
            target_key = os.path.normcase(str(item.target_path.resolve(strict=False)))
            prior = seen_targets.get(target_key)
            if prior is not None:
                return (
                    f'{item.target_path}: setup plan targets the same file more than once '
                    f'(also {prior}); refusing ambiguous writes'
                )
            seen_targets[target_key] = item.target_path
            action = item.merge_plan.action
            if action == MergeAction.ORPHAN_FILE_NO_MARKER:
                continue
            if action == MergeAction.CUSTOMIZED and not include_customized:
                continue
            mismatch = _preimage_mismatch(item)
            if mismatch:
                return f'{item.target_path}: {mismatch}'
    return None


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
        actual_exists = path.exists()
        if actual_exists != expected_exists:
            return 'target existence changed after setup plan resolution'
        if not actual_exists:
            return None
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return f'could not validate target preimage: {exc}'
    if actual_hash != getattr(item, 'expected_content_hash', None):
        return 'target content changed after setup plan resolution'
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


def provision_stable_relay(
    *,
    source: Path | None = None,
    payload: bytes | None = None,
    expected_exists: bool | None = None,
    expected_hash: str | None = None,
) -> Path | None:
    """Copy the active runtime's ``mcp_relay.py`` to the stable, GC-immune path.

    Host MCP configs render the relay-script arg as
    ``daecore.paths.relay_script_path()`` -- ``<home>/relay/mcp_relay.py`` --
    never the versioned runtime copy the side-by-side updater's keep-2 GC can
    later sweep (see ``relay_script_path``'s own docstring for the full
    rationale). ``daecore setup`` calls this on every real (non-check,
    non-dry-run) run so the copy exists before any host tries to launch it;
    ``daecore.daemon.update`` publishes the candidate relay before every
    runtime flip so activation cannot select a daemon that only the old,
    request-bounded relay knows how to reach.

    ``source`` is the file to copy; defaults to the CURRENTLY IMPORTABLE
    ``daecore.scripts.mcp_relay`` module's own file. Setup always runs INSIDE
    the runtime whose relay should be published, so importing it here is
    safe -- unlike the relay module itself, which must stay import-free of
    ``daecore`` (see its own docstring).

    This low-level helper reports failure as None rather than raising. The
    resolved setup executor treats that as a failed prerequisite and withholds
    every host write that would reference the stable path; it never publishes
    a success-shaped host configuration pointing at a missing relay. Returns
    the destination path on success.

    The copy itself is atomic (see :func:`atomic_copy_file`): every host MCP
    config that resolves points at this one stable path, so a reader must
    never observe a half-written file here, and a failed copy must never
    corrupt whatever relay was already serving those hosts.
    """
    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)
    if source is None and payload is None:
        try:
            import daecore.scripts.mcp_relay as _relay_module
        except ImportError:
            return None
        module_file = getattr(_relay_module, '__file__', None)
        if not module_file:
            return None
        source = Path(module_file)

    if payload is None:
        if source is None or not source.is_file():
            return None
        try:
            payload = source.read_bytes()
        except OSError:
            return None

    from daecore.paths import relay_script_path
    dest = relay_script_path()
    try:
        if expected_exists is not None:
            actual_exists = dest.exists()
            if actual_exists != expected_exists:
                return None
            if actual_exists:
                actual_hash = hashlib.sha256(dest.read_bytes()).hexdigest()
                if actual_hash != expected_hash:
                    return None
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if not atomic_write_bytes(dest, payload):
        return None
    return dest
