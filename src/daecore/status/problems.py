"""The problems ``daecore status`` can find, one entry each.

The screen's state row, its ``Needs attention`` row, its closing mark and the JSON's ``degradation``
all read this list, so none of them can report a problem the others leave out.
"""
from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daecore.status.snapshot import SystemStatusSnapshot


@dataclass(frozen=True, slots=True)
class Problem:
    """One problem in the words a person would use; JSON keeps its code.

    Each names one next step: its own fix, the Doctor findings that explain it, or the screen row that does both.
    """

    words: str
    # Whether a snapshot holds it. Without one, only the read that met the problem can name it.
    found: Callable[[SystemStatusSnapshot], bool] | None = None
    # What the state row says needs attention.
    state: str | None = None
    # What clears it, where Doctor would have nothing to say.
    fix: str | None = None
    # What Doctor reports for it, each with its own fix; status sends its reader there.
    doctor: tuple[str, ...] = ()
    # The screen explains it in a row of its own that says what clears it, so ``Needs attention`` does not repeat it.
    own_row: bool = False


def _leftover_record(snapshot: SystemStatusSnapshot) -> bool:
    """A service's record that matches no running service. While Daecore is blocked or disabled
    nothing may start to replace the record, so only the block or the switch is worth naming."""
    return (snapshot.runtime.state == 'orphan' and snapshot.startup_block is None
            and snapshot.workspace.user_sentinel_state == 'enabled')


def _setup_unfinished(snapshot: SystemStatusSnapshot) -> bool:
    """The service answers, but this installation's models never passed their check."""
    daemon = snapshot.daemon
    return daemon.state == 'running' and (daemon.readiness or {}).get('posture') == 'model-free'


def _stopped_operation(snapshot: SystemStatusSnapshot) -> bool:
    """An update, restore or similar work whose process ended before it finished. Records that
    cannot be read also ask for recovery; they are their own problem."""
    return snapshot.maintenance.get('integrity') == 'ok' and bool(snapshot.maintenance.get('recovery_required'))


# In the order the JSON lists them.
PROBLEMS: dict[str, Problem] = {
    'not_set_up': Problem('Daecore is not set up', own_row=True),
    'startup_blocked': Problem(
        'an uninstall keeps Daecore from starting', lambda s: s.startup_block is not None,
        state='startup blocked by an uninstall', own_row=True),
    'settings_invalid': Problem(
        'the settings file is invalid', lambda s: bool(s.settings.get('error')), own_row=True),
    'home_unsafe': Problem("other accounts can change Daecore's folder", own_row=True),
    'home_location_record_damaged': Problem(
        "the record of Daecore's location is damaged", doctor=('home_location_record_damaged',)),
    'home_location_override_disagrees': Problem(
        'DAECORE_HOME names a different folder than the recorded location', doctor=('home_location_override_disagrees',)),
    'workspace_registry_unreadable': Problem(
        'the workspace list cannot be read',
        doctor=('code_reference_records_unavailable', 'workspace_registry_unavailable',
                'workspace_registry_rename_required')),
    'sync_policy_unreadable': Problem(
        'the sync setting cannot be read', lambda s: bool(s.sync.error),
        fix='choose it again with `daecore sync --auto` or `daecore sync --off`'),
    'background_task_status_unreadable': Problem(
        'background task status cannot be read', lambda s: bool(s.background_tasks['error']),
        doctor=('background_state_invalid', 'background_state_unavailable')),
    'background_tasks_failed': Problem(
        'a background task failed',
        lambda s: not s.background_tasks['error'] and bool(s.background_tasks['failed_tasks']), own_row=True),
    'store_locked': Problem(
        'memory is locked', lambda s: s.daemon.locked, doctor=('store_locked', 'storage_external_block')),
    'daemon_identity_mismatch': Problem(
        'another process answers on the Daecore port', doctor=('service_unresponsive', 'transport_credential_unproven')),
    'daemon_health_unavailable': Problem(
        'Daecore did not report its health', doctor=('service_unresponsive', 'service_busy')),
    'user_disable_state_unreadable': Problem(
        'the on/off state cannot be read', lambda s: s.workspace.user_sentinel_state == 'indeterminate',
        fix="give your account access to the file `disabled` in Daecore's folder"),
    'workspace_disable_state_unreadable': Problem(
        "this workspace's on/off state cannot be read",
        lambda s: s.workspace.workspace_sentinel_state == 'indeterminate',
        fix="give your account access to `disabled-workspaces` in Daecore's folder"),
    # Doctor cannot plan its index check without the pointer this read needs, so it would have no fix to give.
    'index_generation_unreadable': Problem(
        'the index cannot be read',
        fix='rebuild it with `daecore refresh --all`; if that fails, it names the file this version cannot use'),
    'runtime_state_unreadable': Problem(
        'the runtime state cannot be read', state='runtime repair required',
        doctor=('runtime_pointer_broken', 'provider_crashed')),
    'runtime_pointer_broken': Problem(
        'the active runtime is missing', lambda s: s.runtime.state == 'broken', state='runtime repair required',
        doctor=('runtime_pointer_broken',)),
    'runtime_ownership_unresolved': Problem(
        "the service's record does not match what is running", _leftover_record,
        state='runtime ownership unresolved', fix='daecore restart'),
    'runtime_rollback_unreadable': Problem(
        'rollback evidence cannot be read', lambda s: bool(s.runtime.rollback_error), own_row=True),
    'index_rebuild_deferred': Problem(
        'an index rebuild is pending', lambda s: s.index.rebuild_deferred, fix='daecore refresh --all'),
    'control_unsafe': Problem(
        'other accounts can change the maintenance records',
        lambda s: s.maintenance.get('integrity') == 'control_unsafe', own_row=True),
    'maintenance_evidence_invalid': Problem(
        'maintenance records need attention',
        lambda s: s.maintenance.get('integrity') not in {None, 'ok', 'control_unsafe'}, own_row=True),
    'maintenance_recovery_required': Problem(
        'an operation stopped part way', _stopped_operation, own_row=True),
    'setup_unfinished': Problem(
        'setup has not prepared the models', _setup_unfinished, state='setup not finished', fix='daecore setup'),
    'models_unavailable': Problem(
        'local models are unavailable', lambda s: s.models is None or s.models.posture == 'unavailable',
        doctor=('required_model_missing', 'model_functional_probe_failed')),
}


def find_problems(snapshot: SystemStatusSnapshot, reported: Collection[str]) -> tuple[str, ...]:
    """The code of every problem in ``snapshot``. ``reported`` holds those a read met while building it.

    Each reason the running service refuses its tools follows, under the code its read gate gives it.
    """
    found = [code for code, problem in PROBLEMS.items()
             if code in reported or (problem.found is not None and problem.found(snapshot))]
    return tuple(dict.fromkeys((*found, *(refusal['code'] for refusal in snapshot.daemon.read_refusals or ()))))


__all__ = ['PROBLEMS', 'Problem', 'find_problems']
