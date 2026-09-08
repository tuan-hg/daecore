"""The internal `_drift-plan` protocol adapter.

This is a host-internal JSON bridge, hidden from every help inventory. It
exists because the process performing a side-by-side update still has the old
package imported and must ask the newly installed runtime which of its own
semantic fingerprints differ. The rules and evidence reads belong to
:mod:`daecore.reconcile`; this adapter only loads the plan and emits exactly
one schema-versioned JSON object.

Read-only by construction: the parser route carries no arguments beyond the
exact spelling, dispatch skips every autonomous housekeeping side effect for
it, and the plan itself never executes a migration. The payload names the
emitting runtime's installed version so the caller can refuse an answer that
came from a different runtime than the one it launched.
"""
from __future__ import annotations

from daecore.cli import exit_codes

_DRIFT_JSON_SCHEMA = 2


def cmd_drift_plan(args) -> int:
    """Emit this runtime's read-only migration plan for update handoff."""
    del args  # the closed protocol accepts no arguments
    try:
        from daecore import __version__
        from daecore.config.update import prepare_configuration
        from daecore.inference import profile
        from daecore.reconcile import plan_current

        runtime_version = __version__
        # Older updaters trust this response after installing the candidate.
        # Clean data cannot certify an obsolete serving profile as complete.
        active = profile.active_profile()
        if active.provenance == 'corrupt':
            raise profile.ProfileError(active.detail)
        if not profile.is_selectable(active.profile.profile_id):
            successor = profile.successor_for(active.profile)
            raise profile.ProfileError(
                f'execution profile {active.profile.profile_id} requires '
                f'update to {successor.profile_id}; run `daecore update`'
            )
        prepared = prepare_configuration()
        plan = plan_current(prepared.config, verify_stamps=True)
    except Exception as exc:  # noqa: BLE001 - internal machine boundary
        from daecore.cli import machine

        machine.emit_error(str(exc), schema_version=_DRIFT_JSON_SCHEMA)
        return exit_codes.FAILED
    return _emit_drift_json(plan, runtime_version, configuration_pending=prepared.requires_conversion)


def _emit_drift_json(plan, runtime_version: str, *, configuration_pending: bool = False) -> int:
    """Machine surface: the plan as one versioned JSON object.

    Reports drift without ever executing. The internal caller keys on the
    exit code or the ``drift`` field and validates ``runtime_version``
    against the runtime it launched. Payload evolves additive-only under
    one schema integer; a deliberate protocol break bumps it.
    """
    from daecore.cli import machine

    planned = [{'name': rule.name, 'command': list(rule.command)} for rule in plan]
    if configuration_pending:
        planned.insert(0, {'name': 'configuration', 'command': ['update']})
    machine.emit_success({
        'drift': bool(planned),
        'planned': planned,
        'runtime_version': runtime_version,
    }, schema_version=_DRIFT_JSON_SCHEMA)
    return exit_codes.DRIFT if planned else exit_codes.OK


__all__ = ['cmd_drift_plan']
