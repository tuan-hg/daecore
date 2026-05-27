"""Doctor — diagnostic checks + remediation + live status.

This subpackage owns the full ``daecore doctor`` surface:

- :mod:`daecore.doctor.checks` — diagnostic check registry + orchestrator.
- :mod:`daecore.doctor.remediation` — safety-tier classification + fixers
  consumed by ``daecore doctor --fix``.
- :mod:`daecore.doctor.live_status` — running-process snapshot used by
  doctor and by the live UI.

``cmd_doctor`` in :mod:`daecore.cli` is a thin caller of
:func:`run_all_checks` + :func:`report` + :func:`run_fix`.
"""

from daecore.doctor.checks import (
    CHECK_REGISTRY,
    find_check,
    report,
    run_all_checks,
    run_fix,
    safe_run_check,
    status_summary,
)
from daecore.doctor.remediation import (
    RemediationContext,
    RemediationOutcome,
    SafetyTier,
    classify,
    dispatch,
)
from daecore.doctor.signals import (
    DoctorFinding,
    DoctorStatus,
    EncStoreFailure,
)

__all__ = [
    'CHECK_REGISTRY',
    'DoctorFinding',
    'DoctorStatus',
    'EncStoreFailure',
    'find_check',
    'report',
    'run_all_checks',
    'run_fix',
    'safe_run_check',
    'status_summary',
    'RemediationContext',
    'RemediationOutcome',
    'SafetyTier',
    'classify',
    'dispatch',
]
