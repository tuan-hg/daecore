"""Complete installation-wide Deep Doctor campaigns."""

from daecore.doctor.deep.contracts import (
    DeepDoctorResult,
    DeepProviderRecord,
    DeepScanResult,
    DeepWorkPlan,
    PendingDeepProof,
    ScanCompleteness,
    ScanTerminal,
)
from daecore.doctor.deep.render import render_human, render_json
from daecore.doctor.deep.runner import DeepCampaignRunner


def run_deep_doctor(**kwargs):
    """Load the production Deep session lazily at the public package seam."""
    from daecore.doctor.deep.session import run_deep_doctor as _run

    return _run(**kwargs)


__all__ = [
    "DeepCampaignRunner",
    "DeepDoctorResult",
    "DeepProviderRecord",
    "DeepScanResult",
    "DeepWorkPlan",
    "PendingDeepProof",
    "ScanCompleteness",
    "ScanTerminal",
    "render_human",
    "render_json",
    "run_deep_doctor",
]
