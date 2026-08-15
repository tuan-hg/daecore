"""Fast, catalog-driven Doctor orchestration and presentation."""

from daecore.doctor.standard.contracts import (
    AreaResult,
    CheckResult,
    DoctorResult,
    DoctorVerdict,
    FindingResult,
    RepairResult,
)
from daecore.doctor.standard.engine import assemble_standard_result, roll_up_area
from daecore.doctor.standard.runner import StandardDoctorRunner
from daecore.doctor.standard.session import run_standard_doctor

__all__ = [
    "AreaResult",
    "CheckResult",
    "DoctorResult",
    "DoctorVerdict",
    "FindingResult",
    "RepairResult",
    "StandardDoctorRunner",
    "assemble_standard_result",
    "roll_up_area",
    "run_standard_doctor",
]
