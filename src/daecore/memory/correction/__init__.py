"""Changes saved memories: replaces, merges, retires, readopts and undoes. Other code uses only these names."""
from daecore.memory.records.correction_history.dates import first_recorded_at
from daecore.memory.records.correction_history.errors import (
    CorrectionDependencyError,
    CorrectionError,
    CorrectionTargetChangedError,
    CurrentReplacementRequiredError,
    PendingCorrectionCollisionError,
    SealedUndoConflict,
)

from .dependencies import CorrectionIsolationError, dependency_scope, source_view
from .inspection import FROZEN_NOTE, dependents_shown, inspect_correction
from .request import (
    CorrectionRefused,
    CorrectionRequest,
    NamedReplacement,
    Replacement,
    apply_correction,
    check_correction,
    replacement_content,
    require_citable,
    require_reason,
    require_takeover,
    require_target_count,
)
from .transaction import commit_under_lock, merge_records, readopt_record, supersede_record
from .undo import InverseEvidence, prepare_cancellation_inverse, revert_correction

__all__ = [
    'FROZEN_NOTE',
    'CorrectionDependencyError',
    'CorrectionError',
    'CorrectionIsolationError',
    'CorrectionRefused',
    'CorrectionRequest',
    'CorrectionTargetChangedError',
    'CurrentReplacementRequiredError',
    'InverseEvidence',
    'NamedReplacement',
    'PendingCorrectionCollisionError',
    'Replacement',
    'SealedUndoConflict',
    'apply_correction',
    'check_correction',
    'commit_under_lock',
    'dependency_scope',
    'dependents_shown',
    'first_recorded_at',
    'inspect_correction',
    'merge_records',
    'prepare_cancellation_inverse',
    'readopt_record',
    'replacement_content',
    'require_citable',
    'require_reason',
    'require_takeover',
    'require_target_count',
    'revert_correction',
    'source_view',
    'supersede_record',
]
