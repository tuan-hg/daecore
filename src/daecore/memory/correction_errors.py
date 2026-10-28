"""Refusals shared by correction application and cancellation."""


class CorrectionError(ValueError):
    """A supersede/revert was structurally refused — unknown/already-superseded
    target, source-anchored class, or unknown correction."""



class CorrectionTargetChangedError(CorrectionError):
    """A prepared correction's target or replacement is no longer eligible."""

    code = 'correction_target_changed'



class PendingCorrectionCollisionError(CorrectionTargetChangedError):
    """The requested replacement belongs to a different unfinished correction."""

    code = 'pending_correction_collision'



class CorrectionDependencyError(CorrectionError):
    """An undo would invalidate independent work or lacks retained inverse facts."""

    code = 'correction_has_dependents'



class CurrentReplacementRequiredError(CorrectionTargetChangedError):
    """Reopening an ancestor must explicitly replace its current successor."""

    code = 'current_replacement_required'
