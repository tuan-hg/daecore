"""Refusals shared by correction application and cancellation."""


class CorrectionError(ValueError):
    """A supersede/revert was structurally refused — unknown/already-superseded
    target, source-anchored class, or unknown correction."""



class CorrectionTargetChangedError(CorrectionError):
    """A correction refused over the state of its target or replacement, found while it held the store.

    ``code`` names the cause, as every tool reports it: the memory changed or is gone, it is retired, it is
    read from its source, or a retired replacement cannot reopen. ``memory_id`` names the memory concerned.
    """

    code = 'correction_target_changed'

    def __init__(self, message: str, *, code: str | None = None, memory_id: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.memory_id = memory_id



class PendingCorrectionCollisionError(CorrectionTargetChangedError):
    """The requested replacement belongs to a different unfinished correction."""

    code = 'pending_correction_collision'



class CorrectionDependencyError(CorrectionError):
    """An undo would invalidate independent work or lacks retained inverse facts.

    ``dependents`` names the saved work that relies on the replacement, as
    ``(kind, id)`` pairs, and ``replacement`` that memory; other causes leave both empty.
    """

    code = 'correction_has_dependents'

    def __init__(self, message: str, *, dependents: tuple[tuple[str, str], ...] = (),
                 replacement: str | None = None) -> None:
        super().__init__(message)
        self.dependents = dependents
        self.replacement = replacement


class SealedUndoConflict(CorrectionDependencyError):
    """Restoring this snapshot would contradict a completed local undo.

    ``replacement`` is set when the other device still uses the memory that undo removed here.
    """

    def __init__(self, correction_id: str, *, replacement: str | None = None) -> None:
        super().__init__(f'The incoming history conflicts with the sealed undo of {correction_id}.', replacement=replacement)
        self.correction_id = correction_id



class CurrentReplacementRequiredError(CorrectionTargetChangedError):
    """Reopening an ancestor must explicitly replace its current successor."""

    code = 'current_replacement_required'
