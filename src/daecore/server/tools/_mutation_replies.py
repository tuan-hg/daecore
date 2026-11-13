"""The replies the correction and annotation tools share: a finished or refused packet, a domain failure's
reply, a preflight refusal, and the model declaration every mutation admits first."""
from __future__ import annotations

from daecore.memory.correction import CorrectionTargetChangedError
from daecore.memory.correction_dependencies import CorrectionIsolationError
from daecore.server.attribution import InvalidModelDeclaration, declared_model
from daecore.server.packets import PendingToolResult, exception_outcome, failure_text


def finish(factory, *, outcome: str, code: str | None = None,
           error: str | None = None, retryable: bool = False, **fields):
    """One correction package; ``isError`` when ``code`` is set."""
    return PendingToolResult(factory(outcome=outcome, ok=code is None, code=code, error=error, retryable=retryable,
                                     duration_ms=0, **fields))


def failed(factory, code: str, message: str, *, refused: bool = True, **fields):
    """A refused request, or with ``refused=False`` Daecore's own failure, its text unchanged."""
    return finish(factory,
                  outcome='refused' if refused else 'error', code=code, error=message, **fields)


def failed_from(factory, exc, **fields):
    """A domain exception's failure, refused or Daecore's own by ``exception_outcome``.

    Its only shown time is in the clock refusal, so the reply takes the request
    calendar here.
    """
    from daecore.time_utils import calendar as process_calendar

    retryable = bool(getattr(exc, 'retryable', False))
    if isinstance(exc, CorrectionTargetChangedError):
        fields['action'] = 'Read the target and replacement again before choosing a correction.'
    if isinstance(exc, CorrectionIsolationError):
        return failed(factory, exc.code, str(exc), refused=False, retryable=retryable,
                      action=str(exc), by='agent' if retryable else 'operator', **fields)
    return failed(factory, exc.code, failure_text(exc, process_calendar()),
                  refused=exception_outcome(exc) == 'refused', retryable=retryable, **fields)


def preflight_refusal(factory, refusal, **fields):
    return finish(factory, outcome='refused', code=refusal.code,
                  error=refusal.message, **fields)


def admit_model(factory, model):
    """Admit the declared model before any side effect; a bad value refuses."""
    try:
        return declared_model(model), None
    except InvalidModelDeclaration as exc:
        return None, failed(factory, 'invalid_model', str(exc), refused=True)


__all__ = ['admit_model', 'failed', 'failed_from', 'finish', 'preflight_refusal']
