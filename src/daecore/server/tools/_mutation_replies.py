"""The replies every memory-changing tool shares: a finished or refused packet, a domain failure's reply, a
preflight refusal, and the model declaration every mutation admits first."""
from __future__ import annotations

from daecore.memory.citation_resolution import CitationsRefused
from daecore.memory.correction import CorrectionTargetChangedError
from daecore.memory.correction_dependencies import CorrectionIsolationError
from daecore.server.attribution import InvalidModelDeclaration, declared_model
from daecore.server.packets import PendingToolResult, failure_text, write_outcome
from daecore.server.reads.refused_citations import RefusedCitations
from daecore.server.refusals import next_step


def finish(factory, *, outcome: str, code: str | None = None,
           error: str | None = None, retirement: dict | None = None, **fields):
    """One write's reply; ``isError`` when ``code`` is set. A refusal over a retired memory
    carries ``retirement``, saying how it was retired and what replaced it."""
    packet = factory(outcome=outcome, ok=code is None, code=code, error=error, duration_ms=0, **fields)
    if retirement is not None:
        packet['retirement'] = retirement
    return PendingToolResult(packet)


def failed(factory, code: str, message: str, *, refused: bool | None = None, **fields):
    """A refused request or Daecore's own failure, as its code decides unless ``refused`` says. Its text is unchanged."""
    outcome = write_outcome(code) if refused is None else 'refused' if refused else 'error'
    return finish(factory, outcome=outcome, code=code, error=message, **fields)


def failed_from(factory, exc, *, resolver_for=None, **fields):
    """A domain exception's failure. The clock refusal shows a time, so the reply takes the request calendar here.
    ``resolver_for`` looks up what could replace a refused citation, once the write has let go of the store."""
    from daecore.time_utils import calendar as process_calendar

    fields.setdefault('field', getattr(exc, 'field', None))
    if exc.code == 'target_retired' and getattr(exc, 'memory_id', None) and fields.get('retirement') is None:
        fields['retirement'] = retirement_of(exc.memory_id)
    if exc.code == 'target_retired' and getattr(exc, 'entry', None):
        # The memory being written is fine; only what it cites was retired.
        fields['action'] = ('Change the citation the error names: cite the current memory `retirement` names, or '
                            'other current evidence.')
    if exc.code == 'memory_changed' and isinstance(exc, CorrectionTargetChangedError):
        fields['action'] = 'Read the target and replacement again before choosing a correction.'
    retirement = fields.get('retirement') or {}
    if exc.code == 'memory_retired' and 'retirement_revision' not in retirement:
        # Readoption needs the token, which a retirement with a current replacement, or with a path that cannot be
        # established, never carries: that replacement is corrected instead, and any other path inspected first.
        fields['action'] = ('Correct the current replacement `retirement` names as `current_id` with correct_memory, '
                            'or save different wording.' if retirement.get('current_id')
                            else next_step('readoption_ineligible').action)
    if isinstance(exc, CorrectionIsolationError):
        # One code for a check that ran out of time and for one that met unreadable memory; the error says which.
        return failed(factory, exc.code, str(exc), refused=False, retryable=exc.retryable,
                      action=str(exc), by='agent' if exc.retryable else 'operator', **fields)
    reply = failed(factory, exc.code, failure_text(exc, process_calendar()), **fields)
    if isinstance(exc, CitationsRefused):
        reply.refused_citations = RefusedCitations(exc.refused, resolver_for)
        first, *others = reply.refused_citations.items()
        # `error` already describes the first.
        reply.packet['citations_refused'] = [{name: first[name] for name in ('citation', 'code')}, *others]
    return reply


def preflight_refusal(factory, refusal, **fields):
    return finish(factory, outcome='refused', code=refusal.code, error=refusal.message,
                  retirement=refusal.retirement, field=refusal.field, **fields)


def retirement_of(memory_id: str) -> dict | None:
    """How a memory found retired while a write held the store was retired, read once the write let go."""
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.records.revisions import MemoryRevisionError
    from daecore.server.lifecycle import get_context

    try:
        return review_retirement(get_context().memory_store().database, memory_id).facts
    except MemoryRevisionError:
        return None  # Gone since: the refusal's message still names it.


def admit_model(factory, model):
    """Admit the declared model before any side effect; a bad value refuses."""
    try:
        return declared_model(model), None
    except InvalidModelDeclaration as exc:
        return None, failed(factory, 'invalid_model', str(exc), refused=True)


__all__ = ['admit_model', 'failed', 'failed_from', 'finish', 'preflight_refusal', 'retirement_of']
