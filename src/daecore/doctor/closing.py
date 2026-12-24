"""Doctor's closing words: what decided the result, then how the other checks ended."""
from __future__ import annotations

from collections import Counter

from daecore import term
from daecore.doctor.contracts import CheckResult, DoctorResult, DoctorVerdict, ScanCompleteness

_COULD_NOT_RUN = 'could not run'
_ATTENTION = 'needs attention'
_ENDED = {DoctorVerdict.PASS: 'passed', DoctorVerdict.FAILED: 'failed', DoctorVerdict.ATTENTION: _ATTENTION,
          DoctorVerdict.NOT_APPLICABLE: 'not applicable'}
# The first of these that any check ended with decides the result.
_PROBLEMS = ('failed', _COULD_NOT_RUN, _ATTENTION)
# A scan that did not run every check; an invalidated one has its own screen.
_SCANS = {ScanCompleteness.PARTIAL: 'not complete', ScanCompleteness.INTERRUPTED: 'stopped early'}


def _ended(check: CheckResult) -> str:
    """How a check ended; one without evidence counts as a check that could not run."""
    return _COULD_NOT_RUN if check.evidence_gap else _ENDED[check.verdict]


def _in_words(number: int, ending: str, noun: str | None = None) -> str:
    """``1 needs attention`` or, with ``noun``, ``2 checks need attention``."""
    if ending == _ATTENTION and number != 1:
        ending = 'need attention'
    return f'{term.count(number, noun) if noun else f"{number:,}"} {ending}'


def closing_words(result: DoctorResult) -> tuple[str, str]:
    """What decided the result, such as ``1 check failed``, and how the other checks ended, such as
    ``25 passed · 1 needs attention``. Only the first part takes the result's colour."""
    ended = Counter(_ended(check) for area in result.areas for check in area.checks)
    problems = [ending for ending in _PROBLEMS if ended[ending]]
    gaps = [_SCANS[result.scan.completeness]] if result.scan.completeness in _SCANS else []
    if not result.evidence_persisted:
        gaps.append('results not saved')
    lead, counts = '', [_in_words(ended[ending], ending) for ending in ('passed', *problems[1:], 'not applicable')
                        if ended[ending]]
    if problems:
        lead = _in_words(ended[problems[0]], problems[0], 'check')
    elif gaps:
        lead, gaps = gaps[0].capitalize(), gaps[1:]
    elif ended['passed'] > 1:
        lead, counts = f'All {ended["passed"]:,} checks passed', counts[1:]
    return lead, ' · '.join((*counts, *gaps))


__all__ = ['closing_words']
