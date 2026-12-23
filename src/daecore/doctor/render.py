"""Doctor's screen: each area as one row, its problems beneath it, then the counts."""
from __future__ import annotations

import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from daecore import term
from daecore.doctor.contracts import (
    ASSURANCE_RECORD_CHANGED,
    AreaPresentation,
    AreaResult,
    CheckResult,
    DoctorResult,
    DoctorVerdict,
    ScanCompleteness,
)
from daecore.doctor.findings import action_for_reason, detail_for_counts, message_for_reason
from daecore.doctor.progress import DoctorTimes
from daecore.term.safety import safe_text

TITLE = 'Checking Daecore'
# Shown while Doctor waits for other Daecore work to pause, so it reads an unchanging installation.
WAITING = "Waiting for Daecore's background work to finish"
# What a voided scan names in words: parts of the shared subject and the assurance record. A check's
# own subject is named by its check. Each label says whether it takes "them" rather than "it".
_CHANGED_LABELS = {
    'runtime': ("the installed program", False),
    'configuration': ("Daecore's settings file (daecore.toml)", False),
    'workspace_registry': ("the workspace list (workspaces.toml)", False),
    'retired_workspace_registry': ("the old settings file (config.toml)", False),
    'key': ("the encryption key", False),
    'meta_store': ("Daecore's metadata store (meta.enc)", False),
    'project_stores': ("the memory store", False),
    'generation': ("the search index", False),
    ASSURANCE_RECORD_CHANGED: ("Daecore's health records", True),
}
# Each area settles as one row of Doctor's flow; its problems sit beneath it.
_AREA_ROWS = {
    AreaPresentation.PASS: ('ok', None),
    AreaPresentation.ATTENTION: ('warn', 'needs attention'),
    AreaPresentation.FAILED: ('fail', 'failed'),
    AreaPresentation.UNVERIFIED: ('warn', 'could not run'),
    AreaPresentation.NOT_APPLICABLE: ('skip', 'not applicable'),
}
# Areas a command that only wants problems leaves out when nothing is listed beneath them.
_QUIET_AREAS = frozenset({AreaPresentation.PASS, AreaPresentation.NOT_APPLICABLE})
# How the verdict names a scan that did not run every check; an unfinished scan has its own screen.
_SCAN_STATES = {ScanCompleteness.PARTIAL: 'not complete', ScanCompleteness.INTERRUPTED: 'stopped early'}
# Guidance that is only "Run `command`." reads as the bare command on a fix: line.
_SINGLE_COMMAND = re.compile(r'Run `([^`]+)`\.')
# Each check's mark and its colors.
_MARKS = {
    AreaPresentation.PASS: ("✓", ("green",)),
    AreaPresentation.ATTENTION: ("▲", ("yellow", "bold")),
    AreaPresentation.FAILED: ("✗", ("red", "bold")),
    AreaPresentation.NOT_APPLICABLE: ("–", ("dim",)),
    AreaPresentation.UNVERIFIED: ("▲", ("yellow", "bold")),
}
# How the closing counts name each verdict, in their order; an evidence gap counts as a check that could not run.
_COULD_NOT_RUN = 'could not run'
_COUNTED = {DoctorVerdict.PASS: 'passed', DoctorVerdict.FAILED: 'failed', DoctorVerdict.ATTENTION: 'need attention',
            DoctorVerdict.NOT_APPLICABLE: 'not applicable'}
_COUNT_ORDER = ('passed', 'failed', _COULD_NOT_RUN, 'need attention', 'not applicable')
_DIAGNOSTICS = (('findings', 'Finding'), ('repairs', 'Repair'), ('breaches', 'Breach'))


@dataclass(frozen=True, slots=True)
class _Page:
    """Where a result is written and how fully."""

    stream: Any
    width: int
    verbose: bool

    def beneath(self, text: str, *, dim: bool = False, least: int = 1) -> list[str]:
        """``text`` wrapped under a check's own text, like every other screen's problems."""
        lines = term.wrap_text(safe_text(text), max(least, self.width - 6))
        return ['      ' + (term.style(line, 'dim', stream=self.stream) if dim else line) for line in lines]


def _row_lines(check: CheckResult, page: _Page) -> list[str]:
    """A check's mark and name; anything but a pass adds a dim dash and its reason."""
    stream = page.stream
    glyph, styles = _MARKS[AreaPresentation.UNVERIFIED if check.evidence_gap else AreaPresentation(check.verdict.value)]
    mark, name = term.style(term.glyph(glyph, stream), *styles, stream=stream), safe_text(check.name)
    if check.verdict is DoctorVerdict.PASS:
        head, *rest = term.wrap_text(name, max(1, page.width - 6))
    else:
        reason = safe_text(check.message or message_for_reason(check.reason_code))
        head, *rest = term.wrap_text(f"{name} {term.glyph('—', stream)} {reason}", max(1, page.width - 6))
        head = head[:len(name)] + term.style(head[len(name):], 'dim', stream=stream)
        rest = [term.style(line, 'dim', stream=stream) for line in rest]
    return [f'    {mark} {head}', *('      ' + line for line in rest)]


def _timing_lines(check: CheckResult, page: _Page, seconds: float | None) -> list[str]:
    """When the check ran, as status shows times, and how long it took; JSON keeps the instant and digest."""
    from daecore.time_utils import parse_time

    observed = parse_time(check.observed_at) if check.observed_at else None
    if observed is None:
        return []
    took = '' if seconds is None else f' · {term.fmt_secs(seconds)}'
    return ["      " + term.style(f"checked {term.format_when(observed)}{took}", "dim", stream=page.stream)]


def check_lines(check: CheckResult, *, width: int, verbose: bool, stream, seconds: float | None = None) -> list[str]:
    """One check: its row, its numbers and, for a problem, its evidence above its fix.

    A passing check shows its evidence only with ``verbose``, which also adds when each check ran.
    """
    page = _Page(stream, width, verbose)
    problem = check.verdict is not DoctorVerdict.PASS
    lines = _row_lines(check, page)
    if numbers := _count_note(check):
        lines += page.beneath(numbers, dim=True, least=12)
    if problem or verbose:
        for detail in check.details:
            lines += page.beneath(detail)
    if problem and check.action:
        lines += term.fix_lines(_fix_text(check.action), indent="      ", width=max(23, width), stream=stream)
    if verbose:
        lines += _timing_lines(check, page, seconds)
    return lines


def _count_note(check: CheckResult) -> str | None:
    """Show problems and gaps in coverage even when every test that ran passed."""
    skipped = bool(check.counts.get('keyword_probe_skipped'))
    if check.verdict is DoctorVerdict.PASS and not skipped and check.reason_code != 'workspace_folders_unlisted':
        return None
    numbers = detail_for_counts(check.reason_code, {**check.counts, **check.measures})
    gap = '1 keyword test skipped (no suitable word in the sample)' if skipped else None
    return ' · '.join(filter(None, (numbers, gap))) or None


def _listed(check: CheckResult, *, verbose: bool) -> bool:
    """Whether a check has a row: every problem, a passing check with a note, and with --verbose every check."""
    if verbose or check.verdict not in {DoctorVerdict.PASS, DoctorVerdict.NOT_APPLICABLE}:
        return True
    return check.verdict is DoctorVerdict.PASS and _count_note(check) is not None


def summary_status(
    areas: Iterable[AreaResult], verdict: DoctorVerdict, *, completed: bool,
) -> str:
    """Use the same human failure distinction in full and connected reports."""
    presentations = {area.presentation for area in areas}
    if not completed or AreaPresentation.FAILED in presentations:
        return "fail"
    if verdict is DoctorVerdict.FAILED:
        return "warn" if AreaPresentation.UNVERIFIED in presentations else "fail"
    if verdict is DoctorVerdict.ATTENTION:
        return "warn"
    return "ok"


def tally(areas: Iterable[AreaResult]) -> str:
    """How many checks ended each way, such as ``24 passed · 1 failed``."""
    ended = Counter(_COULD_NOT_RUN if check.evidence_gap else _COUNTED[check.verdict]
                    for area in areas for check in area.checks)
    return ' · '.join(f'{ended[label]} {label}' for label in _COUNT_ORDER if ended[label])


def _span(spans: Iterable[tuple[float, float]]) -> float:
    """The time from the first start to the last end, so overlapping checks count once."""
    spans = tuple(spans)
    return max(end for _start, end in spans) - min(start for start, _end in spans) if spans else 0.0


def _fix_text(action: str) -> str:
    """A ``fix:`` line's text: guidance that is only "Run `command`." shows as the bare command."""
    command = _SINGLE_COMMAND.fullmatch(action)
    return command.group(1) if command else action


def _changed_text(result: DoctorResult) -> str:
    """What moved during a voided scan, as one sentence without its full stop."""
    labels = {check.check_id: (f"what the {check.name} check reads", False) for area in result.areas for check in area.checks}
    labels |= _CHANGED_LABELS
    changed = [labels[name] for name in result.scan.changed if name in labels]
    if not changed:
        return "Something Doctor was reading changed while it ran"
    *others, last = (phrase for phrase, _them in changed)
    joined = f"{', '.join(others)} and {last}" if others else last
    pronoun = 'them' if others or changed[0][1] else 'it'
    return f"{joined[0].upper()}{joined[1:]} changed while Doctor was reading {pronoun}"


def _render_unfinished(result: DoctorResult, output) -> None:
    """A voided scan: every check shares one cause, so it is said once, with the way forward."""
    reason = next((check.reason_code for area in result.areas for check in area.checks if check.reason_code),
                  'subject_identity_changed')
    if reason == 'subject_identity_unverified':
        detail = "Doctor could not recheck what it had read, so it kept no results. Nothing was found wrong."
    else:
        detail = (f"{_changed_text(result)}. Doctor discards a run when something it is checking changes, "
                  "so no result mixes two versions. Nothing was found wrong.")
    action = action_for_reason(reason)
    term.step('warn', 'Doctor could not finish', detail=detail, fix=_fix_text(action) if action else None,
              persistent=True, stream=output)


def _render_area(area: AreaResult, page: _Page, spans: Mapping[str, tuple[float, float]], *, only_problems: bool) -> None:
    """One area's row with the time its checks spanned, then each check it lists."""
    listed = [check for check in area.checks if _listed(check, verbose=page.verbose)]
    if only_problems and not listed and area.presentation in _QUIET_AREAS:
        return
    status, detail = _AREA_ROWS[area.presentation]
    spent = _span(spans[check.check_id] for check in area.checks if check.check_id in spans)
    term.step(status, area.name, detail=detail, elapsed=term.fmt_secs(spent) if spent else None,
              persistent=True, stream=page.stream)
    for check in listed:
        seconds = _span((spans[check.check_id],)) if check.check_id in spans else None
        lines = check_lines(check, width=page.width, verbose=page.verbose, stream=page.stream, seconds=seconds)
        term.block('\n'.join(lines), stream=page.stream, styled=True)


def _render_times(times: DoctorTimes | None, output) -> None:
    """The run's phases, once its checks were timed."""
    if times is None or not times.spans:
        return
    phases = (('preparing', times.preparing), ('checks', _span(times.spans.values())), ('saving', times.saving))
    term.step('info', 'Time', detail=' · '.join(
        f'{name} {term.fmt_secs(seconds)}' for name, seconds in phases if seconds is not None),
        persistent=True, stream=output)


def _render_diagnostics(diagnostics: Mapping[str, Any] | None, output) -> None:
    """The open findings, repairs and breaches the health records hold."""
    if not diagnostics:
        return
    for name, label in _DIAGNOSTICS:
        for item in diagnostics.get(name, ()):
            text = ' · '.join(str(item[key]) for key in ('name', 'recipe', 'issue_key', 'state', 'reason_code')
                              if item.get(key) is not None)
            term.step('info', label, detail=text, persistent=True, stream=output)
    if diagnostics.get('truncated'):
        term.step('info', 'Showing at most 20 of each kind', persistent=True, stream=output)


def _finish(result: DoctorResult, flow) -> None:
    """Close the flow with the counts and what kept the run from being complete or saved."""
    parts = [tally(result.areas), _SCAN_STATES.get(result.scan.completeness, '')]
    if not result.evidence_persisted:
        parts.append('results not saved')
    status = "fail" if result.blocker else summary_status(result.areas, result.verdict, completed=result.completed)
    flow.finish({'ok': 'complete', 'warn': 'partial', 'fail': 'failed'}[status],
                title=' · '.join(part for part in parts if part) or None)


def render_human(result: DoctorResult, *, flow, verbose: bool = False, stream=None,
                 times: DoctorTimes | None = None, only_problems: bool = False) -> None:
    """Close Doctor's flow: each area as one row with its time, its problems beneath it, then the counts.

    ``flow`` is the flow the checks ran in, or a child flow inside another command's flow, such as setup's
    final check, which keeps that command's verdict. ``verbose`` adds every check with its own time, and the
    run's phases. ``only_problems`` leaves out an area that passed with nothing beneath it, for a command
    whose own verdict already says the checks passed.
    """
    output = stream or sys.stdout
    if result.scan.completeness is ScanCompleteness.INVALIDATED:
        _render_unfinished(result, output)
        flow.finish('failed', title='Not finished · no results kept')
        return
    # A spare column keeps a full-width problem line from wrapping on its own.
    page = _Page(output, term.term_width(output) - 1, verbose)
    for area in result.areas:
        _render_area(area, page, times.spans if times is not None else {}, only_problems=only_problems)
    if verbose:
        _render_times(times, output)
        _render_diagnostics(result.diagnostics, output)
    if result.blocker is not None:
        # What held the run back is its own problem: the checks may have run and only saving failed. The
        # owner stays in JSON; the screen says what happened and how to clear it.
        action = result.blocker.get('action')
        term.step('fail', message_for_reason(result.blocker.get('reason_code')),
                  fix=_fix_text(action) if action else None, persistent=True, stream=output)
    _finish(result, flow)


__all__ = ['TITLE', 'WAITING', 'check_lines', 'render_human', 'summary_status', 'tally']
