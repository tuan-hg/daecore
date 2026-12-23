"""Plain-language details and check counts for full Doctor output."""

from __future__ import annotations

import re
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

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
_PRESENTATION = {
    AreaPresentation.PASS: ("✓", "PASS", ("green",)),
    AreaPresentation.ATTENTION: (
        "▲",
        "ATTENTION",
        ("yellow", "bold"),
    ),
    AreaPresentation.FAILED: ("✗", "FAILED", ("red", "bold")),
    AreaPresentation.NOT_APPLICABLE: ("–", "N/A", ("dim",)),
    AreaPresentation.UNVERIFIED: ("▲", "UNVERIFIED", ("yellow", "bold")),
}


def check_lines(
    check: CheckResult,
    *,
    width: int,
    verbose: bool,
    stream,
    seconds: float | None = None,
) -> list[str]:
    """Render one nested proof with a left-edge status anchor."""
    presentation = (
        AreaPresentation.UNVERIFIED
        if check.evidence_gap
        else AreaPresentation(check.verdict.value)
    )
    raw_mark, _label, verdict_styles = _PRESENTATION[presentation]
    mark = term.style(
        term.glyph(raw_mark, stream),
        *verdict_styles,
        stream=stream,
    )
    problem = check.verdict is not DoctorVerdict.PASS
    name = safe_text(check.name)
    # A problem reads as every other screen's problem row: the check's name, then a dim dash and its reason.
    reason = safe_text(check.message or message_for_reason(check.reason_code)) if problem else ''
    wrapped = term.wrap_text(f"{name} {term.glyph('—', stream)} {reason}" if problem else name, max(1, width - 6))
    head, rest = wrapped[0], wrapped[1:]
    if problem:
        head = head[:len(name)] + term.style(head[len(name):], 'dim', stream=stream)
        rest = [term.style(line, 'dim', stream=stream) for line in rest]
    lines = [f'    {mark} {head}', *('      ' + line for line in rest)]
    # Everything below the row sits under its text, like every other screen's problems.
    if count_detail := _count_note(check):
        lines.extend(
            "      " + term.style(line, "dim", stream=stream)
            for line in term.wrap_text(safe_text(count_detail), max(12, width - 6))
        )
    # A problem's evidence sits under it, above its fix; a passing check's only with --verbose.
    if problem or verbose:
        for detail in check.details:
            lines.extend('      ' + line for line in term.wrap_text(safe_text(detail), max(1, width - 6)))
    if problem and check.action:
        lines.extend(term.fix_lines(_fix_text(check.action), indent="      ",
                                    width=max(23, width), stream=stream))
    if verbose and check.observed_at:
        from daecore.time_utils import parse_time

        # When the check ran, as status shows times, and how long it took; JSON keeps the
        # instant and evidence digest.
        observed = parse_time(check.observed_at)
        if observed is not None:
            took = '' if seconds is None else f' · {term.fmt_secs(seconds)}'
            lines.append("      " + term.style(f"checked {term.format_when(observed)}{took}", "dim", stream=stream))
    return lines


def _count_note(check: CheckResult) -> str | None:
    """Show problems and gaps in coverage even when every test that ran passed."""
    if check.counts.get('keyword_probe_skipped'):
        detail = detail_for_counts(check.reason_code, {**check.counts, **check.measures})
        return ' · '.join(filter(None, (detail, '1 keyword test skipped (no suitable word in the sample)')))
    if check.verdict is DoctorVerdict.PASS and check.reason_code != 'workspace_folders_unlisted':
        return None
    return detail_for_counts(check.reason_code, {**check.counts, **check.measures})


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
    checks = tuple(check for area in areas for check in area.checks)
    passed = sum(check.verdict is DoctorVerdict.PASS for check in checks)
    unavailable = sum(check.evidence_gap for check in checks)
    failed = sum(check.verdict is DoctorVerdict.FAILED and not check.evidence_gap for check in checks)
    attention = sum(check.verdict is DoctorVerdict.ATTENTION for check in checks)
    inapplicable = sum(check.verdict is DoctorVerdict.NOT_APPLICABLE for check in checks)
    parts = [f'{passed} passed'] if passed else []
    for count, label in ((failed, 'failed'), (unavailable, 'could not run'),
                         (attention, 'need attention'), (inapplicable, 'not applicable')):
        if count:
            parts.append(f'{count} {label}')
    return ' · '.join(parts)


ANALYZING = 'Analyzing'


@dataclass(frozen=True, slots=True)
class DoctorTimes:
    """How long a Doctor run took, in seconds.

    ``spans`` holds when each check began and ended, by health id, on one
    clock, so checks that ran at the same time overlap. ``preparing`` runs
    from the command's start to the first check, and ``saving`` from the last
    check to the saved results.
    """

    spans: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    preparing: float | None = None
    saving: float | None = None


class CheckTimer:
    """One running check: it fills that check's share of the bar and keeps when it began and ended."""

    def __init__(self, progress: CheckProgress, health_id: str, work_units: int) -> None:
        self._progress = progress
        self._health_id = health_id
        self._work_units = work_units
        self._started = time.monotonic()
        progress._fill(health_id, 0)

    def update(self, done: int) -> None:
        self._progress._fill(self._health_id, done * CheckProgress._SHARE // self._work_units)

    def end(self) -> None:
        self._progress._end(self._health_id, self._started)


class CheckProgress:
    """Doctor's live row: ``Analyzing...``, then a bar of its checks.

    The command shows the loader while the checks are prepared. The runner then
    fills one bar, which shows only its percentage: each check is an equal
    share, and a check that measures its own work fills its share as it goes.
    The results are saved after the last check. Checks may run at the same
    time, each through its own :class:`CheckTimer`, and :meth:`times` reports
    when each ran and how long preparing and saving took.
    """

    # Steps in each check's share of the bar, so a share fills smoothly.
    _SHARE = 100

    def __init__(self, stream=None) -> None:
        self._stream = stream or sys.stdout
        # Analyzing counts from here, through the loader and the bar after it.
        self._began = time.monotonic()
        self._lock = threading.Lock()
        self._task = None
        self._bar = None
        self._checks = 0
        self._ended = 0
        # The filled steps of each check still running, by health id.
        self._running: dict[str, int] = {}
        self._spans: dict[str, tuple[float, float]] = {}
        self._preparing: float | None = None
        self._saving_from: float | None = None
        self._saving: float | None = None

    def __call__(self, checks: int) -> CheckProgress:
        # The runner's progress factory, told how many checks will run.
        self._checks = checks
        return self

    def __enter__(self) -> CheckProgress:
        self.phase(None)
        self._preparing = time.monotonic() - self._began
        self._bar = term.Progress(ANALYZING, self._checks * self._SHARE, stream=self._stream,
                                  counts=False, show_eta=False, started=self._began)
        self._bar.__enter__()
        # The bar takes the loader's place at once, at 0%, not at the first check's end.
        self._bar.update(0)
        return self

    def __exit__(self, *_exc) -> None:
        with self._lock:
            bar, self._bar = self._bar, None
        # The command reports any failure itself, so the bar only clears.
        bar.close()
        self.phase('Saving the results')
        self._saving_from = time.monotonic()

    def phase(self, label: str | None) -> None:
        """Show ``label`` on the loader in place of what it showed; None clears it."""
        if self._task is not None:
            task, self._task = self._task, None
            task.stop()
        if self._saving_from is not None:
            self._saving, self._saving_from = time.monotonic() - self._saving_from, None
        if label is not None:
            self._task = term.task(label, stream=self._stream)
            self._task.__enter__()

    def begin(self, health, plan) -> CheckTimer:
        """Start timing one check; its timer fills the check's share as it reports work."""
        return CheckTimer(self, health.health_id, plan.work_units)

    def times(self) -> DoctorTimes:
        with self._lock:
            return DoctorTimes(dict(self._spans), self._preparing, self._saving)

    def _fill(self, health_id: str, steps: int) -> None:
        with self._lock:
            self._running[health_id] = steps
            self._draw()

    def _end(self, health_id: str, started: float) -> None:
        with self._lock:
            self._spans[health_id] = (started, time.monotonic())
            self._running.pop(health_id, None)
            self._ended += 1
            self._draw()

    def _draw(self) -> None:
        if self._bar is not None:
            self._bar.update(self._ended * self._SHARE + sum(self._running.values()))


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
    checks = {check.check_id: check.name for area in result.areas for check in area.checks}
    phrases: list[str] = []
    plural = False
    for name in result.scan.changed:
        if name in _CHANGED_LABELS:
            phrase, many = _CHANGED_LABELS[name]
        elif name in checks:
            phrase, many = f"what the {checks[name]} check reads", False
        else:
            continue
        phrases.append(phrase)
        plural = plural or many
    if not phrases:
        return "Something Doctor was reading changed while it ran"
    joined = phrases[0] if len(phrases) == 1 else f"{', '.join(phrases[:-1])} and {phrases[-1]}"
    pronoun = 'them' if plural or len(phrases) > 1 else 'it'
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


def render_human(result: DoctorResult, *, flow, verbose: bool = False, stream=None,
                 times: DoctorTimes | None = None, only_problems: bool = False) -> None:
    """Close Doctor's flow: each area as one row with its time, its problems beneath it, then the counts.

    ``flow`` is the flow the checks ran in, or a child flow inside another
    command's flow, such as setup's final check, which keeps that command's
    verdict. ``times`` holds what :class:`CheckProgress` measured: an area
    shows the span its checks ran. Beneath it are its problems and any passing
    check with a note; ``verbose`` adds every check, passing and not
    applicable, with its own time, and the run's phases. ``only_problems``
    leaves out an area that passed with nothing beneath it, for a command
    whose own verdict already says the checks passed.
    """
    output = stream or sys.stdout
    if result.scan.completeness is ScanCompleteness.INVALIDATED:
        _render_unfinished(result, output)
        flow.finish('failed', title='Not finished · no results kept')
        return
    spans = times.spans if times is not None else {}
    # A spare column keeps a full-width problem line from wrapping on its own.
    width = term.term_width(output) - 1
    for area in result.areas:
        listed = [check for check in area.checks if _listed(check, verbose=verbose)]
        if only_problems and not listed and area.presentation in _QUIET_AREAS:
            continue
        status, detail = _AREA_ROWS[area.presentation]
        spent = _span(spans[check.check_id] for check in area.checks if check.check_id in spans)
        term.step(status, area.name, detail=detail, elapsed=term.fmt_secs(spent) if spent else None,
                  persistent=True, stream=output)
        for check in listed:
            span = spans.get(check.check_id)
            lines = check_lines(check, width=width, verbose=verbose, stream=output,
                                seconds=None if span is None else span[1] - span[0])
            if lines:
                term.block('\n'.join(lines), stream=output, styled=True)
    if verbose and spans:
        phases = (('preparing', times.preparing), ('checks', _span(spans.values())), ('saving', times.saving))
        term.step('info', 'Time', detail=' · '.join(
            f'{name} {term.fmt_secs(seconds)}' for name, seconds in phases if seconds is not None),
            persistent=True, stream=output)
    if verbose and result.diagnostics:
        for name, label in (('findings', 'Finding'), ('repairs', 'Repair'), ('breaches', 'Breach')):
            for item in result.diagnostics.get(name, ()):
                text = ' · '.join(str(item[key]) for key in ('name', 'recipe', 'issue_key', 'state', 'reason_code')
                                   if item.get(key) is not None)
                term.step('info', label, detail=text, persistent=True, stream=output)
        if result.diagnostics.get('truncated'):
            term.step('info', 'Showing at most 20 of each kind', persistent=True, stream=output)
    if result.blocker is not None:
        # What held the run back is its own problem: the checks may have run and only saving failed. The
        # owner stays in JSON; the screen says what happened and how to clear it.
        action = result.blocker.get('action')
        term.step('fail', message_for_reason(result.blocker.get('reason_code')),
                  fix=_fix_text(action) if action else None, persistent=True, stream=output)
    parts = [tally(result.areas)]
    parts.append(_SCAN_STATES.get(result.scan.completeness, ''))
    if not result.evidence_persisted:
        parts.append('results not saved')
    status = "fail" if result.blocker else summary_status(
        result.areas, result.verdict, completed=result.completed,
    )
    flow.finish({'ok': 'complete', 'warn': 'partial', 'fail': 'failed'}[status],
                title=' · '.join(part for part in parts if part) or None)


__all__ = ['ANALYZING', 'TITLE', 'WAITING', 'CheckProgress', 'CheckTimer', 'DoctorTimes', 'check_lines',
           'render_human', 'summary_status', 'tally']
