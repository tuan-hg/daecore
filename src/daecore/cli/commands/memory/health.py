"""`daecore memory health`: memories that need an agent's attention, and how saved memory is made up."""
from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.commands.memory.common import recent_returns_row
from daecore.status.memory_health import (
    OUT_OF_TIME,
    build_memory_health,
    report_complete,
)

# The plain view lists this many flagged memories; -v lists every one.
_SHOWN = 3
# -v lists this many code references still counting down; --json lists every one.
_COUNTDOWNS_SHOWN = 20
# What happened to a listed memory's source, in one column-width word.
_REASONS = {'gone': 'removed', 'changed': 'changed', 'unresolved': 'unresolved', 'moved': 'moved'}
# Kinds of recent change in reading order, as people say them.
_CHANGES = (('created', 'saved'), ('corrected', 'corrected'), ('cited', 'cited'), ('annotated', 'annotated'),
            ('reaffirmed', 'saved again'), ('readopted', 'readopted'), ('reverted', 'corrections undone'),
            ('reinforced', 'arrived again'))
_AGES = ('Past week', '1–4 weeks', '1–3 months', 'Older')
# What one row calls each part of the report when the same cause kept several from being read.
_PARTS = {'citations': 'citations', 'code_references': 'code references', 'composition': 'totals',
          'recall_returns': 'recall returns', 'age': 'ages', 'clients': 'who saved them', 'models': 'who wrote them',
          'changes': 'recent changes'}


def cmd_health(args) -> int:
    from daecore.status.snapshot import setup_absent

    as_json = bool(getattr(args, 'json', False))
    verbose = bool(getattr(args, 'verbose', False))
    if setup_absent():
        from _daecore_entry import NOT_SET_UP

        if as_json:
            machine.emit_error(NOT_SET_UP, code='not_set_up')
        else:
            term.precondition(NOT_SET_UP, 'setup', stream=sys.stdout)
        return exit_codes.FAILED
    with nullcontext() if as_json else term.waiting('Checking memory health'):
        ok, report = machine.guard_json_call(lambda: build_memory_health(queue_limit=None if verbose or as_json else _SHOWN),
                                             enabled=as_json)
    if not ok or report is None:
        return exit_codes.FAILED
    complete = report_complete(report)
    if as_json:
        machine.emit_document({'ok': complete,
                               **({} if complete else {'error': 'some sections could not be read'}), **report})
    else:
        render_memory_health(report, verbose=verbose)
    return exit_codes.OK if complete else exit_codes.PARTIAL


@dataclass(frozen=True, slots=True)
class _Screen:
    """Where one report is drawn, and the rows held for its first two groups.

    Rows that need attention come first, each with its work list and fix. The notes on the background
    checks follow in their own group, since they need no action. ``told`` holds the causes that one row
    tells for several parts, so no part repeats them.
    """

    stream: Any
    verbose: bool
    dot: str
    told: frozenset[str] = frozenset()
    problems: list[Callable[[], None]] = field(default_factory=list)
    notes: list[Callable[[], None]] = field(default_factory=list)

    def step(self, status: str, label: str, detail: str | None = None) -> None:
        term.step(status, label, detail=detail, stream=self.stream)

    def line(self, text: str, *, indent: int = 4, copy: bool = False) -> None:
        term.paragraph(text, indent=indent, copy=copy, stream=self.stream)

    def fix(self, action: str) -> None:
        term.fix_hint(action, stream=self.stream)

    def problem(self, label: str, detail: str) -> None:
        if detail not in self.told:
            self.problems.append(lambda: self.step('warn', label, detail))

    def unread(self, label: str, section) -> None:
        """A part of the report that could not be read, in the place where it would stand."""
        if section['error'] not in self.told:
            self.step('warn', label, section['error'])

    def note(self, label: str, detail: str | None = None) -> None:
        self.notes.append(lambda: self.step('info', label, detail))

    def hold_shared_cause(self, cause: str, parts: list[str]) -> None:
        def show() -> None:
            self.step('warn', 'Parts of this report are missing', cause)
            self.line('Missing: ' + ', '.join(parts))
            self.fix('run `daecore memory health` again' if cause == OUT_OF_TIME else 'daecore doctor')

        self.problems.append(show)

    def show_held_rows(self) -> None:
        for title, rows in (('Needs attention', self.problems), ('Checks', self.notes)):
            if rows:
                term.section(title, stream=self.stream)
                for row in rows:
                    row()

    def joined(self, parts) -> str:
        return f' {self.dot} '.join(parts)

    def nonzero(self, parts) -> str:
        """The parts worth saying: a zero count is left out."""
        return self.joined(f'{count:,} {label}' for count, label in parts if count)


def _shared_causes(report) -> dict[str, list[str]]:
    """Each cause that kept two or more parts of the report from being read, with those parts."""
    causes: dict[str, list[str]] = {}
    for name, part in _PARTS.items():
        if cause := report[name].get('error'):
            causes.setdefault(cause, []).append(part)
    return {cause: parts for cause, parts in causes.items() if len(parts) > 1}


def _short_ids(ids) -> list[str]:
    from daecore.evidence_identity import DISPLAY_BODY_LENGTH, abbreviate_many

    return abbreviate_many(ids, minimum=DISPLAY_BODY_LENGTH)


def _recall_returns(screen: _Screen, item) -> str:
    """How often recall returned a flagged memory, so the most used flags get fixed first; verbose adds
    the distinct returns."""
    times, last = item['times_returned_by_recall'], item['last_returned_by_recall']
    if not times:
        return 'never returned by recall'
    parts = [f"returned by recall {term.count(times, 'time')}"]
    if last:
        parts.append(f'last {term.format_when(last)}')
    if screen.verbose:
        parts.append(term.count(item['distinct_returns'], 'distinct return'))
    return screen.joined(parts)


def _work_list(screen: _Screen, items, total: int) -> None:
    shown = items if screen.verbose else items[:_SHOWN]
    for identity, item in zip(_short_ids([item['id'] for item in shown]), shown, strict=True):
        reason = (f"{_REASONS[item['status']]:<7}  {item['opening']}" if 'status' in item else
                  f"{item['missing']} missing since {term.format_when(item['since'])}")
        screen.line(f"{identity}  {reason}")
        if 'last_returned_by_recall' in item:
            screen.line(_recall_returns(screen, item), indent=6)
    if total > len(shown):
        screen.line(f"… {total - len(shown):,} more {screen.dot} {term.for_details('daecore memory health -v')}",
                    copy=True)


def _hold_citation_rows(screen: _Screen, citations) -> int:
    """Hold the citation warning and the note on citations not checked yet; returns how many to recheck."""
    if citations['state'] == 'unavailable':
        screen.problem('Citations could not be checked', citations['error'])
    if citations['state'] != 'available':
        return 0
    counts = citations['counts']
    attention = counts['needs_rechecking']

    def recheck() -> None:
        screen.step('warn', f"{term.count(attention, 'citation')} to recheck",
                    screen.nonzero(((counts['changed'], 'with a changed source'),
                                    (counts['gone'], 'with a removed source'),
                                    (counts['unresolved'], 'with an unresolved source'),
                                    (counts['moved'], 'with a moved source'))))
        memories = citations['memories']
        _work_list(screen, memories, len(memories) + citations.get('more', 0))
        screen.fix('ask your agent to recheck the citations Daecore flagged')

    if attention:
        screen.problems.append(recheck)
    if counts['pending']:
        screen.note(f"{term.count(counts['pending'], 'citation')} not checked yet")
    return attention


def _countdowns(screen: _Screen, entries) -> None:
    """Each code reference still counting down, the first to flag its memory first."""
    unique = sorted({entry['id'] for entry in entries})
    ids = dict(zip(unique, _short_ids(unique), strict=True))
    for entry in entries[:_COUNTDOWNS_SHOWN]:
        screen.line(f"{ids[entry['id']]}  {entry['reference']}  missing since {term.format_when(entry['since'])}")
    if len(entries) > _COUNTDOWNS_SHOWN:
        screen.line(f"… {len(entries) - _COUNTDOWNS_SHOWN:,} more {screen.dot} "
                    f"{term.for_details('daecore memory health --json')}", copy=True)


def _hold_flagged_references(screen: _Screen, names) -> None:
    """Hold the missing-code-reference warning. An unreadable count could hide flagged memories, so it needs
    attention too."""
    flagged = names.get('flagged_memories')

    def review() -> None:
        screen.step('warn', f"{term.count(flagged, 'memory', 'memories')} with missing code references",
                    'Daecore saw these names after each memory was written, and no check of your projects '
                    'has found them since; review whether each memory still holds')
        _work_list(screen, names['memories'], flagged)
        screen.fix('ask your agent to inspect the flagged code references and check their claims')

    if names['state'] == 'unavailable':
        screen.problem('Code reference count unavailable', names['error'])
    elif flagged is None:
        screen.problem('Code reference count unknown',
                       'Daecore checks code references in the background, and those checks could not be read')
    elif flagged:
        screen.problems.append(review)
    elif names.get('complete') is False:
        screen.note('The first code reference check has yet to publish')


# Code references whose memory is as good as it was, in reading order, and what each count means.
_REFERENCE_NOTES = (
    ('recently_missing', 'missing for under a day',
     'a code reference flags its memory once it has been missing from every workspace for 24 hours'),
    ('awaiting_check', 'awaiting a check',
     'no published check has reached them yet, as after the memory was saved or its text changed'),
    ('inconclusive', 'the last check was inconclusive for', 'a file that was changing could be one of them'),
    ('out_of_view', 'out of view',
     'what the checks can see changed in a way that could hide them since they were last found'),
)


def _hold_code_reference_rows(screen: _Screen, names) -> None:
    """Hold the missing-code-reference warning and the notes on the checks behind it."""
    if names.get('published_at'):
        screen.note('Code references as of the published check', term.format_when(names['published_at']))
    _hold_flagged_references(screen, names)
    for key, state, meaning in _REFERENCE_NOTES:
        if names.get(key):
            screen.note(f"{term.count(names[key], 'code reference')} {state}", meaning)
            if screen.verbose and key == 'recently_missing':
                screen.notes.append(lambda: _countdowns(screen, names.get('recently_missing_references') or ()))
    if screen.verbose and names.get('not_tracked'):
        screen.note(f"{term.count(names['not_tracked'], 'code reference')} not tracked",
                    'no registered workspace has ever held them')


def _saved_rows(screen: _Screen, composition) -> list[tuple[str, str]]:
    current = composition['saved']['current']
    rows = [('Saved', f'{current:,}' if current else 'none yet')]
    if composition['imported']:
        rows.append(('Agent memory', screen.joined(
            (f"{composition['imported']:,}",
             *(f"{provider['name']} {provider['count']:,}" for provider in composition['providers'])))))
    if current:
        share = term.share(composition['cited'], current)
        rows.append(('Cite a source', f"{composition['cited']:,} of {current:,} saved ({share})"))
    return rows


def _return_rows(returns) -> list[tuple[str, str]]:
    # Memories with no recorded saving app are counted once, under Saved from.
    shared = returns['shared']
    rows = [recent_returns_row(returns['returned_in_last_30_days'])]
    if shared['saved_and_returned_to_agent_apps']:
        rows.append(('Between apps', f"{shared['returned_to_another_app']:,} of "
                     f"{shared['saved_and_returned_to_agent_apps']:,} returned to another agent app"))
    return rows


def _composition(screen: _Screen, composition, returns) -> None:
    rows = []
    nothing_saved = False
    if composition['state'] == 'available':
        rows.extend(_saved_rows(screen, composition))
        nothing_saved = not composition['saved']['current']
    else:
        screen.unread('Memory totals unavailable', composition)
    if returns['state'] == 'available' and not nothing_saved:
        rows.extend(_return_rows(returns))
    if rows:
        term.panel('Composition', rows, stream=screen.stream)
    if returns['state'] != 'available':
        screen.unread('Recall return counts unavailable', returns)


def _ages(screen: _Screen, age) -> None:
    if age['state'] != 'available':
        screen.unread('Ages unavailable', age)
        return
    counts = [bucket['count'] for bucket in age['buckets']]
    term.distribution('Age of saved memories',
                      [(label, count) for label, count in zip(_AGES, counts, strict=True) if count],
                      total=sum(counts), stream=screen.stream)


def _creators(screen: _Screen, section, title: str, noun: str) -> None:
    from daecore.cli.client_names import client_label

    if section['state'] != 'available':
        screen.unread(f'{title} unavailable', section)
        return
    label = client_label if noun == 'client' else str
    counts = sorted(section['counts'], key=lambda item: (-item['count'], item['name']))
    known = sum(item['count'] for item in counts)
    if counts:
        term.distribution(f"{title} {screen.dot} {term.count(known, 'memory', 'memories')} with a recorded {noun}",
                          [(label(item['name']), item['count']) for item in counts], total=known,
                          stream=screen.stream)
    elif section['unknown']:
        term.section(title, stream=screen.stream)
    if section['unknown']:
        screen.step('info', f"{section['unknown']:,} saved without a recorded {noun}")


def _recent_changes(screen: _Screen, changes) -> None:
    if changes['state'] != 'available':
        screen.unread('Recent changes unavailable', changes)
        return
    said = screen.nonzero((changes['actions'].get(action, 0), label) for action, label in _CHANGES)
    if said:
        term.panel(f"Last {changes['days']} days", [('Changes', said)], stream=screen.stream)


def _verdict(screen: _Screen, report, attention: int) -> None:
    names = report['code_references']
    flagged = names.get('flagged_memories')
    names_unknown = names['state'] == 'available' and flagged is None
    complete = report_complete(report)
    parts = []
    if report['composition']['state'] == 'available':
        parts.append(term.count(report['composition']['usable'], 'usable memory', 'usable memories'))
    if report['citations']['state'] == 'available':
        parts.append(f"{term.count(attention, 'citation')} to recheck" if attention else
                     'no citations to recheck' if flagged or names_unknown else 'nothing to recheck')
    if flagged:
        parts.append(f"{term.count(flagged, 'memory', 'memories')} with missing code references")
    elif names_unknown:
        parts.append('code reference count unknown')
    if not complete:
        parts.append('incomplete')
    healthy = complete and not (attention or flagged or names_unknown)
    term.summary(screen.joined(parts), ok=True if healthy else None, stream=screen.stream)


def render_memory_health(report, *, verbose: bool = False, stream=None) -> None:
    from daecore.cli.client_names import explain_same_app

    stream = stream or sys.stdout
    shared = _shared_causes(report)
    screen = _Screen(stream, verbose, term.glyph('·', stream), told=frozenset(shared))
    term.header('Memory health', stream=stream)
    for cause, parts in shared.items():
        screen.hold_shared_cause(cause, parts)
    attention = _hold_citation_rows(screen, report['citations'])
    _hold_code_reference_rows(screen, report['code_references'])
    screen.show_held_rows()
    _composition(screen, report['composition'], report['recall_returns'])
    _ages(screen, report['age'])
    # The client a memory arrived through and the model that wrote it are
    # separate facts; each is listed exactly as it was recorded.
    _creators(screen, report['clients'], 'Saved from', 'client')
    explain_same_app((item['name'] for item in report['clients'].get('counts', ())), stream=stream)
    _creators(screen, report['models'], 'Written by', 'model')
    _recent_changes(screen, report['changes'])
    _verdict(screen, report, attention)


__all__ = ['cmd_health', 'render_memory_health']
