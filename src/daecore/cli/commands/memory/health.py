"""`daecore memory health`: memories that need an agent's attention, and how
saved memory is made up. Read-only; agents make the repairs it points to."""
from __future__ import annotations

import sys
from contextlib import nullcontext

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.commands.memory.common import recent_returns_row
from daecore.status.memory_health import (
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
_AGES = ('past week', '1–4 weeks', '1–3 months', 'older')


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


def _nonzero(parts, dot: str) -> str:
    """The parts worth saying: a zero count is left out."""
    return f' {dot} '.join(f'{count:,} {label}' for count, label in parts if count)


def _recall_returns(item, *, verbose: bool, dot: str) -> str:
    """How often recall returned a flagged memory, so the most used flags get fixed first; verbose adds
    the distinct returns."""
    times, last = item['times_returned_by_recall'], item['last_returned_by_recall']
    if not times:
        return 'never returned by recall'
    text = f"returned by recall {term.count(times, 'time')}"
    if last:
        text += f' {dot} last {term.format_when(last)}'
    if verbose:
        text += f" {dot} {term.count(item['distinct_returns'], 'distinct return')}"
    return text


def _work_list(items, total, *, verbose, stream, dot):
    from daecore.evidence_identity import DISPLAY_BODY_LENGTH, abbreviate_many

    shown = items if verbose else items[:_SHOWN]
    ids = abbreviate_many([item['id'] for item in shown], minimum=DISPLAY_BODY_LENGTH)
    for identity, item in zip(ids, shown, strict=True):
        reason = (f"{_REASONS[item['status']]:<7}  {item['opening']}" if 'status' in item else
                  f"{item['missing']} missing since {term.format_when(item['since'])}")
        term.paragraph(f"{identity}  {reason}", indent=4, stream=stream)
        if 'last_returned_by_recall' in item:
            term.paragraph(_recall_returns(item, verbose=verbose, dot=dot), indent=6, stream=stream)
    if total > len(shown):
        term.paragraph(f"… {total - len(shown):,} more {dot} {term.for_details('daecore memory health -v')}",
                       indent=4, stream=stream, copy=True)


def _citation_rows(citations, *, verbose: bool, stream, dot: str, problems: list, notes: list) -> int:
    """The citation warning, with its work list and fix, and the note on citations not checked yet."""
    if citations['state'] == 'unavailable':
        problems.append(lambda: term.step('warn', 'Citations could not be checked', detail=citations['error'],
                                          stream=stream))
        return 0
    if citations['state'] != 'available':
        return 0
    counts = citations['counts']
    attention = counts['needs_rechecking']
    if attention:
        def citation_problem():
            term.step('warn', f"{term.count(attention, 'citation')} to recheck",
                      detail=_nonzero(((counts['changed'], 'with a changed source'),
                                       (counts['gone'], 'with a removed source'),
                                       (counts['unresolved'], 'with an unresolved source'),
                                       (counts['moved'], 'with a moved source')), dot), stream=stream)
            memories = citations['memories']
            _work_list(memories, len(memories) + citations.get('more', 0), verbose=verbose, stream=stream, dot=dot)
            term.fix_hint('ask your agent to recheck the citations Daecore flagged', stream=stream)
        problems.append(citation_problem)
    if counts['pending']:
        notes.append(lambda: term.step('info', f"{term.count(counts['pending'], 'citation')} not checked yet",
                                       stream=stream))
    return attention


def _render_countdowns(entries, *, stream, dot: str) -> None:
    """Each code reference still counting down, the first to flag its memory first."""
    from daecore.evidence_identity import DISPLAY_BODY_LENGTH, abbreviate_many

    unique = sorted({entry['id'] for entry in entries})
    ids = dict(zip(unique, abbreviate_many(unique, minimum=DISPLAY_BODY_LENGTH), strict=True))
    for entry in entries[:_COUNTDOWNS_SHOWN]:
        term.paragraph(f"{ids[entry['id']]}  {entry['reference']}  missing since {term.format_when(entry['since'])}",
                       indent=4,
                       stream=stream)
    if len(entries) > _COUNTDOWNS_SHOWN:
        term.paragraph(f"… {len(entries) - _COUNTDOWNS_SHOWN:,} more {dot} "
                       f"{term.for_details('daecore memory health --json')}", indent=4, stream=stream, copy=True)


def _render_creators(section, title: str, noun: str, label, *, stream, dot: str) -> None:
    if section['state'] != 'available':
        term.step('warn', f'{title} unavailable', detail=section['error'], stream=stream)
        return
    counts = sorted(section['counts'], key=lambda item: (-item['count'], item['name']))
    known = sum(item['count'] for item in counts)
    if counts:
        term.distribution(f"{title} {dot} {term.count(known, 'memory', 'memories')} with a recorded {noun}",
                          [(label(item['name']), item['count']) for item in counts], total=known, stream=stream)
    elif section['unknown']:
        term.section(title, stream=stream)
    if section['unknown']:
        term.step('info', f"{section['unknown']:,} saved without a recorded {noun}", stream=stream)


def _code_reference_rows(names, *, verbose: bool, stream, dot: str, problems: list, notes: list) -> None:
    """The missing-code-reference warning, with its work list and fix, and the notes on the checks behind it.

    Only a flagged memory or an unreadable count needs attention; a code reference awaiting a check, one the
    last check was inconclusive for, one out of view or one missing for under a day leaves its memory as good
    as it was."""
    def note(label, detail=None):
        notes.append(lambda: term.step('info', label, detail=detail, stream=stream))

    flagged = names.get('flagged_memories')
    if names.get('published_at'):
        note('Code references as of the published check', term.format_when(names['published_at']))
    if names['state'] == 'unavailable':
        problems.append(lambda: term.step('warn', 'Code reference count unavailable', detail=names['error'],
                                          stream=stream))
    elif flagged is None:
        # An unreadable count could hide flagged memories, so it needs attention.
        problems.append(lambda: term.step(
            'warn', 'Code reference count unknown',
            detail='Daecore checks code references in the background, and those checks could not be read',
            stream=stream))
    elif flagged:
        def code_reference_problem():
            term.step('warn', f"{term.count(flagged, 'memory', 'memories')} with missing code references",
                      detail='Daecore saw these names after each memory was written, and no check of your projects '
                             'has found them since; review whether each memory still holds', stream=stream)
            _work_list(names['memories'], flagged, verbose=verbose, stream=stream, dot=dot)
            term.fix_hint('ask your agent to inspect the flagged code references and check their claims',
                          stream=stream)
        problems.append(code_reference_problem)
    elif names.get('complete') is False:
        note('The first code reference check has yet to publish')
    if names.get('recently_missing'):
        note(f"{term.count(names['recently_missing'], 'code reference')} missing for under a day",
             'a code reference flags its memory once it has been missing from every workspace for 24 hours')
        if verbose:
            notes.append(lambda: _render_countdowns(names.get('recently_missing_references') or (),
                                                    stream=stream, dot=dot))
    if names.get('awaiting_check'):
        note(f"{term.count(names['awaiting_check'], 'code reference')} awaiting a check",
             'no published check has reached them yet, as after the memory was saved or its text changed')
    if names.get('inconclusive'):
        note(f"{term.count(names['inconclusive'], 'code reference')} the last check was inconclusive for",
             'a file being saved could hold them')
    if names.get('out_of_view'):
        note(f"{term.count(names['out_of_view'], 'code reference')} out of view",
             'what the checks can see changed in a way that could hide them since they were last found')
    if verbose and names.get('not_tracked'):
        note(f"{term.count(names['not_tracked'], 'code reference')} not tracked",
             'no registered workspace has ever held them')


def render_memory_health(report, *, verbose: bool = False, stream=None) -> None:
    from daecore.cli.client_names import client_label, explain_same_app

    stream = stream or sys.stdout
    dot = term.glyph('·', stream)
    term.header('Memory health', stream=stream)
    # Rows that need attention come first, each with its work list and fix; the notes on the background
    # checks follow in their own group, since they need no action.
    problems: list = []
    notes: list = []
    attention = _citation_rows(report['citations'], verbose=verbose, stream=stream, dot=dot, problems=problems,
                               notes=notes)
    names = report['code_references']
    flagged = names.get('flagged_memories')
    names_unknown = names['state'] == 'available' and flagged is None
    _code_reference_rows(names, verbose=verbose, stream=stream, dot=dot, problems=problems, notes=notes)
    for title, rows in (('Needs attention', problems), ('Checks', notes)):
        if rows:
            term.section(title, stream=stream)
            for row in rows:
                row()

    composition, returns = report['composition'], report['recall_returns']
    rows = []
    if composition['state'] == 'available':
        saved = composition['saved']
        rows.append(('saved', f"{saved['current']:,}" if saved['current'] else 'none yet'))
        if composition['imported']:
            rows.append(('agent memory', f' {dot} '.join(
                (f"{composition['imported']:,}",
                 *(f"{provider['name']} {provider['count']:,}" for provider in composition['providers'])))))
        if saved['current']:
            share = round(100 * composition['cited'] / saved['current'])
            rows.append(('cite a source', f"{composition['cited']:,} of {saved['current']:,} saved ({share}%)"))
    else:
        term.step('warn', 'Memory totals unavailable', detail=composition['error'], stream=stream)
    nothing_saved = composition['state'] == 'available' and not composition['saved']['current']
    if returns['state'] == 'available' and not nothing_saved:
        # Memories with no recorded saving app are counted once, under Saved from.
        shared = returns['shared']
        rows.append(recent_returns_row(returns['returned_in_last_30_days']))
        if shared['saved_and_returned_to_agent_apps']:
            rows.append(('between apps', f"{shared['returned_to_another_app']:,} of "
                         f"{shared['saved_and_returned_to_agent_apps']:,} returned to another agent app"))
    if rows:
        term.panel('Composition', rows, stream=stream)
    if returns['state'] != 'available':
        term.step('warn', 'Recall return counts unavailable', detail=returns['error'], stream=stream)

    age = report['age']
    if age['state'] == 'available':
        total = sum(bucket['count'] for bucket in age['buckets'])
        term.distribution('Age of saved memories', [(label, bucket['count']) for label, bucket
                                                        in zip(_AGES, age['buckets'], strict=True) if bucket['count']],
                          total=total, stream=stream)
    else:
        term.step('warn', 'Ages unavailable', detail=age['error'], stream=stream)

    # The client a memory arrived through and the model that wrote it are
    # separate facts; each is listed exactly as it was recorded.
    _render_creators(report['clients'], 'Saved from', 'client', client_label, stream=stream, dot=dot)
    explain_same_app((item['name'] for item in report['clients'].get('counts', ())), stream=stream)
    _render_creators(report['models'], 'Written by', 'model', str, stream=stream, dot=dot)

    changes = report['changes']
    if changes['state'] == 'available':
        said = _nonzero(((changes['actions'].get(action, 0), label) for action, label in _CHANGES), dot)
        if said:
            term.panel(f"Last {changes['days']} days", [('changes', said)], stream=stream)
    else:
        term.step('warn', 'Recent changes unavailable', detail=changes['error'], stream=stream)

    parts = []
    if composition['state'] == 'available':
        parts.append(term.count(composition['usable'], 'usable memory', 'usable memories'))
    if report['citations']['state'] == 'available':
        parts.append(f"{term.count(attention, 'citation')} to recheck" if attention else
                     'no citations to recheck' if flagged or names_unknown else 'nothing to recheck')
    if flagged:
        parts.append(f"{term.count(flagged, 'memory', 'memories')} with missing code references")
    elif names_unknown:
        parts.append('code reference count unknown')
    complete = report_complete(report)
    if not complete:
        parts.append('incomplete')
    term.summary(f' {dot} '.join(parts), ok=None if attention or flagged or names_unknown or not complete else True, stream=stream)


__all__ = ['cmd_health', 'render_memory_health']
