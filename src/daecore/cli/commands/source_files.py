"""One workspace's files in `daecore sources`: what needs attention or was asked for, then its review suggestions."""
from __future__ import annotations

import sys
from functools import partial

from daecore import term
from daecore.file_status import describe

# Each kind of review suggestion as a counted noun, in the order the discovery page lists them.
_SUGGESTIONS = {
    'copy': ('copy', 'copies'),
    'older_version': ('older version', 'older versions'),
    'nearly_empty': ('nearly empty file', 'nearly empty files'),
    'no_readable_sentences': ('file with no readable sentences', 'files with no readable sentences'),
    'looks_like_machine_output': ('file that looks like machine output', 'files that look like machine output'),
}


def render_files(row, dot, *, name, rules_error=None) -> None:
    """A workspace's files under its name, or nothing when there is nothing to show."""
    rows = [*_unread(row, rules_error), *_listed(row, dot), *_left(row, dot)]
    if rows:
        term.section(f'Files in {name}', stream=sys.stdout)
    for show in rows:
        show()


def signal_counts(counts, dot) -> str:
    """Each kind of review suggestion with its file count, in the order the discovery page lists them."""
    order = list(_SUGGESTIONS)
    return f' {dot} '.join(
        term.count(n, *_SUGGESTIONS[signal]) if signal in _SUGGESTIONS else
        f"{term.count(n, 'file')} {signal.replace('_', ' ')}"
        for signal, n in sorted(counts.items(), key=lambda item: (
            order.index(item[0]) if item[0] in order else len(order), item[0])))


def _row(status, label, **more):
    return partial(term.step, status, label, stream=sys.stdout, **more)


def _unread(row, rules_error):
    if row['decisions_error']:
        yield _row('warn', 'File list unavailable', detail=row['decisions_error'])
    if rules_error:
        yield _row('warn', 'Current rules unavailable', detail=rules_error)
    if path := row.get('path_unavailable'):
        yield _row('info', path, detail='file status unavailable while this workspace is offline', fix=row['repair'])


def _listed(row, dot):
    """Each listed file, then the rule that applies now to a file asked for by its path."""
    decisions, rule = row['decisions'], row.get('eligibility')
    entries = decisions['entries'] if decisions else ()
    yield from (_entry(item, dot) for item in entries)
    if rule and entries:
        yield partial(term.paragraph, _rule_words(rule), indent=4, stream=sys.stdout)
    elif rule:
        waiting = ' (not indexed yet)' if decisions and rule['lane'] else ''
        yield _row('info', rule['path'], detail=_rule_words(rule) + waiting)


def _left(row, dot):
    """What the list leaves out: more files, empty ones, and the review suggestions."""
    decisions = row['decisions'] or {}
    if decisions.get('entries_truncated'):
        from daecore.workspace.scope import command_argument

        yield _row('info', f"{decisions['remaining']:,} more",
                   detail=f"to show all, run `daecore sources -w {command_argument(row['source_ref'])} --all`")
    if decisions.get('entry_scope') == 'attention' and decisions['empty_files']:
        yield _row('info', f"{term.count(decisions['empty_files'], 'empty file')} left out")
    if suggestions := _suggestions(row, dot):
        yield _row('info', 'Suggestions', detail=suggestions)


def _entry(item, dot):
    since = term.format_when(item['since']) if item['since'] else None
    folder = item['kind'] == 'folder'
    return _row('warn' if item['needs_attention'] else 'info', item['source_path'],
                detail=f'cannot list this folder since {since}' if folder else _entry_words(item, dot, since),
                fix=None if folder else item['fix'],
                keep_together=(f'queued since {since}', f'since {since}') if since else ())


def _entry_words(item, dot, since) -> str:
    """A file's state, why it waits, what reading it left out, and its passages."""
    parts = [_state_words(item), *_waiting(item, since), *_omissions(item)]
    if item['passage_count'] is not None:
        parts.append(term.count(item['passage_count'], 'passage'))
    return f' {dot} '.join(parts)


def _state_words(item) -> str:
    state, notes = item['state'], item['read_notes']
    words = 'partially indexed' if state == 'indexed' and 'partial' in notes else state.replace('_', ' ')
    return f'{words} from a damaged file' if 'recovered' in notes else words


def _waiting(item, since) -> list[str]:
    """Why a file waits and since when."""
    dated = f'since {since}' if item['since'] and _waits(item) else None
    cause = _cause(item)
    if cause and dated and cause.startswith('queued'):
        cause, dated = f'{cause} {dated}', None
    previous = 'search uses the previous version' if item['state'] == 'out_of_date' else None
    return [part for part in (cause, dated, previous) if part]


def _waits(item) -> bool:
    return bool(item['state'] in {'out_of_date', 'not_indexed_yet'} or item['pending'])


def _cause(item) -> str | None:
    indexed, pending = item['state'] == 'indexed', item['pending']
    if not item['cause'] or (indexed and not pending):
        return None
    cause = describe(item['cause'])
    return 'queued for a read' if indexed and pending == 'read' and cause == 'queued' else cause


def _omissions(item) -> list[str]:
    """What reading a file left out or repaired."""
    notes = item['notes']
    parts = _read_omissions(notes) if item['read_notes'] else []
    if n := notes.get('replaced_count'):
        parts.append(f"{term.count(n, 'unreadable character')} replaced")
    return parts


def _read_omissions(notes) -> list[str]:
    parts = [f"{str(note).replace('_', ' ')} not indexed" for note in notes.get('omissions', ())]
    for key, label in (('skipped_records', 'not indexed'), ('malformed_records', 'damaged, not indexed')):
        if n := notes.get(key):
            parts.append(f"{term.count(n, 'record')} {label}")
    if isinstance(notes.get('recovered'), str):
        parts.append(notes['recovered'])
    return parts


def _rule_words(rule) -> str:
    """Which rule includes the file now, or why none does."""
    if rule['lane'] == 'declared':
        also = f" (also selected by {', '.join(rule['also_declared_by'])})" if rule['also_declared_by'] else ''
        return f"included by declared source {rule['declared_by']}{also}"
    if rule['lane'] == 'discovered':
        return 'included by automatic discovery'
    if ignored := rule.get('ignore_rule'):
        if ignored['pattern'] is not None:
            return f"ignored by the rule {ignored['pattern']!r} in {ignored['source']}"
        return f"ignored: {ignored['path']} is a linked Git worktree"
    return f"ignored: {rule['reason']}" if rule.get('state') == 'ignored' else rule['reason']


def _suggestions(row, dot) -> str | None:
    """Each kind of review suggestion with its file count, or that the counts are unknown; None when none."""
    review = term.for_details('daecore sources --review')
    counts = row.get('suggestions')
    if counts:
        return f'{signal_counts(counts, dot)} {dot} {review}'
    readable = row['availability'] == 'available' and row['enabled'] != 'disabled'
    if 'suggestions' in row and counts is None and readable:
        return f'counts unavailable {dot} {review}'
    return None


__all__ = ['render_files', 'signal_counts']
