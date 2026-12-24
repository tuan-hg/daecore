"""How much saved memory and how many workspace files there are, and why a total is missing."""
from __future__ import annotations

from pathlib import Path

from daecore import term
from daecore.cli.commands.memory.common import recent_returns_row


def incomplete(snapshot):
    return set(snapshot.inventory) != {'memory', 'corpus'} or any(
        section['state'] != 'available' for section in snapshot.inventory.values())


def only_interrupted(snapshot):
    """Every missing total ran out of time or met other work; running status again is the fix."""
    gaps = [section for section in snapshot.inventory.values() if section['state'] != 'available']
    return set(snapshot.inventory) == {'memory', 'corpus'} and all(section.get('interrupted') for section in gaps)


def _inventory_notes(section, totals: str, *, settings, stream) -> None:
    """Beneath its block: why its totals are missing, or how old the earlier ones shown are."""
    if section is None or not section['error']:
        return
    if section['data'] is not None and section['observed_at']:
        from daecore.time_utils import parse_time, utc_now

        age = max(0, int((utc_now() - parse_time(section['observed_at'])).total_seconds()))
        headline = f'{totals} totals from {term.format_ago(age)}'
    else:
        headline = f'{totals} totals unavailable'
    if section.get('interrupted'):
        detail = 'counting took too long, run status again'
    else:
        # The settings row already gives an invalid file's reason, with or without its path.
        reason = settings.get('error')
        shared = reason and section['error'] in {reason, reason.removeprefix(f"{settings['path']}: ")}
        detail = 'the settings file is invalid' if shared else section['error']
    term.step('warn', headline, detail=detail, stream=stream)


def render_memory(snapshot, dot, *, verbose, stream):
    memory = snapshot.inventory.get('memory', {})
    counts = memory.get('data')
    if counts is not None:
        saved, imported = counts['saved'], counts['imported']
        by_agent = ''.join(f" {dot} {provider['name']} {provider['usable']:,}"
                           for provider in counts['providers'].values() if provider['usable'])
        rows = [
            ('Saved', f"{saved['current']:,}" if saved['current'] else 'none yet'),
            ('Agent memory', f"{imported['usable']:,}{by_agent}" if imported['usable'] else 'none yet'),
        ]
        if verbose:
            rows.append(recent_returns_row(counts['returned_in_last_30_days']))
        term.panel('Memory', rows, stream=stream)
    elif not memory.get('error'):
        # With an error, the notes below name the same gap and its reason.
        term.step('warn', 'Memory totals unavailable', stream=stream)
    _inventory_notes(snapshot.inventory.get('memory'), 'Memory', settings=snapshot.settings, stream=stream)


def _searchable(corpus, count, dot) -> str:
    if corpus is None:
        return 'file totals unavailable'
    if not count.get('files'):
        return 'no searchable files yet'
    return f"{term.count(count['files'], 'searchable file')} {dot} {term.count(count.get('chunks') or 0, 'passage')}"


def _file_states(count) -> list[str]:
    """How many files need something. A count of zero says nothing; one that could not be read says so."""
    states, flagged = count.get('state_counts'), count.get('flagged_files')
    known = [(states[state], state.replace('_', ' ')) for state in ('out_of_date', 'not_indexed_yet', 'left_out')
             ] if states is not None else []
    said = [f'{number:,} {label}' for number, label in (*known, (flagged, 'flagged for review')) if number]
    return [*(['file state counts unknown'] if states is None else []), *said,
            *(['review count unknown'] if flagged is None else [])]


def _workspace_detail(workspace, corpus, count, dot) -> str:
    """One workspace's searchable files and passages, then its switch, its folder or its file states."""
    if workspace['disabled']:
        states = ['disabled']
    elif workspace['availability'] != 'available':
        states = [workspace['availability'].replace('_', ' ')]
    else:
        states = _file_states(count) if corpus is not None else []
    return f' {dot} '.join([_searchable(corpus, count, dot), *states])


def render_workspaces(snapshot, dot, *, verbose, stream):
    corpus = snapshot.inventory.get('corpus', {}).get('data')
    counts = {row['workspace_id']: row for row in corpus['workspaces']} if corpus else {}
    rows = []
    for workspace in snapshot.workspaces:
        detail = _workspace_detail(workspace, corpus, counts.get(workspace['workspace_id'], {}), dot)
        rows.append((workspace['name'], f"{detail} {dot} {Path(workspace['root'])}" if verbose else detail))
    if rows:
        term.panel('Workspaces', rows, stream=stream)
    _inventory_notes(snapshot.inventory.get('corpus'), 'Workspace file', settings=snapshot.settings, stream=stream)
