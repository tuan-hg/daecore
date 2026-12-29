"""`daecore sources --review` and `--test-ignore`: files that may not belong, and what ignore lines would change."""
from __future__ import annotations

import json
import sys

from daecore import term

from .source_files import signal_counts


def render_review(report) -> None:
    """Lines are written whole, so a path or a line to paste is never broken."""
    dot = term.glyph('·', sys.stdout)
    term.header('Sources', stream=sys.stdout)
    workspaces = report['workspaces']
    if any('lines' in workspace for workspace in workspaces):
        _render_tested(workspaces, dot)
        return
    for workspace in workspaces:
        _render_suggested(workspace, dot)
    flagged = sum(workspace['flagged_count'] for workspace in workspaces)
    where = f" in {term.count(len(workspaces), 'workspace')}" if len(workspaces) > 1 else ''
    term.summary(f"{term.count(flagged, 'file')} suggested for review{where}" if flagged else
                 'No files suggested for review', stream=sys.stdout)


def _write(line: str, indent: int) -> None:
    term.emit_line(' ' * indent + line, stream=sys.stdout, required=True)


def _render_tested(workspaces, dot) -> None:
    """What the tested ignore lines would exclude, keep and bring back."""
    totals = dict.fromkeys(('excluded', 'kept', 'newly_included'), 0)
    for workspace in workspaces:
        term.section(f"Ignore lines tested in {workspace['name']}", stream=sys.stdout)
        found = [key for key in totals if workspace[key]]
        for key in found:
            totals[key] += len(workspace[key])
            _write(f"{key.replace('_', ' ').capitalize()} {dot} {term.count(len(workspace[key]), 'file')}", 2)
            for path in workspace[key]:
                _write(path, 4)
        if not found:
            term.step('info', 'No files', stream=sys.stdout)
    term.summary(f"{term.count(totals['excluded'], 'file')} excluded {dot} {totals['kept']:,} kept {dot} "
                 f"{totals['newly_included']:,} newly included", notes=('daecore.toml is unchanged',), stream=sys.stdout)


def _render_suggested(workspace, dot) -> None:
    """One workspace's flagged groups with every file's evidence, then the ignore lines to paste."""
    term.section(f"Suggestions in {workspace['name']}", stream=sys.stdout)
    for group in workspace['groups']:
        _render_flagged(group, dot)
    for path in workspace['not_fully_compared']:
        _write(f"{path} — not fully compared: most of its units are in more than "
              f"{term.count(workspace['unit_file_cap'], 'file')}", 2)
    if not workspace['groups'] and not workspace['not_fully_compared']:
        term.step('info', 'No files suggested for review', stream=sys.stdout)
    lines = [group['ignore_line'] for group in workspace['groups'] if group['ignore_line'] and not group['declaration']]
    if lines:
        # As written, so a line can go to `--ignore` or into the workspace's ignore patterns in daecore.toml.
        _write('Suggested ignore patterns', 2)
        for line in lines:
            _write(json.dumps(line, ensure_ascii=False) + ',', 4)
        term.paragraph('Save one with `daecore sources -w WORKSPACE --ignore LINE`', indent=2, copy=True, stream=sys.stdout)


def _render_flagged(group, dot) -> None:
    extent = (f"{group['selected_flagged_count']:,} of {term.count(group['selected_count'], 'selected file')} flagged"
              if group['selected_count'] is not None else 'current selection incomplete')
    _write(f"{group['path']} {dot} {extent} {dot} {signal_counts(group['signal_counts'], dot)}", 2)
    for file in group['files']:
        _write(f"{file['path']} — {_evidence(file, dot)}", 4)
        for facts in file['signals'].values():
            _show_passages(facts)
    if group['declaration']:
        _show_declaration(group)


def _show_passages(facts) -> None:
    for passage in facts.get('passages', ()):
        _write(f"unit {passage['unit']} also appears as unit {passage['other_unit']} in "
              f"{facts['path']}: {passage['text']}", 6)


def _show_declaration(group) -> None:
    """The declaration that selects these files, and how it could name fewer of them."""
    cited = any(file['memory_cites'] for file in group['files'])
    _write(f"{'Selected by declaration' if cited else 'Narrow the declaration'} {group['declaration']}", 4)
    source = group.get('current_declaration') or {}
    for key in ('path', 'files'):
        if source.get(key):
            _write(f'{key} = ' + json.dumps(source[key], ensure_ascii=False), 6)


def _evidence(file, dot) -> str:
    """Why one file was flagged, then whether a memory cites it and whether anything links to it."""
    evidence = [_signal(signal, facts) for signal, facts in file['signals'].items()]
    if file['memory_cites']:
        evidence.append('cited by a memory')
    if not file['has_inbound_reference']:
        evidence.append('nothing refers to it')
    return f' {dot} '.join(evidence)


def _signal(signal: str, facts) -> str:
    label = signal.replace('_', ' ')
    if 'path' in facts:
        return f"{label} of {facts['path']} ({facts['share']:.0%}, {term.count(facts['shared_units'], 'matching unit')})"
    if 'words' in facts:
        return f"{label} ({term.count(facts['words'], 'word')})"
    if 'templates' in facts:
        return f"{label} ({term.count(facts['templates'], 'template')} across {term.count(facts['lines'], 'line')})"
    return f"{label} ({facts['sentence_line_share']:.1%} of {term.count(facts['lines'], 'line')} are sentence-like)"


__all__ = ['render_review']
