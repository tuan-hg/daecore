"""The example calls in the MCP reference, each cut from a recorded reply of the invented project Demo1."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CAPTURES = Path(__file__).resolve().parents[1] / 'tools' / 'demo1' / 'captures'
#: A longer text is cut at a word, so that an excerpt shows the shape of a reply on one screen.
TEXT_CHARS = 170
WIDTH = 100
ALL = object()


@dataclass(frozen=True)
class Example:
    capture: str
    situation: str
    keep: dict
    """The fields to show: ``ALL`` for a whole value, a dict for part of an object, or a dict of positions for a list."""
    reading: str
    relies_on: tuple[str, ...]
    """What the two texts say about the reply; a new recording that no longer shows it needs new texts."""


_ITEM = {'id': ALL, 'recorded_at': ALL, 'content': ALL}

EXAMPLES = {
    'recall': Example(
        'session-search', 'A release has a problem 21 minutes after it was deployed. Before the agent suggests a '
        'rollback, it asks what past work says.',
        {'outcome': ALL, 'items': {
            0: {'rank': ALL, **_ITEM},
            1: {'rank': ALL, 'id': ALL, 'support': {'status': ALL, 'target_path': ALL, 'was': ALL, 'now': ALL,
                                                   'tool': ALL}, 'recorded_at': ALL, 'content': ALL},
            2: {'rank': ALL, 'id': ALL, 'source_path': ALL, 'content': ALL}}},
        'The first memory warns against the rollback. The second looks like permission, but `support` shows that the '
        'guide it quotes has changed from 30 to 15 minutes. The third is that guide. '
        '[`correct_memory`](#correct_memory) shows how the agent repairs the second one.',
        ('broke bookings', '"changed"', 'within 30 minutes', 'within 15 minutes', 'docs/deploy.md')),
    'correct_memory': Example(
        'session-correction', 'The memory about the 30-minute rollback window is out of date, as the reply to '
        '[`recall`](#recall) showed. The agent has checked the deploy guide and replaces it.',
        {'outcome': ALL, 'correction_id': ALL, 'id': ALL, 'retired': ALL, 'notes_left': {
            'mem_1ee5d58666718080': {'items': {0: {'content': ALL}}}}},
        'The new memory has its own `id`, and the old one is `retired` but kept in the history. `correction_id` can '
        'undo the correction. `notes_left` shows a note that stayed on the old memory, so the agent can carry over '
        'what still matters.',
        ('"replaced"', '"retired"', '"correction_id"', 'Check whether')),
    'remember': Example(
        'worker-health-save', 'The agent has added a health check to a background worker, and saves what it built.',
        {'outcome': ALL, 'id': ALL, 'related_memories': {
            0: {'id': ALL, 'similarity': ALL, 'recorded_at': ALL, 'content': ALL}}},
        'The save succeeded, and `related_memories` brings up a lesson from an earlier outage: a health check must '
        'not query the database. The agent can now fix the health check and correct its own memory.',
        ('"created"', 'must not query the database')),
    'inspect': Example(
        'upload-limit-history', '"Has the upload limit changed since it was saved?" The agent opens the memory with '
        'its history.',
        {'content': ALL, 'state': ALL, 'created_by': ALL, 'citations': {0: {'target_path': ALL, 'target_quote': ALL}},
         'lineage': {'events': {0: {'operation': ALL, 'at': ALL, 'reason': ALL, 'replaces': ALL}}}, 'bodies': ALL},
        '`lineage` says when the memory changed and why, and `bodies` holds the earlier wording. The citation quotes '
        'the line of code that sets the limit.',
        ('larger than 25 MB', 'larger than 10 MB', '"replace"', 'MAX_UPLOAD_MB = 25')),
    'explore_link': Example(
        'job-queue-links', '"What relies on the job-queue decision before I change it?" The agent follows the links '
        'that lead to that document.',
        {'items': {1: {'id': ALL, 'depth': ALL, 'content': ALL, 'shortened': ALL},
                   2: {'id': ALL, 'depth': ALL, 'content': ALL, 'shortened': ALL},
                   3: {'id': ALL, 'depth': ALL, 'source_path': ALL}},
         'links': {0: ALL, 1: ALL, 2: ALL}, 'counts': ALL, 'complete': ALL},
        'Two memories cite the decision, and one document links to it. Each row of `links` reads from, kind, to, with '
        'the quoted words. `depth` 2 would be what relies on those in turn.',
        ('{"cites": {"in": 2}, "points_to": {"in": 1}}', '"quote"')),
    'fetch_stats': Example(
        'saved-in-october', '"What has each agent saved since the start of October?" The agent counts by app and '
        'state instead of listing.',
        {'totals': ALL, 'groups': {'dimensions': ALL, 'buckets': ALL}, 'next': {0: {'tool': ALL}}},
        'The counts are exact: Codex saved five memories, and one of them is no longer current. `retired` counts memories that a correction replaced or withdrew. `next` offers the '
        '[`browse`](#browse) call that lists the memories behind a group.',
        ('"codex-mcp-client", "state": "current"}, "records": 4', '"codex-mcp-client", "state": "retired"}, "records": 1', '"browse"')),
    'recent_context': Example(
        'changes-since-oct-28', 'The agent returns to a project after two days and asks what changed.',
        {'items': {0: {'id': ALL, 'activity_at': ALL, 'activity_kind': ALL, 'client': ALL, 'content': ALL},
                   1: {'id': ALL, 'activity_at': ALL, 'activity_kind': ALL, 'client': ALL, 'content': ALL,
                       'correction': {'events': {0: {'reason': ALL}}}}}, 'span': ALL},
        'The newest change comes first. `activity_kind` tells a new memory from a corrected one, and `client` names '
        'the agent app that wrote it.',
        ('"created"', '"replaced"', '"client"')),
}


def recording(name: str) -> dict:
    return json.loads((CAPTURES / f'{name}.json').read_text(encoding='utf-8'))


def _text(value: str) -> str:
    if len(value) <= TEXT_CHARS:
        return value
    return value[:TEXT_CHARS].rsplit(None, 1)[0] + ' …'


def _everything(value) -> dict:
    return dict.fromkeys(range(len(value)) if isinstance(value, list) else value, ALL)


def _lines(value, keep, indent: int, *, cut: bool = True) -> list[str]:
    """JSON with a comment wherever fields or items are left out; the comments make it JSONC."""
    if keep is ALL:
        if not isinstance(value, dict | list):
            return [json.dumps(_text(value) if cut and isinstance(value, str) else value, ensure_ascii=False)]
        compact = json.dumps(value, ensure_ascii=False)
        if len(compact) + indent <= WIDTH:
            return [compact]
        keep = _everything(value)
    pad, listed = ' ' * (indent + 2), isinstance(value, list)
    unknown = [key for key in keep if (key >= len(value) if listed else key not in value)]
    if unknown:
        raise KeyError(f'the recording has no {unknown}')
    shown = [(key, value[key]) for key in (range(len(value)) if listed else value) if key in keep]
    out = ['[' if listed else '{']
    for place, (key, part) in enumerate(shown):
        lines = _lines(part, keep[key], indent + 2, cut=cut)
        lead = '' if listed else json.dumps(key) + ': '
        out.append(pad + lead + lines[0])
        out.extend(lines[1:])
        if place < len(shown) - 1:
            out[-1] += ','
    left = len(value) - len(shown)
    if left:
        noun = 'item' if listed else 'field'
        out.append(f'{pad}// {left} more {noun}{"" if left == 1 else "s"}')
    out.append(' ' * indent + (']' if listed else '}'))
    return out


def excerpt(example: Example) -> str:
    return '\n'.join(_lines(recording(example.capture)['reply'], example.keep, 0))


def section(tool: str) -> list[str]:
    """The Markdown of one tool's example; none for a tool without a recording."""
    example = EXAMPLES.get(tool)
    if example is None:
        return []
    arguments = recording(example.capture)['arguments']
    # A call is shown whole, with no text cut, so that it can be read as one that works.
    call = '\n'.join(_lines(arguments, _everything(arguments), 0, cut=False))
    return ['**Example.** ' + example.situation, '', '```json', call, '```', '',
            'Part of the reply:', '', '```jsonc', excerpt(example), '```', '', example.reading, '']
