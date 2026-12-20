"""CLI inspection of one memory, passage or document."""
from __future__ import annotations

from .memory import memory_lines
from .presentation import display_labels, shown_inspection
from .sources import document_lines, passage_lines


def render_inspection_markdown(payload: dict) -> str:
    lane = payload.get('lane')
    shown = display_labels(payload)
    lines = [f"# Evidence: {shown(payload.get('id'))}", '', f'- lane: `{lane}`']
    if lane == 'source_document':
        lines.extend(document_lines(payload['document']))
    elif lane in ('owned_memory', 'mirrored_memory'):
        lines.extend(memory_lines(payload, shown))
    else:
        lines.extend(passage_lines(payload, shown))
    return '\n'.join(lines) + '\n'


__all__ = ['render_inspection_markdown', 'shown_inspection']
