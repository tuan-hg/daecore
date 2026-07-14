"""Shared visual language for Questionary-backed interactive checklists.

Selection and cursor position are communicated by durable symbols (``●`` and
the pointer), not by painting an entire terminal row. Full-row backgrounds and
reverse video are intentionally forbidden: terminal themes vary widely, and
both can turn a legible foreground accent into the low-contrast slab seen on
some Windows Terminal palettes.
"""
from __future__ import annotations

from prompt_toolkit.styles import Style


def checklist_style() -> Style:
    """Return the shared, background-free style for interactive checklists."""
    return Style([
        ('qmark', 'noinherit noreverse fg:ansicyan bold'),
        ('question', 'noinherit noreverse bold'),
        ('answer', 'noinherit noreverse fg:ansicyan bold'),
        ('instruction', 'noinherit noreverse dim italic'),
        ('separator', 'noinherit noreverse dim'),
        ('pointer', 'noinherit noreverse fg:ansicyan bold'),
        ('highlighted', 'noinherit noreverse bold'),
        ('selected', 'noinherit noreverse fg:ansicyan bold'),
        ('text', 'noinherit noreverse'),
        ('choice-name', 'noinherit noreverse bold'),
        ('choice-meta', 'noinherit noreverse dim'),
        ('choice-detail', 'noinherit noreverse dim'),
        ('disabled', 'noinherit noreverse dim italic'),
    ])


def checklist_title(
    name: str,
    meta: str,
    detail: str,
    *,
    name_width: int,
    meta_width: int,
) -> list[tuple[str, str]]:
    """Build a stable three-column title with role-specific hierarchy."""
    return [
        ('class:choice-name', f'{name:<{name_width}}  '),
        ('class:choice-meta', f'{meta:<{meta_width}}  '),
        ('class:choice-detail', detail),
    ]


def checklist_separator(label: str, context: str) -> str:
    """Render a compact structural break without a full-width rule."""
    return f'── {label} · {context} ──'


CHECKLIST_INSTRUCTION = '↑↓ move  ·  space toggle  ·  enter confirm'


__all__ = [
    'CHECKLIST_INSTRUCTION',
    'checklist_separator',
    'checklist_style',
    'checklist_title',
]
