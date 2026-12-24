"""The look of interactive checklists. Marks show what is ticked and where the cursor stands: a painted row turns into a
low-contrast slab in some Windows Terminal schemes."""
from __future__ import annotations

from prompt_toolkit.styles import Style


def checklist_style() -> Style:
    """Return the shared, background-free style for interactive checklists."""
    return Style([
        ('qmark', 'noinherit noreverse bold'),
        ('question', 'noinherit noreverse bold'),
        ('answer', 'noinherit noreverse bold'),
        ('instruction', 'noinherit noreverse dim italic'),
        ('separator', 'noinherit noreverse dim'),
        ('pointer', 'noinherit noreverse bold'),
        ('highlighted', 'noinherit noreverse bold'),
        ('selected', 'noinherit noreverse bold'),
        ('text', 'noinherit noreverse'),
        ('choice-name', 'noinherit noreverse bold'),
        ('choice-meta', 'noinherit noreverse dim'),
        ('choice-detail', 'noinherit noreverse dim'),
        ('disabled', 'noinherit noreverse dim italic'),
    ])


def checklist_title(name: str, detail: str, *, name_width: int, note: str = '',
                    note_width: int = 0) -> list[tuple[str, str]]:
    """One choice in aligned columns: its name, a short note such as a count when the list has one, and its detail."""
    between = [('class:choice-meta', f'{note:<{note_width}}  ')] if note_width else []
    return [('class:choice-name', f'{name:<{name_width}}  '), *between, ('class:choice-detail', detail)]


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
