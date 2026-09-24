"""GitHub heading anchors: the slug of a heading's text and its numbered duplicates.

A slug lowercases the heading's rendered text, drops every character that is not
a letter, mark, number, space, hyphen or underscore, and turns each space into a
hyphen. Repeated slugs in one document gain ``-1``, ``-2`` and so on, counted over
every heading in document order, exactly as github-slugger 2.0.0 counts them.
"""

from __future__ import annotations

from daecore.documents._slug_table import DROPPED


def github_slug(text: str) -> str:
    """The anchor GitHub derives from one heading's rendered text."""
    return DROPPED.sub('', text.lower()).replace(' ', '-')


class SlugCounter:
    """Number repeated anchors within one document, in document order."""

    def __init__(self) -> None:
        self._occurrences: dict[str, int] = {}

    def claim(self, text: str) -> str:
        """The unique anchor for the next heading with this rendered text."""
        base = github_slug(text)
        result = base
        while result in self._occurrences:
            self._occurrences[base] += 1
            result = f'{base}-{self._occurrences[base]}'
        self._occurrences[result] = 0
        return result


__all__ = ['SlugCounter', 'github_slug']
