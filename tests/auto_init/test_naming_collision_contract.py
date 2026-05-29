"""Contract: assign_names never silently loses or collapses a source.

Defect class — naming collision. The auto-init pipeline derives a source name
per grouped source; two different paths can derive the same name (e.g.
docs/a/lessons.md and docs/b/lessons.md both → "lessons"). The risk is a
collision silently dropping one source from the generated daecore.toml, so that
corpus is never indexed. assign_names must instead:

  - return exactly one NamedSource per input, in input order (no drop/reorder);
  - produce globally unique final names (collisions disambiguated, not merged);
  - keep every final name inside the source-name regex and length cap;
  - surface sanitizations in `renames` and collision resolutions in
    `collisions_resolved` (never silent);
  - resolve deterministically under no_prompt=True (option 3, parent-dir prefix).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.auto_init import GroupedSource  # noqa: E402
from daecore.auto_init.naming import _NAME_RE, assign_names  # noqa: E402


def _src(path: str, *, kind: str = 'single_file', parser: str = 'bullet_lessons') -> GroupedSource:
    return GroupedSource(kind=kind, path=path, parser=parser, confidence='high')


@pytest.mark.contract
class AssignNamesCollisionContractTests(unittest.TestCase):
    def test_no_source_dropped_or_reordered(self) -> None:
        sources = [
            _src('docs/a/lessons.md'),
            _src('docs/b/lessons.md'),  # collides with the first
            _src('docs/errors.md'),
        ]
        named, _renames, _collisions = assign_names(sources, no_prompt=True)
        self.assertEqual(len(named), len(sources))
        self.assertEqual([n.source for n in named], sources)  # order + identity

    def test_collision_resolves_to_unique_names_not_a_merge(self) -> None:
        sources = [_src('docs/a/lessons.md'), _src('docs/b/lessons.md')]
        named, _renames, collisions = assign_names(sources, no_prompt=True)
        names = [n.name for n in named]
        self.assertEqual(len(set(names)), len(names))  # unique → neither dropped
        # Both colliding paths surface in the resolution map — never silent.
        self.assertEqual(set(collisions), {'docs/a/lessons.md', 'docs/b/lessons.md'})

    def test_all_final_names_match_source_name_regex(self) -> None:
        sources = [
            _src('docs/how-to.md'),       # hyphen → sanitized
            _src('docs/a/lessons.md'),
            _src('docs/b/lessons.md'),    # collision
        ]
        named, _renames, _collisions = assign_names(sources, no_prompt=True)
        for n in named:
            self.assertRegex(n.name, _NAME_RE)
            self.assertLessEqual(len(n.name), 32)

    def test_sanitization_is_recorded_in_renames(self) -> None:
        sources = [_src('docs/how-to.md')]
        named, renames, _collisions = assign_names(sources, no_prompt=True)
        self.assertEqual(named[0].name, 'how_to')
        self.assertIn('docs/how-to.md', renames)
        self.assertIn('how_to', renames['docs/how-to.md'])

    def test_no_collision_leaves_resolution_map_empty(self) -> None:
        sources = [_src('docs/a/lessons.md'), _src('docs/b/errors.md')]
        named, _renames, collisions = assign_names(sources, no_prompt=True)
        self.assertEqual(collisions, {})
        self.assertEqual([n.name for n in named], ['lessons', 'errors'])

    def test_three_way_collision_still_yields_unique_names(self) -> None:
        sources = [_src(f'docs/{d}/lessons.md') for d in ('a', 'b', 'c')]
        named, _renames, collisions = assign_names(sources, no_prompt=True)
        names = [n.name for n in named]
        self.assertEqual(len(set(names)), 3)
        self.assertEqual(set(collisions), {f'docs/{d}/lessons.md' for d in ('a', 'b', 'c')})

    def test_deterministic_under_no_prompt(self) -> None:
        sources = [_src(f'docs/{d}/lessons.md') for d in ('a', 'b', 'c')]
        first = assign_names(sources, no_prompt=True)
        second = assign_names(sources, no_prompt=True)
        self.assertEqual([n.name for n in first[0]], [n.name for n in second[0]])
        self.assertEqual(first[1], second[1])
        self.assertEqual(first[2], second[2])


if __name__ == '__main__':
    unittest.main()
