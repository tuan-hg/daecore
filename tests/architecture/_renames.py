"""Old-to-new rename maps for the architecture baselines.

A layout change moves modules and test files; the baselines that name them
move through one reviewed map. Each writer renames the recorded entries and
only then compares them with the tree, so growth is still refused: a map moves
an entry, it never admits a new one.

The map is JSON with four optional sections:

    {
      "modules": {"daecore.old": "daecore.new"},
      "names":   {"daecore.old:_helper": "daecore.new:_helper"},
      "files":   {"src/daecore/old.py": "src/daecore/new.py",
                  "tests/old/test_a.py": "tests/new/test_a.py"},
      "pairs":   {"cli->storage": "cli->memory"}
    }

A list value records a split: the old entry may reappear as any one of the
listed entries, never as several, so a split cannot multiply what the baseline
allows. Several old entries may map to one new entry, a merge. Files are
repository-relative. A private name follows its module unless ``names`` moves
it explicitly.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

_SECTIONS = ('modules', 'names', 'files', 'pairs')


@dataclass(frozen=True)
class RenameMap:
    modules: dict[str, tuple[str, ...]] = field(default_factory=dict)
    names: dict[str, tuple[str, ...]] = field(default_factory=dict)
    files: dict[str, tuple[str, ...]] = field(default_factory=dict)
    pairs: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def module(self, module: str) -> tuple[str, ...]:
        return self.modules.get(module, (module,))

    def name(self, module: str, name: str) -> tuple[tuple[str, str], ...]:
        """New ``(module, name)`` spellings of one recorded private name."""
        moved = self.names.get(f'{module}:{name}')
        if moved is not None:
            return tuple(tuple(entry.split(':', 1)) for entry in moved)
        return tuple((new, name) for new in self.module(module))

    def file(self, path: str) -> tuple[str, ...]:
        return self.files.get(path, (path,))

    def pair(self, pair: str) -> tuple[str, ...]:
        return self.pairs.get(pair, (pair,))


EMPTY = RenameMap()


def unaccounted(
    recorded: Iterable[Hashable],
    current: Iterable[Hashable],
    spellings: Callable[[Hashable], Iterable[Hashable]],
) -> list[Hashable]:
    """Current entries that no recorded entry accounts for: the growth.

    ``spellings(entry)`` gives what a recorded entry may be called after the
    map. Each recorded entry accounts for at most one current entry, so an
    entry split in the map is matched in one of its parts only. Both sides are
    multisets; the matching is maximal (augmenting paths), so the answer does
    not depend on order.
    """
    current = list(current)
    positions: dict[Hashable, list[int]] = {}
    for position, entry in enumerate(current):
        positions.setdefault(entry, []).append(position)
    options = [
        [position for spelling in dict.fromkeys(spellings(entry))
         for position in positions.get(spelling, ())]
        for entry in recorded
    ]
    holder: list[int | None] = [None] * len(current)
    for start in range(len(options)):
        # One augmenting-path search, iterative: frames of (recorded, choices).
        frames = [(start, iter(options[start]))]
        path: list[tuple[int, int]] = []
        seen: set[int] = set()
        while frames:
            owner, choices = frames[-1]
            for position in choices:
                if position in seen:
                    continue
                seen.add(position)
                path.append((owner, position))
                if holder[position] is None:
                    for taker, taken in path:
                        holder[taken] = taker
                    frames.clear()
                else:
                    frames.append((holder[position], iter(options[holder[position]])))
                break
            else:
                frames.pop()
                if path and frames:
                    path.pop()
    return [entry for position, entry in enumerate(current) if holder[position] is None]


def load(path: Path) -> RenameMap:
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or set(raw) - set(_SECTIONS):
        raise ValueError(f'rename map sections must be among {_SECTIONS}')
    sections: dict[str, dict[str, tuple[str, ...]]] = {}
    for section in _SECTIONS:
        entries = raw.get(section, {})
        if not isinstance(entries, dict):
            raise ValueError(f'rename map section {section!r} must be an object')
        normalized = {}
        for old, new in entries.items():
            values = (new,) if isinstance(new, str) else tuple(new) if isinstance(new, list) else ()
            if not values or not all(isinstance(value, str) and value for value in values):
                raise ValueError(f'rename map entry {section}.{old} must name new entries')
            if section == 'names' and not all(':' in value for value in (old, *values)):
                raise ValueError(f"rename map names are spelled 'module:name': {old}")
            normalized[old] = values
        sections[section] = normalized
    return RenameMap(**sections)


def writer_arguments(argv: list[str], usage: str) -> RenameMap:
    """Parse ``--write [--rename MAP]`` for a baseline writer."""
    if argv == ['--write']:
        return EMPTY
    if len(argv) == 3 and argv[:2] == ['--write', '--rename']:
        return load(Path(argv[2]))
    raise SystemExit(usage)
