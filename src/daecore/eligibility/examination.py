"""Look once at each file a survey's walks listed, and let every lane that listed it judge what is there."""
from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from daecore._walk_scratch import WINDOW
from daecore.eligibility.file_evidence import ListedFile
from daecore.eligibility.lanes import DeclaredLane, DiscoveryLane
from daecore.eligibility.survey_store import Fact, SurveyStore
from daecore.filesystem_walk import physical_path


def examine(store: SurveyStore, lanes: Sequence[DeclaredLane | DiscoveryLane], root: Path) -> None:
    """Examine each distinct spelling once, after listing. ``lanes`` are in the order the store numbers them."""
    facts: list[Fact] = []
    for folder, names in store.folders():
        listing = _Folder(folder, root, large=store.large)
        for name, claims in names:
            claims = [claim for claim in claims if lanes[claim[0]].open]
            if claims:
                _examine_name(listing, name, claims, lanes, facts)
            if len(facts) >= WINDOW:
                store.add_facts(facts)
                facts.clear()
    store.add_facts(facts)


def _examine_name(listing: _Folder, name: str, claims, lanes, facts: list[Fact]) -> None:
    """Add what each lane makes of one file. An earlier claim on it can close a lane, so every claim asks again."""
    try:
        listed = listing.look_at(name)
    except (OSError, ValueError) as exc:
        for number, _, _ in claims:
            if lanes[number].open:
                lanes[number].fail(exc)
        return
    for number, spelling, place in claims:
        lane = lanes[number]
        fact = lane.examine(listed, spelling, place) if lane.open else None
        if fact is not None:
            facts.append(fact)


class _Folder:
    """One folder whose names the walks listed. On Windows one request describes the ordinary files of a large survey."""

    def __init__(self, folder: str, root: Path, *, large: bool):
        self._path, self._root, self._ordinary = Path(folder + '/'), root, {}
        if os.name == 'nt' and large and self._path.is_relative_to(root):
            from daecore._windows_directory import ordinary_files

            prefix = self._path.relative_to(root).as_posix()
            self._prefix = '' if prefix == '.' else prefix + '/'
            self._ordinary = ordinary_files(str(physical_path(self._path)), WINDOW)

    def look_at(self, name: str) -> ListedFile:
        info = self._ordinary.get(name)
        if info is not None:
            return ListedFile(self._prefix + name, info)
        return ListedFile.observe(self._path / name, self._root)


__all__ = ['examine']
