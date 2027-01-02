"""The published code reference check one read sees, and what a paged read binds it by.

Each hourly check publishes a complete result as a round; a read pins the
published round inside the store snapshot it joins in, so counts, flags,
inspect and file filters agree with each other, and stay put through
restarts and while the next check runs. Every reader of name history asks
here.
"""
from __future__ import annotations


class NameRound:
    """The published round in one store snapshot, with each of its projects."""

    def __init__(self, reader):
        self.reader = reader
        self.round_id = reader.name_published_round()
        self.projects = reader.name_round_projects(self.round_id)

    @property
    def complete(self) -> bool:
        """Whether a check has published a result yet."""
        return self.round_id is not None

    def published_at(self) -> float | None:
        """When the round was published, which each result section shows once beside its evidence dates."""
        return self.reader.name_round_published_at(self.round_id) if self.complete else None

    def finished_at(self, workspace_ids) -> float | None:
        """When the evidence behind the round's result for ``workspace_ids`` was gathered, for its earliest
        project: a project the round checked, by its scan's finish; one it could not, by the result it carries."""
        times = [project.scan_finished if project.unchecked is None else project.carried_since
                 for key, project in self.projects.items() if key in workspace_ids]
        times = [value for value in times if value is not None]
        return min(times) if times else None

    def listing_root(self, workspace_id) -> str | None:
        """The root the check behind ``workspace_id``'s result listed its files under, if one did."""
        project = self.projects.get(workspace_id)
        return None if project is None else project.root

    def listing(self, workspace_id, file_name: str):
        """The root and the logical and physical path of each file that may be called ``file_name``, a folded name, of
        those the check behind ``workspace_id``'s result listed, carried with that result when the round could not
        check the project; None when no check listed its files. A check that listed none leaves an empty listing,
        which stays apart from none."""
        project = self.projects.get(workspace_id)
        if project is None or project.alias_map is None:
            return None
        return project.root, self.reader.name_aliases_called(project.alias_map, file_name)

    def binding(self) -> dict:
        """What a paged read of the round's file matches binds."""
        return {'round': self.round_id}


__all__ = ['NameRound']
