"""The published code name check one read sees, and what a paged read binds it by.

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

    def finished_at(self, workspace_ids) -> float | None:
        """When the evidence behind the round's result for ``workspace_ids`` was gathered, for its earliest
        project: a project the round checked, by its scan's finish; one it could not, by the result it carries."""
        times = [project.scan_finished if project.unchecked is None else project.carried_since
                 for key, project in self.projects.items() if key in workspace_ids]
        times = [value for value in times if value is not None]
        return min(times) if times else None

    def alias_pairs(self, workspace_id):
        """The logical and physical path of every file ``workspace_id``'s check listed, or None when the round
        could not check it."""
        project = self.projects.get(workspace_id)
        if project is None or project.unchecked is not None:
            return None
        return () if project.alias_map is None else self.reader.name_alias_pairs(project.alias_map)

    def binding(self) -> dict:
        """What a paged read of the round's file matches binds."""
        return {'round': self.round_id}


__all__ = ['NameRound']
