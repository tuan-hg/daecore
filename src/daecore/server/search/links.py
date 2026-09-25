"""Paired index and canonical memory snapshots for link navigation."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from daecore.server.search.link_walks import SnapshotRetired


@dataclass(frozen=True, slots=True)
class LinkAccess:
    """What one reader may see.

    ``workspaces`` are the selected workspaces, empty when the request's
    workspace did not resolve; ``scopes`` add the import sources consent
    allows, whose mirrored note files are documents too; ``roots`` holds every
    registered workspace's root, for resolving written links; ``consent`` is
    the snapshot imported memory's visibility follows. ``epoch`` binds the
    resulting access and resolver roots, not sync or availability bookkeeping.
    """

    workspaces: tuple[str, ...]
    scopes: tuple[str, ...]
    roots: Mapping[str, str]
    consent: Mapping[str, Any]
    epoch: str

    def admit(self, record) -> bool:
        """Whether the reader may see a memory the store returned. Held and
        erased memories never come back from the store at all."""
        from daecore.memory.policy import record_is_consented

        return record_is_consented(record, dict(self.consent))


class _SnapshotStore:
    """A canonical store read snapshot, as the graph and citation lookups read it."""

    def __init__(self, reader) -> None:
        self.backend = reader

    def get(self, record_id: str):
        return self.backend.get_record(record_id)


class _NoMemory:
    """An installation that has provisioned no memory store yet: nothing cites
    and nothing is cited, while its documents still link."""

    def __init__(self) -> None:
        self.backend = self

    def get(self, record_id: str):
        return None

    def incoming_citation_candidates(self, target_id: str, **_page):
        return []

    def reason_citation_candidates(self, holder_id: str, **_page):
        return []

    def predecessor_ids(self, record_id: str, **_page):
        return []

    def links_revision(self, scopes):
        return 0


@contextmanager
def link_snapshot(searcher, store, access: LinkAccess) -> Iterator[tuple[Any, _SnapshotStore | _NoMemory]]:
    """One index snapshot and one store snapshot, yielded as the index
    connection and the store; ``store`` is None where no memory store was
    provisioned yet. A change that retires either snapshot while the read ran
    raises :class:`SnapshotRetired` once both are closed."""
    from daecore.memory.backend_errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged

    try:
        with searcher.read_snapshot(workspace_ids=access.workspaces or None, include_vectors=False):
            if store is None:
                yield searcher.conn, _NoMemory()
            else:
                with store.backend.query_snapshot() as reader:
                    reader.attach_query_snapshot(searcher.conn, link_scopes=access.scopes)
                    yield searcher.conn, _SnapshotStore(reader)
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise SnapshotRetired(str(exc)) from exc
