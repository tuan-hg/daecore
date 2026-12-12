"""Coordinated exact-read leases, enrichment and revision binding."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from daecore import file_probe, read_posture
from daecore.memory.filtering import Filters
from daecore.memory.name_round import NameRound
from daecore.request_deadline import current_deadline
from daecore.server.reads.pagination import (
    PageError,
    access_binding,
    digest,
)
from daecore.server.reads.retries import retry_read
from daecore.time_utils import format_time, sortable_time


@dataclass(frozen=True)
class Sources:
    """Declared read inputs, distinct from the handles a snapshot can open."""

    searcher: Any
    memory_database: Any
    selection: Any
    policy_snapshot: Callable[[], dict]
    on_projects: Callable | None = None


@dataclass(frozen=True)
class Needs:
    memory: bool = True
    corpus: bool = True
    links: bool = False
    labels: bool = False
    support: bool = False
    withdrawals_only: bool = False
    project_origins: bool = False
    names: bool = False
    # Selecting the memories a missing code name flags: a cursor binds the queue's own state.
    flagged: bool = False
    returns: bool = False


def read_snapshot(sources: Sources, needs: Needs, read, *, retry=True, may_retry=None):
    """Retry changed data under the original request and the read's own limits.

    Every failed attempt closes both leases before waiting. Access changes and
    cursor validation are PageErrors, deliberately outside this retry set. A
    direct reader without a request deadline keeps the ordinary explicit retry.
    """
    from daecore.classifier.labels import current_contract
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalDataChanged

    request = current_deadline()
    if request is not None:
        request.check()
    # Selection and filters were compiled for this policy. A retry may refresh
    # data, but must not adopt a different access or classifier contract, even
    # when construction of the first snapshot fails before returning a handle.
    binding = (current_contract(), access_binding(sources.policy_snapshot())) if retry and request is not None else None
    def attempt():
        with ExitStack() as stack:
            snapshot = Snapshot(sources, stack, needs)
            snapshot.recheck(binding=binding)
            result = read(snapshot, stack)
            snapshot.recheck()
            if sources.on_projects is not None:
                sources.on_projects(snapshot.link_roots().projects.labels)
        return result

    return retry_read(attempt, retryable=lambda exc: isinstance(exc, (MemoryQueryChanged, RetrievalDataChanged)),
                      retry=retry, may_retry=may_retry)


class Snapshot:
    """Both lanes' leases and the exact state a cursor binds to."""

    def __init__(self, sources: Sources, stack: ExitStack, needs: Needs):
        self.sources = sources
        self._label_state(needs)
        self.policy = sources.policy_snapshot()
        self._access = access_binding(self.policy)
        self.degradations: list[str] = []
        index_state = self._open_index(stack, needs)
        # Link conditions read memory's citations of whole documents as well.
        reads_store = needs.memory or needs.links or needs.project_origins or self.contract is not None
        database = sources.memory_database
        present = reads_store and database is not None and file_probe.path_exists(database.store_path)
        self._open_memory(stack, needs, present)
        self.return_revision = self.reader.delivery_revision() if self.reader and needs.returns else None
        # Record revisions bind annotations/attribution and link reads; labels
        # bind separately, including for a population that reads passages alone.
        self.memory_store_revision = (self.reader.record_revision() if self.reader and (needs.memory or needs.links)
                                      else None)
        self.name_round = NameRound(self.reader) if needs.names and self.reader else None
        self._root_view = None
        self._name_read = None
        self._flagged = None
        flagged_state = self.flagged_names().state if needs.flagged else None
        self.state = digest([index_state, self.memory_store_revision, self.contract, self.label_revision, self._access,
                             self.name_round.binding() if self.name_round is not None else None,
                             flagged_state, self.link_roots().projects.version if needs.project_origins else None])
        self.index_revision = index_state[2] if index_state else None
        self._memory_database = database if reads_store else None
        self._policy_snapshot = sources.policy_snapshot
        self._present = present

    def list_state(self, returns: bool) -> dict[str, str]:
        state = {'population': self.state}
        if returns:
            state['deliveries'] = digest(self.return_revision)
        return state

    def _label_state(self, needs):
        from daecore.classifier.labels import current_contract

        self.contract = current_contract()
        self.label_contract = None
        self.label_revision = None
        self.labels_readable = self.contract is None
        if needs.labels and self.contract is None:
            raise PageError('labels_unavailable', 'classifier labels are unavailable; no classifier is staged')

    def _open_index(self, stack, needs):
        from daecore.storage.index import file_ledger, metadata

        sources = self.sources
        selection = sources.selection
        # Support may need the index without making a memory-only page depend
        # on it. Required corpus/link reads still propagate acquisition errors.
        # Link reads need the index whatever lanes the population reads: the
        # status cache and memory's written links live there.
        reads_index = (needs.corpus and selection.workspace_ids) or needs.links or ((needs.support or needs.names) and needs.memory)
        self.searcher = sources.searcher if reads_index and sources.searcher is not None else None
        self.links_readable = self.searcher is not None
        # An unreadable corpus lane only degrades a population that reads it.
        # A request whose workspace does not resolve has no corpus lane at all,
        # which is a lane left unread rather than a lane holding nothing.
        if needs.corpus and selection.state == 'unresolved':
            self.degradations.append('corpus_workspace_unresolved')
        elif sources.searcher is None and selection.workspace_ids and needs.corpus:
            self.degradations.append('corpus_index_unavailable')
        if self.searcher is None:
            return None
        try:
            revision = stack.enter_context(self.searcher.read_snapshot(
                workspace_ids=selection.workspace_ids or None, include_memory=False, include_vectors=False,
            ))
            if needs.corpus and file_ledger.initial_indexing(self.searcher.conn, selection.workspace_ids):
                self.degradations.append('source_index_building')
            return [self.searcher.resolved_db_path, metadata.get_meta(self.searcher.conn, 'rebuild_nonce'), revision]
        except Exception:  # noqa: BLE001 -- optional support cannot require an available index
            if needs.corpus or needs.links:
                raise
            self.searcher = None
            self.links_readable = False
            return None

    def _attach_labels(self):
        if self.contract is None:
            return
        if self.reader is None:
            raise ValueError('the canonical label store is unavailable')
        self.label_revision = self.reader.label_revision()
        if self.searcher is not None:
            self.reader.attach_query_snapshot(self.searcher.conn, include_metadata=True, include_labels=True)
        self.label_contract = self.contract
        self.labels_readable = True

    def _open_memory(self, stack, needs, present):
        from daecore.memory.canonical.errors import MemoryQueryChanged

        self.reader = None
        try:
            if present:
                self.reader = stack.enter_context(self.sources.memory_database.query_snapshot(
                    withdrawals_only=needs.withdrawals_only,
                ))
            self._attach_labels()
        except MemoryQueryChanged:
            raise
        except Exception as exc:  # noqa: BLE001 -- unreadable enrichment is unknown, never a negative match
            if needs.labels:
                raise PageError('labels_unavailable', 'classifier labels could not be read; retry when the store is ready') from exc
            self.degradations.append('labels_unavailable')
        if self.reader is None and needs.memory:
            self.degradations.append('memory_store_unavailable')

    def link_scopes(self, selection) -> tuple[str, ...]:
        """The scopes whose documents this reader may see: its workspaces and
        the import sources its consent admits."""
        from daecore.memory.policy import consented_source_ids

        return (*selection.workspace_ids, *consented_source_ids(self.policy['consent']))

    def link_read(self, filters: Filters, selection, *, counting: bool = False, split=None):
        """The paired connection and visible scopes for link conditions and a
        count's link splits; with ``counting``, the reader keeps each listed
        record's numbers, and ``split`` names the splits and the links they read."""
        from daecore.server.reads.browse_links import LinkFilterRead
        from daecore.server.reads.link_rows import HolderLinks

        if filters.links is None and split is None:
            return None
        if not self.links_readable:
            raise PageError(
                'links_unavailable', 'the source index could not be opened, and link conditions and splits '
                'read it; retry when it is ready',
            )
        if self.reader is not None:
            self.reader.attach_query_snapshot(self.searcher.conn, include_metadata=True,
                                              include_labels=self.label_contract is not None,
                                              delivery_revision=self.return_revision)
        links = HolderLinks(self.searcher.conn, self.reader, consent=self.policy['consent'],
                            workspaces=selection.workspace_ids, scopes=self.link_scopes(selection),
                            roots=self.link_roots())
        return LinkFilterRead(links, conditions=filters.links or (), counting=counting, split=split)

    def resolve_origins(self, request):
        """Expand an origin name using the same snapshot that selects and counts the records."""
        if request.origin_selector is None:
            return request
        from dataclasses import replace

        from daecore.memory.filter_request import resolve_origin_workspace
        from daecore.memory.filter_sql import retained_origin_exists
        from daecore.server.scoping import WorkspaceRegistryUnavailable
        from daecore.workspace.scope import (
            AmbiguousWorkspaceError,
            WorkspaceSuffixCollision,
            display_label,
            named_workspaces,
        )

        projects = self.link_roots().projects
        registry = projects.registry

        def retained_origin(workspace_id):
            if self.reader is None:
                raise PageError('metadata_unavailable', 'retained workspace provenance could not be read')
            return retained_origin_exists(self.reader._connection(), workspace_id)

        try:
            ids, _label = resolve_origin_workspace(projects, request.origin_selector, retained_origin=retained_origin)
        except WorkspaceSuffixCollision as exc:
            raise PageError(WorkspaceRegistryUnavailable.code,
                            'the workspace registry is damaged; run `daecore doctor`') from exc
        except AmbiguousWorkspaceError as exc:
            names = ', '.join(sorted(display_label(entry, registry) for entry in exc.matches))
            raise PageError('invalid_filter', f'origin_workspace names more than one workspace: {names}') from exc
        except ValueError as exc:
            names = named_workspaces(tuple(sorted(display_label(entry, registry) for entry in registry.workspaces)))
            raise PageError('invalid_filter',
                            f'origin_workspace names no workspace; registered workspaces: {names}') from exc
        return replace(request, where=replace(request.where, origin_workspace=ids[0], linked_origins=ids[1:]))

    def link_roots(self) -> dict[str, str]:
        if self._root_view is None:
            from daecore.server.reads.links import project_roots

            self._root_view = project_roots(self.reader, self.policy)
        return self._root_view

    def name_read(self, filters, *, grouped=False):
        from daecore.memory.name_files import NameFileRead

        if filters.named_file is None and not grouped:
            return None
        if self._name_read is None:
            if self.sources.selection.state == 'unresolved':
                raise PageError('file_checks_unavailable', 'Choose a workspace whose file names can be checked.')
            from daecore.workspace.registry import load_registry_cached

            registry = self.policy['project_registry'] if 'project_registry' in self.policy else load_registry_cached()
            self._name_read = NameFileRead(
                self.reader, workspaces=self.sources.selection.workspace_ids, roots=self.link_roots(),
                enabled_roots=(entry.root_path for entry in registry.workspaces if not entry.disabled),
                consent=self.policy['consent'], state=filters.state, round=self.name_round,
            )
            if filters.named_file is not None:
                self._name_read.select(filters.named_file, filters.named_file_match)
        return self._name_read

    def flagged_names(self):
        """The memories a missing code name flags, read once per snapshot and reused while unchanged."""
        from daecore.memory.name_support import current_name_support, flagged_queue

        if self._flagged is None:
            view = current_name_support(self.reader) if self.reader is not None else None
            self._flagged = flagged_queue(view)
            if not self._flagged.complete:
                self.degradations.append('code_references_incomplete')
        return self._flagged

    def name_metadata(self):
        """The code name check facts this reply states: the file filter's oldest evidence date and the memories it
        could not count, and, once for a file filter or the flagged condition alike, when the check behind them was
        published."""
        metadata = dict(self._name_read.metadata()) if self._name_read is not None and self._name_read.ready else {}
        if (metadata or self._flagged is not None) and self.name_round is not None:
            published = self.name_round.published_at()
            if published is not None:
                metadata['checks_published_at'] = format_time(datetime.fromtimestamp(published, UTC))
        return metadata or None

    def recheck(self, *, binding=None) -> None:
        from daecore.classifier.labels import current_contract

        if (binding is not None and binding != (self.contract, self._access)) or (
            current_contract() != self.contract or access_binding(self._policy_snapshot()) != self._access
        ) or (
            (self._memory_database is not None and file_probe.path_exists(self._memory_database.store_path)) != self._present
        ):
            raise PageError('cursor_stale', 'metadata or access changed; restart without a cursor')


def read_instant() -> str:
    """The read instant as the same fixed-precision key stored times compare through."""
    from daecore.memory.records.schema import format_time, utc_now

    return sortable_time(format_time(read_posture.content_time(utc_now)))
