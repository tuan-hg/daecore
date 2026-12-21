"""Scope and snapshot handling for exact evidence reads."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

from daecore.evidence_identity import EvidenceKind
from daecore.server.lifecycle import get_context
from daecore.server.scoping import load_registry_or_none, require_registry


class InspectionUnavailable(RuntimeError):
    """The requested inspection snapshot cannot currently be served."""


def workspace_root(config, workspace_id: str | None) -> str | None:
    """Root metadata can enrich a previously authorized passage, never authorize it."""
    if not getattr(config, 'is_global', False):
        return _local_root(config, workspace_id)
    if not workspace_id:
        return None
    registry = load_registry_or_none()
    workspace = registry.get(workspace_id) if registry is not None else None
    if workspace is None or workspace.disabled:
        return None
    return workspace.root_path if workspace.availability == 'available' else None


def _local_root(config, workspace_id):
    registered = getattr(config, 'workspace_id', None) or None
    if registered != (workspace_id or None):
        return None
    root = getattr(config, 'repo_root', None)
    return str(root) if root is not None else None


def _visible_passages(config) -> tuple[str, tuple]:
    """Current source passages accessible by either full or shortened id."""
    current = 'SELECT id FROM chunks WHERE memory_id IS NULL AND invalid_at IS NULL'
    if not getattr(config, 'is_global', False):
        return current, ()
    registry = require_registry()
    enabled = sorted(entry.workspace_id for entry in registry.workspaces if not entry.disabled)
    if not enabled:
        return current + ' AND 0', ()
    return current + f" AND workspace_id IN ({','.join('?' * len(enabled))})", tuple(enabled)


def _inspection_document_scope(conn, config, *, projects=None):
    """Exact-handle reads share one admitted document population."""
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import consented_source_ids

    roots = {}
    if getattr(config, 'is_global', False):
        from daecore.workspace.project_links import ProjectView

        projects = projects if projects is not None else ProjectView(require_registry())
        enabled = [entry.workspace_id for entry in projects.registered.values() if not entry.disabled]
        roots = projects.roots()
    else:
        enabled = [str(row[0]) for row in conn.execute("SELECT DISTINCT workspace_id FROM documents WHERE origin='corpus'")]
    return enabled, roots, tuple(consented_source_ids(consent_state()))


def _visible_documents(conn, config) -> tuple[str, tuple]:
    """Exact document handles follow passage access and imported-source consent."""
    from daecore.storage.index.link_view import IndexLinkView

    enabled, roots, imports = _inspection_document_scope(conn, config)
    return IndexLinkView(conn, enabled, roots=roots, imports=imports).document_selection()


@dataclass(slots=True)
class _InspectionReaders:
    """The read-only boundaries one inspection opened for its evidence kind."""

    store: Any = None
    index: Any = None
    support_index: Any = None
    project_names: dict[str, str] | None = None

    def citations(self, reader):
        from daecore.storage.index.citation_reading import IndexCitationView

        registry = load_registry_or_none()
        if registry is None:
            return None
        projects = reader.project_view(registry)
        self.project_names = projects.labels
        if self.support_index is not None:
            enabled, roots, imports = _inspection_document_scope(self.support_index, get_context().config(), projects=projects)
            return IndexCitationView(self.support_index, (*enabled, *imports), roots=roots)
        return None


def _memory_readers(readers: ExitStack) -> _InspectionReaders:
    """A missing support index must not block a canonical memory read."""
    opened = _InspectionReaders(store=readers.enter_context(get_context().inspection_store()))
    try:
        from daecore.server.reads.links import optional_support_index

        opened.support_index = readers.enter_context(optional_support_index())
    except Exception:  # noqa: BLE001 -- exact memory remains readable without source judgments
        opened.support_index = None
    return opened


def _source_readers(kind: EvidenceKind, readers: ExitStack) -> _InspectionReaders:
    """Use the published generation only. Constructing a searcher could start a rebuild."""
    index = readers.enter_context(get_context().inspection_index())
    if index is None and kind is EvidenceKind.DOCUMENT:
        raise InspectionUnavailable('no serving document index is available; retry when indexing is ready')
    opened = _InspectionReaders(index=index)
    if kind is EvidenceKind.CORPUS:
        # Corpus labels share the canonical store. An unavailable label
        # store leaves these display fields unknown; the passage still reads.
        from daecore.classifier.labels import current_contract

        if current_contract() is not None:
            try:
                opened.store = readers.enter_context(get_context().inspection_store())
            except Exception:  # noqa: BLE001 -- optional display enrichment
                opened.store = None
    return opened


def visible_evidence(kind: EvidenceKind, index) -> dict | None:
    """Per kind, what this request may name, so hidden evidence can be neither read nor ambiguous."""
    if kind is EvidenceKind.CORPUS:
        return {EvidenceKind.CORPUS: _visible_passages(get_context().config())}
    if kind is EvidenceKind.DOCUMENT:
        return {EvidenceKind.DOCUMENT: _visible_documents(index, get_context().config())}
    return None


def open_readers(kind: EvidenceKind, readers: ExitStack) -> _InspectionReaders:
    if kind in {EvidenceKind.MEMORY, EvidenceKind.IMPORTED}:
        return _memory_readers(readers)
    return _source_readers(kind, readers)
