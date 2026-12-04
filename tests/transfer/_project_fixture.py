"""Two devices with matching project names and an existing citation of the original scope."""
from contextlib import closing

from daecore.config import load_config
from daecore.documents.identity import document_id
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citations import CitationInput
from daecore.memory.store import MemoryStore
from daecore.workspace.project_links import ProjectDescriptor
from daecore.workspace.registry import Registry, WorkspaceEntry, load_registry
from tests._helpers.document_targets import document_target
from tests.transfer._harness import canonical_mutation


def seed_linkable_project(homes, *, holders=1):
    old = 'ws-original'
    with homes.as_source(), canonical_mutation(), closing(MemoryStore(load_config())) as store:
        removed = WorkspaceEntry(old, 'Destination', str(homes.workspace))
        store.update_project(load_registry() or Registry(), ProjectDescriptor.local(removed, None), removed=True)
        added = store.remember('Only the exporting device has this exact wording.',
                               author=MemoryAuthor(workspace_id=old)).record
    with homes.as_destination(), canonical_mutation(), closing(MemoryStore(load_config())) as store:
        registry = load_registry()
        local = registry.get('ws-destination')
        descriptor = ProjectDescriptor.local(local, None)
        store.update_project(registry, descriptor)
        previous = WorkspaceEntry('ws-previous', local.display_name, local.root_path)
        store.update_project(registry, ProjectDescriptor.local(previous, None), removed=True)
        store.update_project(registry, descriptor, accepted=store.database.project_view(registry).offers(local, None))
        path = 'docs/guide.md'
        doc = document_id(old, path)
        target = document_target(doc, (homes.workspace / path).read_text(encoding='utf-8'), scope=old, path=path, entry=0)
        kept = [store.remember(f'Keep guide citation {i}.', author=MemoryAuthor(workspace_id='ws-previous'),
                               citations=[CitationInput(doc, target_quote='corpus document.')],
                               corpus_resolver=lambda _: target).record.id for i in range(holders)]
    return added.id, kept
