"""Project links share the approved memory publication and may be accepted on a later visit."""
from contextlib import closing

import pytest

from daecore.config import load_config
from daecore.memory.store import MemoryStore
from daecore.transfer.completion import result_path
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
from tests._helpers.workspace_registry import register_workspace
from tests.transfer._project_fixture import seed_linkable_project


def test_project_prompts_distinguish_same_named_originals_and_default_to_no():
    import io

    from daecore.cli.commands.memory.transfer import FileScreen
    from daecore.workspace.identity import qualified_name
    from daecore.workspace.project_links import PortableProject, ProjectView
    from daecore.workspace.registry import Registry

    destination = WorkspaceEntry('ws-destination', 'Atlas', '/local')
    view = ProjectView(Registry((destination,)))
    incoming = tuple(PortableProject(key, 'Atlas', None, 'Laptop') for key in ('ws-first', 'ws-second'))
    offers = view.plan_import(incoming, 'a' * 32).offers
    stream = io.StringIO()
    with FileScreen(stream=stream) as screen:
        assert [screen.approve_link(offer, input_fn=lambda: '') for offer in offers] == [False, False]
    for original in incoming:
        label = qualified_name('Atlas (from Laptop)', original.original_id)
        assert f'Link {label} to Atlas here (same name)? [y/N]' in stream.getvalue()


def file_and_holders(homes, *, holders=1):
    homes.seed_source(owned=0, imported=False)
    homes.prepare_destination()
    added, kept = seed_linkable_project(homes, holders=holders)
    exported, code = homes.export()
    assert exported.ok, exported.detail
    return exported, code, added, kept


def test_declined_project_is_offered_on_replay_without_republishing_memories(homes, monkeypatch):
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    exported, code, added, kept = file_and_holders(homes)
    unrelated = homes.seed_destination_record('An unrelated search update is waiting.')
    order = []

    def main(preview):
        order.append(('main', preview.new_records))
        return True

    def offer(project):
        order.append(('link', project.original_id))
        return len(order) > 2

    first = homes.import_file(exported.path, code, approve=main, approve_link=offer)
    assert first.ok, first.detail
    path = result_path(homes.destination, exported.export_id)
    receipt = path.read_bytes(), path.stat().st_mtime_ns
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        before = store.subject_events_for_record(added)
        queued = {item.record_id: item for item in store.database.pending_projection()}
        assert unrelated in queued
        source = store.database.project_view(load_registry()).descriptors['ws-original']
        assert source.first_export_id == exported.export_id and source.linked_id is None and not source.minted_here
    monkeypatch.setattr(CanonicalCheckpointEngine, 'ensure_pre_mutation', lambda *_a, **_k: pytest.fail('link-only replay took a checkpoint'))
    second = homes.import_file(exported.path, code, approve=main, approve_link=offer)
    assert second.ok, second.detail
    assert order == [('main', 1), ('link', 'ws-original'), ('main', 0), ('link', 'ws-original')]
    assert second.counts['records'] == 0 and (path.read_bytes(), path.stat().st_mtime_ns) == receipt
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.subject_events_for_record(added) == before
        view = store.database.project_view(load_registry())
        assert view.scope('ws-original') == view.scope('ws-previous') == 'ws-destination'
        pending = {item.record_id: item for item in store.database.pending_projection()}
        assert pending[unrelated] == queued[unrelated]
        assert all(pending[key].seq > queued[key].seq and pending[key].op == 'upsert' for key in kept)
    quiet = homes.import_file(exported.path, code, approve=lambda _: pytest.fail('no outstanding offer'))
    assert quiet.ok and quiet.detail == 'Nothing new to add'


def test_a_new_competitor_requires_fresh_approval_even_if_the_chosen_folder_still_exists(homes, tmp_path):
    from daecore.memory.records.authorship import MemoryAuthor
    from daecore.workspace.project_links import ProjectDescriptor
    from daecore.workspace.registry import Registry
    from tests.transfer._harness import canonical_mutation

    homes.seed_source(owned=0, imported=False)
    homes.prepare_destination()
    seed_linkable_project(homes)
    with homes.as_source(), canonical_mutation(), closing(MemoryStore(load_config())) as store:
        other = WorkspaceEntry('ws-second', 'Other', str(homes.workspace))
        store.update_project(load_registry() or Registry(), ProjectDescriptor.local(other, None), removed=True)
        store.remember('A memory from the other project.', author=MemoryAuthor(workspace_id=other.workspace_id))

    def register(key, name):
        root = tmp_path / key
        root.mkdir()
        register_workspace(WorkspaceEntry(key, name, str(root)))
        sync_authority_with_registry({e.workspace_id: docs_source_stanza(e.workspace_id) for e in load_registry().workspaces})

    with homes.as_destination():
        register('ws-firstother', 'Other')
    exported, code = homes.export()
    assert exported.ok, exported.detail
    previews = []
    offers = []

    def approve(preview):
        previews.append(tuple(o.original_id for o in preview.project_offers))
        return True

    def choose(offer):
        offers.append(offer.targets[0].workspace_id)
        if len(offers) == 1:
            register('ws-secondother', 'Other')
        return offer.original_id == 'ws-original'

    outcome = homes.import_file(exported.path, code, approve=approve, approve_link=choose)
    assert outcome.ok, outcome.detail
    assert previews == [('ws-original', 'ws-second'), ('ws-original',)]
    assert offers == ['ws-destination', 'ws-firstother', 'ws-destination']
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        view = store.database.project_view(load_registry())
        assert view.descriptors['ws-original'].linked_id == 'ws-destination'
        assert view.descriptors['ws-second'].linked_id is None


@pytest.mark.parametrize(('damage', 'reason'), [('scope', 'citation judgements'), ('descriptor', 'project links')])
def test_fresh_verifier_reads_the_saved_project_and_the_kept_citation(homes, damage, reason):
    import json

    from daecore.retrieval.rebuild import rebuild_index
    from daecore.security.key_material import derive_memory_key
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.connections import open_db
    from daecore.transfer.contracts import PUBLICATION_OPERATION_TYPE, TransferError
    from daecore.transfer.verification import verify_in_fresh_process
    from tests._helpers.operation_authority import offline_store_operation

    exported, code, _, (holder,) = file_and_holders(homes)
    with homes.receiving() as config, offline_store_operation(PUBLICATION_OPERATION_TYPE):
        rebuild_index(config, load_registry(), cold=True, persist_workspace_availability=False)
    outcome = homes.import_file(exported.path, code, approve_link=lambda _: True)
    assert outcome.ok, outcome.detail
    proof = json.loads(outcome.path.read_bytes())['publication_identity']
    with homes.as_destination():
        if damage == 'scope':
            with closing(open_db(load_config().index_path)) as conn:
                assert conn.execute("UPDATE citation_statuses SET scope='ws-original' WHERE memory_id=?", (holder,)).rowcount == 1
                conn.commit()
        else:
            key = derive_memory_key(homes.destination_master())
            with closing(open_encrypted_db(homes.destination / 'projects/default/store.enc', key)) as conn:
                assert conn.execute("UPDATE workspace_aliases SET display_name='Different' WHERE original_id='ws-original'").rowcount == 1
                conn.commit()
        with pytest.raises(TransferError, match=reason):
            verify_in_fresh_process(homes.destination, expected=proof, projects=('ws-original',), scopes=('ws-original',))


def test_small_file_budgets_for_each_existing_citation_before_approval(homes, monkeypatch):
    from daecore.transfer import capacity

    exported, code, _, kept = file_and_holders(homes, holders=96)
    measured = []
    phases = capacity.import_space_phases

    def measure(*args, **kwargs):
        result = phases(*args, **kwargs)
        if kwargs.get('citation_bytes'):
            baseline = phases(*args, **dict(kwargs, citation_bytes=0))
            measured.append((kwargs['citation_bytes'], result[3][1][1] - baseline[3][1][1],
                             result[3][0][1] - baseline[3][0][1]))
        return result

    monkeypatch.setattr(capacity, 'import_space_phases', measure)
    outcome = homes.import_file(exported.path, code, approve=lambda _: False)
    assert outcome.refusal_code == 'declined'
    [(edge_bytes, index_growth, journal_growth)] = measured
    assert edge_bytes >= 4096 * len(kept) > exported.total_bytes
    assert index_growth >= edge_bytes and journal_growth >= 2 * edge_bytes
