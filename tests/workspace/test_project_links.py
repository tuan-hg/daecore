"""Project identity survives registration changes without becoming document access."""
from __future__ import annotations

import json
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore.cli.commands.add import cmd_add
from daecore.cli.commands.remove import cmd_remove
from daecore.config import load_config
from daecore.memory.forget import ForgetError, plan_forget, schedule_forget
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.workspace.identity import portable_remote
from daecore.workspace.project_links import ProjectDescriptor
from daecore.workspace.project_membership import read_projects
from daecore.workspace.registry import WorkspaceEntry, load_registry

pytestmark = pytest.mark.usefixtures('isolated_daecore_home')


@pytest.mark.parametrize(('remote', 'expected'), [
    ('git@git.example:owner/project.git', 'git.example/owner/project'),
    ('https://user:token@git.example/Owner/Project.git?key=private#name', 'git.example/owner/project'),
    ('https://EXAMPLE.org/team/Atlas.GIT', 'example.org/team/atlas'),
    ('https://example.org/team/Atlas.git.GIT', 'example.org/team/atlas.git'),
    ('ssh://user@git.example:2222/Owner/Project.git', 'git.example:2222/owner/project'),
    ('git://git.example/project', 'git.example/project'),
    ('C:/repo', None), (r'C:\repo', None), (r'\\host\share\repo', None),
    ('//host/share/repo', None), ('../repo', None), ('file:///C:/repo', None), ('file:repo', None),
])
def test_only_network_remotes_can_explain_a_project(remote, expected):
    assert portable_remote(remote) == expected
    descriptor = ProjectDescriptor.local(WorkspaceEntry('ws-abc', 'Atlas', '/root'), portable_remote(remote))
    assert descriptor.remote == expected


@pytest.mark.parametrize('name', ['C:/', 'C:\\', '/private/folder', '..', 'name\nsecond line'])
def test_a_display_name_never_discloses_a_root(name):
    descriptor = ProjectDescriptor.local(WorkspaceEntry('ws-abc', name, 'C:/'), None)
    assert descriptor.display_name == 'Unknown project'


@pytest.mark.parametrize('label', ['C:/private/root', 'C:private', r'\\server\share', 'one/two', '..', 'line\nbreak'])
def test_device_labels_cannot_carry_a_path(label, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr('platform.node', lambda: label)
    descriptor = ProjectDescriptor.local(WorkspaceEntry('ws-abc', 'Atlas', '/root'), None)
    assert descriptor.from_label == 'Device'
    with pytest.raises(ValueError, match='device label'):
        replace(descriptor, from_label=label)


def add(folder, *, yes=True, as_json=False):
    with operation_scope('daecore.cli.absorb', initiator=Initiator.CLI):
        return cmd_add(SimpleNamespace(path=str(folder), yes=yes, json=as_json))


def remove(workspace):
    with operation_scope('daecore.cli.unregister', initiator=Initiator.CLI):
        return cmd_remove(SimpleNamespace(workspace=workspace, yes=True, json=True))


@pytest.mark.parametrize('repair', [False, True], ids=['worker', 'reconciliation'])
def test_projection_refreshes_cached_support_after_add_links_a_folder(
    tmp_path, monkeypatch, index_and_store_write_authority, repair,
):
    import hashlib

    from daecore.documents.identity import document_id
    from daecore.documents.outline import outline_document
    from daecore.inference.model.registry import embed_model_fingerprint
    from daecore.memory.citation_upkeep import read_citation
    from daecore.memory.projection_convergence import converge_projection
    from daecore.memory.projection_outbox import OutboxDrainer
    from daecore.memory.records.citations import CitationInput
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.server.memory_projection import MemoryProjection
    from daecore.storage.index import connections, metadata, model_policy
    from daecore.storage.index.citation_reading import IndexCitationView
    from daecore.storage.index.document_writers import IndexedDocument, write_document
    from tests._helpers.document_targets import document_target
    from tests._helpers.operation_authority import offline_store_operation
    from tests._helpers.serving_index import publish_index

    folder = tmp_path / 'Atlas'
    folder.mkdir()
    assert add(folder) == 0
    old = load_registry().workspaces[0].workspace_id
    assert remove(old) == 0
    assert add(folder) == 0
    registry = load_registry()
    new = registry.workspaces[0].workspace_id
    path, text = 'guide.md', '# Guide\n\nUse a tagged release.'
    cited = document_id(old, path)
    target = document_target(cited, text, scope=old, path=path, entry=0)
    config = load_config()
    publish_index(config.index_path)
    with closing(connections.open_db(config.index_path)) as conn:
        metadata.set_meta(conn, 'embedder_fingerprint', embed_model_fingerprint(config.embedder_model))
        write_document(conn, IndexedDocument(workspace_id=new, source_path=path, corpus_state='live',
                       input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True)))
        conn.commit()
    vector = [0.25] * model_policy.infer_embed_dim(config.embedder_model)
    with closing(MemoryStore(config)) as store:
        def save(body):
            return store.remember(body, citations=[CitationInput(cited, target_quote='Use a tagged release.')],
                                  corpus_resolver=lambda _: target).record

        projection = MemoryProjection(config=lambda: config, model=lambda: SimpleNamespace(embed=lambda *_a, **_k: [vector]),
                                      store=lambda: store, handoff=SimpleNamespace(take=lambda *_a, **_k: None))
        with closing(store.database.projection_worker_database()) as worker:
            drainer = OutboxDrainer(worker, project=projection.project, project_links=projection.links,
                                    remove=projection.remove)
            existing = save('Use the release guide.')
            assert drainer.drain_once() == 1
            arriving = save('Read the guide before release.')
            monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
            monkeypatch.setattr('builtins.input', lambda: 'y')
            assert add(folder, yes=False) == 0
            assert {i.record_id: i.op for i in worker.pending_projection()} == {existing.id: 'links', arriving.id: 'upsert'}
            if repair:
                # Its index write finished before acknowledgement. Repair must also replay links-only work.
                projection.links(existing)
                with offline_store_operation(INTERNAL_OPERATION_TYPES['runtime-update']) as context:
                    converge_projection(config, store, fence=SimpleNamespace(operation_context=context),
                                        embed_fn=lambda texts: [vector for _ in texts])
            else:
                assert drainer.drain_once() == 2
            assert not worker.pending_projection()
        roots = store.database.project_view(registry).roots()
        with closing(connections.open_db_readonly(config.index_path)) as conn:
            view = IndexCitationView(conn, (new,), roots=roots)
            for record in (existing, arriving):
                entry, = record.citations
                live = read_citation(entry, view, store.get, lambda _: True, fresh=True)
                cached = read_citation(entry, view, store.get, lambda _: True)
                assert live.status == 'current'
                assert cached == live


def test_a_quoted_source_file_is_judged_in_the_folder_linked_to_its_project(
    tmp_path, monkeypatch, index_and_store_write_authority,
):
    """A project added again, or arriving from another computer, has a new id. Once linked, its folder judges the old
    quotes."""
    from daecore.documents.identity import document_id
    from daecore.memory.citation_upkeep import read_citation
    from daecore.memory.records.citations import CitationInput
    from daecore.storage.index import connections
    from daecore.storage.index.citation_reading import IndexCitationView
    from tests._helpers.serving_index import publish_index

    folder, path, text = tmp_path / 'Atlas', 'src/client.py', 'MAX_RETRIES = 3\n'
    (folder / 'src').mkdir(parents=True)
    (folder / path).write_text(text, encoding='utf-8')
    assert add(folder) == 0
    old = load_registry().workspaces[0].workspace_id
    assert remove(old) == 0
    assert add(folder) == 0
    quoted = {'id': document_id(old, path), 'content': '', 'scope': old, 'path': path, 'outline': None,
              'input_digest': '', 'source_text': text}
    config = load_config()
    publish_index(config.index_path)
    with closing(MemoryStore(config)) as store:
        (entry,) = store.remember('The client retries three times.', corpus_resolver=lambda _: quoted, citations=[
            CitationInput(None, target_path=path, target_quote='MAX_RETRIES = 3')]).record.citations

        def status():
            roots = store.database.project_view(load_registry()).roots()
            with closing(connections.open_db_readonly(config.index_path)) as conn:
                return read_citation(entry, IndexCitationView(conn, None, roots=roots), store.get, lambda _: True).status

        assert status() == 'unresolved'
        monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
        monkeypatch.setattr('builtins.input', lambda: 'y')
        assert add(folder, yes=False) == 0
        assert status() == 'current'
        (folder / path).write_text('MAX_RETRIES = 30\n', encoding='utf-8')
        assert status() == 'changed'


def test_readding_a_project_keeps_each_original_and_asks_again_after_a_decline(tmp_path, monkeypatch, capsys):
    folder = tmp_path / 'Atlas'
    folder.mkdir()
    assert add(folder) == 0
    first = load_registry().workspaces[0].workspace_id
    with closing(MemoryStore(load_config())) as store:
        a = store.remember('Keep the first project decision.', author=MemoryAuthor(workspace_id=first)).record
    assert remove(first) == 0
    assert read_projects(load_registry()).label(first) == 'Atlas (removed)'
    capsys.readouterr()
    assert add(folder, as_json=True) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['project_links'] == [{'project': 'Atlas (removed)', 'reason': 'same name', 'linked': False}]
    second = load_registry().workspaces[0].workspace_id
    assert second != first
    with closing(MemoryStore(load_config())) as store:
        b = store.remember('Keep the second project decision.', author=MemoryAuthor(workspace_id=second)).record
        store.remember(a.content, author=MemoryAuthor(workspace_id=second))
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda: 'n')
    assert add(folder, yes=False) == 0
    assert '[y/N]' in capsys.readouterr().out
    assert read_projects(load_registry()).scope(first) == first
    before = plan_forget(load_config(), workspace='Atlas')
    assert before.shared_origin_count == 1
    monkeypatch.setattr('builtins.input', lambda: 'y')
    assert add(folder, yes=False) == 0
    assert read_projects(load_registry()).label(first) == 'Atlas'
    after = plan_forget(load_config(), workspace='Atlas')
    assert set(after.record_ids) == {a.id, b.id}
    assert after.shared_origin_count == 0
    with pytest.raises(ForgetError, match='project links changed'):
        schedule_forget(load_config(), before)
    assert plan_forget(load_config(), workspace=first).record_ids == (a.id,)
    assert remove(second) == 0
    assert add(folder, yes=False) == 0
    third = load_registry().workspaces[0].workspace_id
    assert set(read_projects(load_registry()).originals(third)) == {first, second, third}
    from daecore.workspace.availability import cancel_removal, request_removal

    with operation_scope('daecore.cli.unregister', initiator=Initiator.CLI):
        pending = request_removal(load_registry().get(third))
        assert not read_projects(load_registry()).accessible(first)
        assert cancel_removal(pending)
    assert set(read_projects(load_registry()).originals(third)) == {first, second, third}
    assert remove(third) == 0
    view = read_projects(load_registry())
    assert view.scope(first) == first and view.scope(second) == second
    assert view.descriptors[first].linked_id is None and view.descriptors[second].linked_id is None


def test_a_project_link_cannot_change_corpus_selection(tmp_path):
    from daecore.server.scoping import resolve_workspace_selection
    from daecore.workspace.config_transaction import refresh_registered
    from daecore.workspace.project_membership import local_descriptor

    folder = tmp_path / 'Atlas'
    folder.mkdir()
    assert add(folder) == 0
    first = load_registry().workspaces[0].workspace_id
    assert remove(first) == 0
    assert add(folder) == 0
    registry = load_registry()
    entry = registry.workspaces[0]
    view = read_projects(registry)
    refresh_registered(entry, local_descriptor(entry), view.offers(entry, None))
    selected = resolve_workspace_selection('all', cwd=None)
    assert selected.workspace_ids == (entry.workspace_id,)
    assert first in read_projects(registry).originals(entry.workspace_id)


@pytest.mark.parametrize('operation', ['add', 'remove', 'expiry'])
@pytest.mark.parametrize('point', ['workspace-before-registry', 'workspace-registry-committed',
                                   'workspace-before-descriptor', 'workspace-descriptor-committed'])
def test_recovery_keeps_the_descriptor_with_the_membership(tmp_path, operation, point):
    import os
    import subprocess
    from pathlib import Path

    from daecore.testing.crashpoints import CRASH_EXIT_CODE
    from daecore.testing.launch import activate
    from daecore.workspace.config_transaction import config_transaction_path
    from daecore.workspace.recovery import recover_workspace_configuration

    folder = tmp_path / 'Atlas'
    folder.mkdir()
    if operation == 'add':
        args = ('add', str(folder), '--yes', '--json')
    else:
        assert add(folder) == 0
        original = load_registry().workspaces[0].workspace_id
        if operation == 'expiry':
            folder.rename(tmp_path / 'moved')
            args = ('expiry',)
        else:
            args = ('remove', original, '--yes', '--json')
    repo = Path(__file__).resolve().parents[2]
    with activate(tmp_path) as admission:
        child = subprocess.run([sys.executable, '-m', 'tests.workspace.project_membership_drill', *args],
                               env={**os.environ, **admission, 'PYTHONPATH': os.pathsep.join((os.environ.get('PYTHONPATH', str(repo / 'src')), str(repo))),
                                    'DAECORE_CRASHPOINT': f'drill:{point}'},
                               cwd=repo, capture_output=True, timeout=40)
    assert child.returncode == CRASH_EXIT_CODE, (child.stdout, child.stderr)
    assert config_transaction_path().is_file()
    for _ in range(2):
        recover_workspace_configuration()
        registry = load_registry()
        view = read_projects(registry)
        if operation == 'add':
            key = registry.workspaces[0].workspace_id
            assert view.descriptors[key].display_name == 'Atlas'
        else:
            assert registry.get(original) is None
            assert view.label(original) == 'Atlas (removed)'
        assert not config_transaction_path().exists()


@pytest.mark.usefixtures('offline_restore_transport')
def test_checkpoint_before_removal_restores_the_project_for_a_new_registration(tmp_path, monkeypatch):
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.paths import home
    from daecore.security.key_material import resolve_master

    folder = tmp_path / 'Atlas'
    folder.mkdir()
    assert add(folder) == 0
    first = load_registry().workspaces[0].workspace_id
    master = resolve_master(config=load_config(), home=home())
    engine = CanonicalCheckpointEngine(home(), master.key)
    checkpoint = tmp_path / 'checkpoint'
    engine.create_explicit(checkpoint)
    assert remove(first) == 0
    assert add(folder) == 0
    second = load_registry().workspaces[0].workspace_id
    assert remove(second) == 0
    engine.restore_explicit(load_config(), engine.plan_explicit_restore(checkpoint))
    retained = read_projects(load_registry())
    assert first in retained.descriptors
    assert second not in retained.descriptors
    assert retained.label(first) == 'Atlas (removed)'
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda: 'y')
    assert add(folder, yes=False) == 0
    third = load_registry().workspaces[0].workspace_id
    assert read_projects(load_registry()).originals(third) == (third, first)


@pytest.mark.usefixtures('offline_restore_transport')
def test_restore_offers_a_project_registered_since_the_checkpoint(tmp_path, monkeypatch, model_free_release):
    import subprocess

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.paths import home
    from daecore.security.key_material import resolve_master
    from daecore.workspace.config_transaction import refresh_registered

    other = tmp_path / 'Guide'
    other.mkdir()
    assert add(other) == 0
    original = load_registry().workspaces[0]
    assert remove(original.workspace_id) == 0
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda: 'y')
    assert add(other, yes=False) == 0
    unchanged = read_projects(load_registry()).links
    assert original.workspace_id in unchanged

    def register(name, remote):
        folder = tmp_path / name
        folder.mkdir()
        for args in [('init', '-q'), ('remote', 'add', 'origin', remote)]:
            subprocess.run(['git', '-C', str(folder), *args], check=True, capture_output=True)
        assert add(folder) == 0
        return next(e for e in load_registry().workspaces if e.display_name == name)

    remote = 'https://example.org/team/Atlas.GIT'
    old = register('Old checkout', remote)
    assert remove(old.workspace_id) == 0
    master = resolve_master(config=load_config(), home=home())
    engine = CanonicalCheckpointEngine(home(), master.key)
    checkpoint = tmp_path / 'checkpoint'
    engine.create_explicit(checkpoint)
    new = register('New checkout', remote)
    private = register('Local checkout', 'example.org/team/atlas')

    engine.restore_explicit(load_config(), engine.plan_explicit_restore(checkpoint))
    registry = load_registry()
    view = read_projects(registry)
    assert view.descriptors[new.workspace_id].remote == 'example.org/team/atlas'
    assert view.descriptors[private.workspace_id].remote is None
    assert view.links == unchanged
    target = view.descriptors[new.workspace_id]
    offers = view.offers(new, target.remote)
    assert offers == [(old.workspace_id, 'Old checkout (removed)', 'same Git remote')]
    refresh_registered(new, target, offers)
    assert read_projects(registry).links == {**unchanged, old.workspace_id: new.workspace_id}


def test_add_refreshes_the_portable_remote_and_only_offers_a_matching_project(tmp_path, capsys):
    import subprocess

    folder = tmp_path / 'Atlas'
    folder.mkdir()

    def git(*args):
        subprocess.run(['git', '-C', str(folder), *args], check=True, capture_output=True)

    git('init', '-q')
    git('remote', 'add', 'origin', 'https://user@old.example/owner/repo.git')
    assert add(folder) == 0
    key = load_registry().workspaces[0].workspace_id
    assert read_projects(load_registry()).descriptors[key].remote == 'old.example/owner/repo'
    git('remote', 'set-url', 'origin', 'git@new.example:owner/repo.git')
    assert add(folder) == 0
    refreshed = read_projects(load_registry())
    assert refreshed.descriptors[key].remote == 'new.example/owner/repo'
    assert add(folder) == 0
    assert read_projects(load_registry()).version == refreshed.version
    assert remove(key) == 0
    renamed = tmp_path / 'Different'
    folder.rename(renamed)
    folder = renamed
    capsys.readouterr()
    assert add(renamed, as_json=True) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['project_links'] == [{'project': 'Atlas (removed)', 'reason': 'same Git remote', 'linked': False}]
    # A preview's only word about the link is its row, so captured output keeps it.
    with operation_scope('daecore.cli.absorb', initiator=Initiator.CLI):
        assert cmd_add(SimpleNamespace(path=str(renamed), yes=False, dry_run=True)) == 0
    assert 'Atlas (removed) can link to Different — same Git remote' in capsys.readouterr().out


def test_names_match_across_case_only_for_one_registered_folder():
    from daecore.workspace.project_links import ProjectView
    from daecore.workspace.registry import Registry

    first = WorkspaceEntry('ws-first', 'Atlas', '/first')
    target = WorkspaceEntry('ws-new', 'ATLAS', '/second')
    other = WorkspaceEntry('ws-other', 'atlas', '/third')
    descriptor = ProjectDescriptor.local(first, None)
    one = ProjectView(Registry((target,)), (descriptor,))
    assert one.offers(target, None) == [(first.workspace_id, 'Atlas (removed)', 'same name')]
    several = ProjectView(Registry((other, target)), (descriptor,))
    assert several.offers(target, None) == []


def test_a_missing_target_or_linked_original_cannot_be_used_as_a_destination(tmp_path):
    from dataclasses import replace

    from daecore.workspace.config_transaction import refresh_registered
    from daecore.workspace.project_membership import local_descriptor

    folder = tmp_path / 'Atlas'
    folder.mkdir()
    assert add(folder) == 0
    first = load_registry().workspaces[0]
    descriptor = local_descriptor(first)
    with pytest.raises(ValueError, match='invalid project link'):
        replace(descriptor, linked_id=first.workspace_id)
    assert remove(first.workspace_id) == 0
    assert add(folder) == 0
    registry = load_registry()
    current = registry.workspaces[0]
    new = local_descriptor(current)
    offered = read_projects(registry).offers(current, new.remote)
    refresh_registered(current, new, offered)
    with pytest.raises(ValueError, match='registered folder changed'):
        refresh_registered(first, descriptor, offered)
    assert read_projects(registry).links == {first.workspace_id: current.workspace_id}


def test_registration_retries_an_id_still_owned_by_a_removed_project(tmp_path, monkeypatch):
    from daecore.workspace import identity

    entropy = iter([bytes(16), bytes(16), bytes([1]) * 16])
    monkeypatch.setattr(identity, 'secrets', SimpleNamespace(token_bytes=lambda size: next(entropy)))
    folder = tmp_path / 'Atlas'
    folder.mkdir()
    assert add(folder) == 0
    original = load_registry().workspaces[0].workspace_id
    assert remove(original) == 0
    assert add(folder) == 0
    current = load_registry().workspaces[0].workspace_id
    assert current != original
    assert read_projects(load_registry()).label(original) == 'Atlas (removed)'


def test_retained_projects_have_qualified_labels_when_their_names_and_devices_match():
    from daecore.workspace.identity import qualified_name
    from daecore.workspace.project_links import ProjectView
    from daecore.workspace.registry import Registry

    originals = tuple(ProjectDescriptor(key, 'Atlas', None, 'Old device', 'a' * 32, None, False)
                      for key in ('ws-first', 'ws-second'))
    view = ProjectView(Registry(), originals)
    for project in originals:
        assert view.label(project.original_id) == qualified_name('Atlas (from Old device)', project.original_id)
    assert view.label('ws-lost') == 'Unknown project'
