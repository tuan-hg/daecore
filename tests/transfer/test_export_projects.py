"""Project attribution in the encrypted member stream and its import preview."""
import base64
import io
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.time_utils import utc_now
from daecore.transfer.contracts import TransferRefusal
from daecore.transfer.export_file import ExportCode
from daecore.transfer.export_payload import ExportManifest, write_export_payload
from daecore.transfer.members import member_project_ids
from daecore.workspace.project_links import PortableProject, ProjectDescriptor, ProjectView
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._helpers.records import make_record
from tests.transfer._job_inputs import manifest_for, writer_for


def snapshot(view, ids):
    return SimpleNamespace(**(vars(manifest_for([])) | dict(created_at=utc_now(), project_view=view, project_ids=ids)))


@pytest.mark.parametrize(('kind', 'member', 'expected'), [
    ('record', {'workspace_id': 'ws-atlas', 'content': 'ws-private', 'metadata': {}}, {'ws-atlas'}),
    ('record', {'metadata': {'corroboration_origins': ['ws-old'], 'note': 'ws-private'}}, {'ws-old'}),
    ('record', {'metadata': {}, 'citations': [{'target_binding': {'scope': 'ws-doc'}}]}, {'ws-doc'}),
    ('event', {'event_type': 'reinforced', 'metadata': {'assertion': {'workspace_id': 'ws-rt'}}}, {'ws-rt'}),
    ('event', {'event_type': 'annotated', 'metadata': {'assertion': {'workspace_id': 'ws-private'}}}, set()),
    ('event', {'event_type': 'citations_changed', 'metadata': {'added': [{'target_binding': {'scope': 'ws-doc'}}]}},
     {'ws-doc'}),
    ('correction', {'operation': {'assertion': {'workspace_id': 'ws-op'}}, 'participants': []}, {'ws-op'}),
    ('correction', {'operation': {'assertion': None}, 'participants': [
        {'preimage': {'provenance': {'corroboration_origins': ['ws-history']}}}]}, {'ws-history'}),
], ids=['primary', 'corroboration', 'citation', 'event-assertion', 'untyped', 'historical-citation', 'decision', 'preimage'])
def test_only_typed_member_fields_name_projects(kind, member, expected):
    assert member_project_ids(kind, member) == expected


def test_forwarding_preserves_the_original_descriptor_and_returning_home_makes_no_offer():
    local = WorkspaceEntry('ws-middle', 'Local checkout', '/private/path')
    origin = PortableProject('ws-old', 'Atlas', 'git.example/team/atlas', 'First device')
    linked = ProjectDescriptor(**vars(origin), first_export_id='b' * 32, linked_id=local.workspace_id, minted_here=False)
    view = ProjectView(Registry((local,)), [linked])
    manifest = ExportManifest.for_snapshot(snapshot(view, {origin.original_id, 'ws-lost'}), device_label='Middle device')
    assert ExportManifest.from_line(manifest.line()).projects == (
        PortableProject('ws-lost', 'Unknown project', None, 'Middle device'), origin)
    assert b'ws-middle' not in manifest.line() and b'private/path' not in manifest.line()
    home = ProjectView(Registry((WorkspaceEntry('ws-old', 'Renamed at home', '/current/root'),)))
    assert not home.plan_import(manifest.projects, 'a' * 32).offers
    assert not view.plan_import((origin,), 'a' * 32).offers


@pytest.mark.parametrize(('scopes', 'expected'), [
    (['ws-a'], 'ws-a'), (['ws-a', 'ws-a'], 'ws-a'), (['ws-a', 'ws-b'], None),
    (['ws-a', None], None), ([None, 'ws-a'], None), ([None], None), (['C:/private/root'], None),
], ids=['one', 'unanimous', 'different', 'unscoped-peer', 'unscoped-winner', 'global', 'local-path'])
def test_converted_attribution_requires_every_contributor(scopes, expected):
    from daecore.transfer.convert import NativeTarget, build_converted_record

    record = make_record('Use the checked-in configuration.')
    pieces = [record.to_dict() | {'id': 'imp_' + f'{n:064x}', 'workspace_id': key} for n, key in enumerate(scopes)]
    target = NativeTarget(target_id=record.id, kinds={'claude_code'}, first_seen=record.created_at,
                          last_seen=record.created_at, count=len(pieces), winner_id=pieces[0]['id'])
    converted = build_converted_record(target, winner=pieces[0], contributors=pieces)
    assert (converted['workspace_id'], converted['id'], converted['content']) == (expected, record.id, record.content)


def test_absorption_preserves_the_saved_project_and_omits_the_agent_project(homes):
    from contextlib import closing

    from daecore.config import load_config
    from daecore.memory.records.authorship import MemoryAuthor
    from daecore.memory.store import MemoryStore
    from daecore.transfer.members import decode_member

    homes.seed_source(imported=False, owned=0)
    (mirror_id,) = homes.add_claude_family()['imported_ids']
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        saved = store.remember(store.get(mirror_id).content, author=MemoryAuthor(workspace_id='ws-saved')).record
    manifest, lines = homes.capture_snapshot('a' * 32, utc_now())
    (record,) = [data for kind, data in map(decode_member, lines) if kind == 'record']
    assert (record['id'], record['workspace_id']) == (saved.id, 'ws-saved')
    assert [project.original_id for project in manifest.projects] == ['ws-saved']


def test_export_probes_each_referenced_root_once_across_all_members(homes, monkeypatch):
    from contextlib import closing

    from daecore.config import load_config
    from daecore.memory.records.authorship import MemoryAuthor
    from daecore.memory.store import MemoryStore

    homes.seed_source(imported=False)
    homes.add_claude_family()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        for i in range(5):
            store.remember(f'Project decision {i}', author=MemoryAuthor(workspace_id='ws-source'))
    probes, progress, previews = [], [], []

    def live_remote(root):
        probes.append(root)
        return 'git.example/current/remote'

    monkeypatch.setattr('daecore.workspace.identity.portable_root_remote', live_remote)
    result, _ = homes.export(approve=lambda p: previews.append(p) or True,
                             progress=lambda label, total: progress.append((label, total)))
    assert result.ok, result.detail
    assert len(probes) == 1
    assert [total for label, total in progress if label == 'Checking project folders'] == [(0, 1), (1, 1)]
    project, = previews[0].manifest.projects
    assert (project.original_id, project.remote) == ('ws-source', 'git.example/current/remote')


def test_snapshot_keeps_pinned_descriptors_but_reads_the_current_registered_git_remote(homes, tmp_path):
    import subprocess
    from contextlib import closing

    from daecore.config import load_config
    from daecore.memory.records.authorship import MemoryAuthor
    from daecore.memory.store import MemoryStore
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.transfer.snapshot import capture_source_snapshot
    from daecore.workspace.registry import load_registry

    homes.seed_source(imported=False)
    homes.add_claude_family()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        config = load_config()
        registry = load_registry()
        registered = registry.get('ws-source')
        removed = ProjectDescriptor.local(WorkspaceEntry('ws-old', 'Old name', '/removed'), 'code.example/old')
        store.update_project(registry, removed, removed=True)
        store.update_project(registry, ProjectDescriptor.local(registered, 'code.example/obsolete'))
        store.remember('Retain the project across removal.', author=MemoryAuthor(workspace_id=removed.original_id))
        master = bytes(resolve_master(config=config, home=homes.source).key)
        source = capture_source_snapshot(config, export_id='f' * 32, created_at=utc_now(),
                                         staging_path=tmp_path / 'staging.enc', transfer_key=derive_transfer_key(master),
                                         master_key=master)
        with closing(source.staging):
            store.update_project(registry, replace(removed, display_name='Later name'), removed=True)
            for args in [('init', '-q'), ('remote', 'add', 'origin', 'https://x:secret@code.example/Current.GIT?q=hide')]:
                subprocess.run(['git', '-C', registered.root_path, *args], check=True, capture_output=True)
            manifest = ExportManifest.for_snapshot(source, device_label='Exporting device')
            by_id = {p.original_id: p for p in manifest.projects}
            assert by_id['ws-old'].display_name == 'Old name'
            assert by_id['ws-source'].remote == 'code.example/current'
            assert b'secret' not in manifest.line() and b'q=hide' not in manifest.line()


@pytest.mark.parametrize('size', [1, 100, 1000])
def test_export_and_import_match_many_projects_with_one_probe_per_referenced_root(tmp_path, monkeypatch, size):
    def key(i):
        return 'ws-' + base64.b32encode(i.to_bytes(3, 'big')).decode().rstrip('=').lower()

    entries = [WorkspaceEntry(key(i), f'Project {i}', str(tmp_path / str(i))) for i in range(size + 1)]
    calls = []
    monkeypatch.setattr('daecore.workspace.identity.portable_root_remote', lambda root: calls.append(root) or None)
    view = ProjectView(Registry(tuple(entries)))
    manifest = ExportManifest.for_snapshot(snapshot(view, [entry.workspace_id for entry in entries[:-1]]),
                                           device_label='Device A')
    assert sorted(calls) == sorted(entry.root_path for entry in entries[:-1])
    destination = ProjectView(Registry(tuple(WorkspaceEntry(key(i + size + 1), e.display_name, e.root_path)
                                             for i, e in enumerate(entries[:-1]))))
    offers = destination.plan_import(ExportManifest.from_line(manifest.line()).projects, 'a' * 32).offers
    assert {o.original_id: tuple(t.workspace_id for t in o.targets) for o in offers} == {
        key(i): (key(i + size + 1),) for i in range(size)}
    assert len(calls) == size


def test_remote_matching_returns_every_clone_and_never_guesses_by_name():
    entries = [WorkspaceEntry('ws-a', 'One', '/a'), WorkspaceEntry('ws-b', 'Two', '/b'),
               WorkspaceEntry('ws-c', 'Elsewhere', '/c')]
    remote = 'code.example/team/atlas'
    view = ProjectView(Registry(tuple(entries)), [ProjectDescriptor.local(entry, remote) for entry in entries[:2]])
    from_file = PortableProject('ws-old', 'ELSEWHERE', remote, 'Old device')
    match, = view.plan_import([from_file], 'a' * 32).offers
    assert (match.reason, [t.workspace_id for t in match.targets]) == ('same Git remote', ['ws-a', 'ws-b'])
    by_name, = view.plan_import([replace(from_file, remote=None)], 'a' * 32).offers
    assert (by_name.reason, by_name.targets[0].workspace_id) == ('same name', 'ws-c')
    assert view.offers(entries[0], remote) == []
    retained = ProjectDescriptor(**vars(from_file), first_export_id='f' * 32, linked_id=None, minted_here=False)
    with_history = ProjectView(view.registry, [*view.descriptors.values(), retained])
    assert with_history.plan_import([replace(from_file, remote=None)], 'a' * 32).offers == (match,)
    assert with_history.offers(entries[1], remote) == [('ws-old', 'ELSEWHERE (from Old device)', 'same Git remote')]


def test_name_matching_requires_one_registered_candidate_and_a_known_name():
    view = ProjectView(Registry((
        WorkspaceEntry('ws-a', 'Atlas', '/a'), WorkspaceEntry('ws-b', 'ATLAS', '/b'),
        WorkspaceEntry('ws-c', 'Unknown project', '/c'),
    )))
    incoming = PortableProject('ws-old', 'atlas', None, 'First device')
    assert view.plan_import([incoming, replace(incoming, original_id='ws-lost', display_name='Unknown project')], 'a' * 32).offers == ()


def test_real_import_preview_names_both_clones_and_points_to_add(homes, tmp_path, monkeypatch):
    from contextlib import closing

    from daecore.cli.commands.memory.transfer import approve_import
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from daecore.workspace.registry import load_registry
    from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
    from tests._helpers.workspace_registry import register_workspace

    homes.seed_source(imported=False)
    homes.add_claude_family()
    homes.prepare_destination()
    remote = 'code.example/current/atlas'
    monkeypatch.setattr('daecore.workspace.identity.portable_root_remote', lambda root: remote)
    exported, code = homes.export()
    assert exported.ok, exported.detail
    with homes.as_destination():
        root = tmp_path / 'second'
        root.mkdir()
        register_workspace(WorkspaceEntry('ws-second', 'Second checkout', str(root)))
        registry = load_registry()
        sync_authority_with_registry({e.workspace_id: docs_source_stanza(e.workspace_id) for e in registry.workspaces})
        with closing(MemoryStore(load_config())) as store:
            for entry in registry.workspaces:
                store.update_project(registry, ProjectDescriptor.local(entry, remote))
    stream = io.StringIO()

    def decline(preview):
        offer, = preview.project_offers
        assert offer.original_id == 'ws-source'
        return approve_import(preview, stream=stream, input_fn=lambda: 'n').approved

    outcome = homes.import_file(exported.path, code, approve=decline)
    assert outcome.refusal_code == 'declined', outcome.detail
    assert 'destination, Second checkout share this Git remote' in stream.getvalue()
    assert '`daecore add FOLDER`' in stream.getvalue()


def test_a_project_manifest_too_large_to_receive_cannot_be_written():
    large = PortableProject('ws-large', '界' * 350_000, None, 'Device A')
    manifest = replace(manifest_for([]), projects=(large,))
    with pytest.raises(TransferRefusal) as refused:
        write_export_payload(writer_for(io.BytesIO(), ExportCode.generate()), manifest, [])
    assert refused.value.code == 'limit_exceeded'
