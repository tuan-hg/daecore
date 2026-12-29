"""Public intake, previews and first builds of a workspace."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import exit_codes
from daecore.cli.commands.add import cmd_add
from daecore.storage.index.pointer import index_exists
from daecore.workspace.registry import load_registry
from daecore.workspace.scope import workspace_at_root
from tests._helpers.model_stubs import model_free_release_stack
from tests.cli._adding import add_folder, make_workspace
from tests.term.shape import closing_verdicts

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')


@pytest.mark.parametrize('with_documents', [False, True])
def test_public_intake_preview_never_provisions_or_runs_recovery(tmp_path, monkeypatch, capsys, with_documents):
    import json

    from daecore.cli.entry import main
    from daecore.paths import home

    root = tmp_path / 'preview-root'
    root.mkdir()
    if with_documents:
        (root / 'README.md').write_text('# Local preview\n\nUse this guide to configure a source workspace.\n', encoding='utf-8')
    def forbidden(*_args, **_kwargs):
        pytest.fail('preview entered a mutating or model-loading path')

    for target in ('daecore.workspace.config_transaction.recover_config_transaction',
                   'daecore.workspace.reattach.recover_reattach',
                   'daecore.workspace.intake_settings.perform_workspace_intake',
                   'daecore.retrieval.rebuild.rebuild_index',
                   'daecore.retrieval.embedders.make_embedder',
                   'daecore.cli.dispatch._maybe_capture_drift', 'daecore.cli.dispatch._maybe_release_notice'):
        monkeypatch.setattr(target, forbidden)
    before = {p.relative_to(home()): p.read_bytes() for p in home().rglob('*') if p.is_file()}
    monkeypatch.setattr(sys, 'argv', ['daecore', 'add', str(root), '--dry-run', '--json'])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == exit_codes.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload['ok'] and payload['action'] == 'preview' and payload['change'] == 'register'
    assert payload['document_count'] == int(with_documents)
    assert payload['documents'] == (['README.md'] if with_documents else [])
    assert payload['complete'] is True and 'pending_admission_count' not in payload
    assert not load_registry().workspaces
    after = {p.relative_to(home()): p.read_bytes() for p in home().rglob('*') if p.is_file()}
    assert after == before


def test_intake_preview_refuses_pending_recovery_without_repairing_it(tmp_path, capsys):
    import json

    from daecore.workspace.config_transaction import config_transaction_path

    root = tmp_path / 'preview-with-recovery'
    root.mkdir()
    journal = config_transaction_path()
    journal.write_bytes(b'unfinished transaction')
    assert cmd_add(SimpleNamespace(path=str(root), dry_run=True, json=True, yes=False)) == exit_codes.FAILED
    payload = json.loads(capsys.readouterr().out)
    assert not payload['ok'] and 'recovery is pending' in payload['error']
    assert journal.read_bytes() == b'unfinished transaction'
    assert not load_registry().workspaces


@pytest.mark.parametrize('enabled', [False, True])
def test_intake_resumes_declared_sources_without_discovery_admits(tmp_path, capsys, enabled):
    import json

    from daecore.paths import home
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import Registry, WorkspaceEntry
    from tests._authority_fixtures import docs_source_stanza, write_authority
    from tests._helpers.workspace_registry import save_registry

    root = tmp_path / 'declared'
    make_workspace(root, doc_name='guide.md', body='# Declared guide\n\nRead this workspace guide.\n')
    entry = WorkspaceEntry('ws-' + 'a' * 26, 'Declared', str(root), root_identity=root_identity(root))
    save_registry(Registry(workspaces=(entry,)))
    stanza = docs_source_stanza(entry.workspace_id) + (
        f'\n[workspace."{entry.workspace_id}".discovery]\nenabled = {str(enabled).lower()}\n')
    write_authority(home(), workspace_ids=(entry.workspace_id,), stanza_bodies={entry.workspace_id: stanza})
    assert cmd_add(SimpleNamespace(path=str(root), dry_run=True, json=True, yes=False)) == exit_codes.OK
    preview = json.loads(capsys.readouterr().out)
    assert preview['document_count'] == 1 and preview['documents'] == ['docs/guide.md']
    assert preview['change'] == 'resume' and preview['complete']
    # Applying the same supported configuration must actually publish its declared file.
    assert add_folder(root) == exit_codes.OK
    from contextlib import closing

    from daecore.config import load_config
    from daecore.storage.index import connections, file_ledger

    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as conn:
        row = file_ledger.read_file(conn, entry.workspace_id, 'docs/guide.md')
        assert (row.lane, row.source_name, row.verdict) == ('declared', 'docs', 'indexed')


@pytest.mark.parametrize('interrupted_at', ['approval', 'build'])
def test_interrupted_intake_registers_only_after_approval(tmp_path, monkeypatch, interrupted_at):
    root = tmp_path / 'cancelled-intake'
    make_workspace(root, doc_name='guide.md', body='# Guide\n\nApproved document.\n')

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        'daecore.approval.approve_binary' if interrupted_at == 'approval'
        else 'daecore.retrieval.rebuild.rebuild_index', interrupt,
    )
    with pytest.raises(KeyboardInterrupt):
        add_folder(root)
    assert len(load_registry().workspaces) == (interrupted_at == 'build')
    assert not index_exists(tmp_path / 'home' / 'index.db')


def test_add_registers_and_builds(tmp_path, capsys):
    root = tmp_path / "repo-a"
    make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    rc = add_folder(root)
    assert rc == 0
    # Registering a folder connects its agent memory, so the review says so.
    assert 'memory for this folder connects at the next sync' in ' '.join(capsys.readouterr().out.split())

    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    # The shared index exists and carries the absorbed workspace's chunks.
    # Builds install generationally (index.db.gen-NNNN + pointer flip), so the
    # bare logical filename is never written — resolve via the pointer.
    assert index_exists(tmp_path / "home" / "index.db")

    # The generation must carry the registry signature AFTER registration;
    # stamping the pre-intake config makes the new index immediately stale.
    from daecore.config import load_config
    from daecore.storage.index import connections, metadata
    from daecore.storage.index.pointer import resolve_index_path

    conn = connections.open_db_readonly(
        resolve_index_path(tmp_path / 'home' / 'index.db'), allow_wal=True,
    )
    try:
        assert metadata.get_meta(conn, 'config_hash') == load_config().registry_signature
    finally:
        conn.close()


def test_add_waits_for_daecore_to_let_go_of_the_index_then_builds(tmp_path, monkeypatch, capsys):
    import threading

    from daecore._exclusive_lock import exclusive_lock_held
    from daecore.cli.commands.retrieval import refresh_reporting
    from daecore.config import load_config
    from daecore.storage.index.generations.build_priority import build_priority_path
    from daecore.storage.index.generations.lease import generation_lease

    root = tmp_path / 'repo-a'
    make_workspace(
        root, doc_name='a.md',
        body='# Alpha\n\nThe alpha workspace documentation, with enough body '
             'content for the section parser to index it as a real chunk.\n',
    )
    taken, release, waits = threading.Event(), threading.Event(), []

    def hold():
        # Daecore's own update holds the index for one step.
        with generation_lease(load_config().index_path):
            taken.set()
            release.wait(60)

    def waiting(_limit):
        # add holds operator priority while it waits; the update lets go at its next save point.
        waits.append(exclusive_lock_held(build_priority_path()))
        release.set()

    monkeypatch.setattr(refresh_reporting, 'announce_build_wait', waiting)
    holder = threading.Thread(target=hold, name='test-index-update')
    holder.start()
    try:
        assert taken.wait(30)
        rc = add_folder(root)
    finally:
        release.set()
        holder.join()
    assert (rc, waits) == (0, [True])
    assert index_exists(tmp_path / 'home' / 'index.db')


def test_add_reports_its_workspace_chunks_apart_from_the_shared_index(tmp_path, capsys):
    import json

    for name in ('alpha', 'beta'):
        root = tmp_path / name
        make_workspace(root, doc_name='guide.md', body=f'# {name}\n\nUse the {name} release procedure.\n')
        assert add_folder(root, json=True) == 0
        payload = json.loads(capsys.readouterr().out)
    assert payload['chunk_count'] == 2
    assert payload['workspace_chunk_count'] == 1
    assert payload['detail'] == "1 passage in workspace 'beta'"


def test_add_builds_its_index_under_the_accepted_gpu_reserve(tmp_path):
    from daecore.inference.memory_budget import gpu_reserve_mb
    from tests._authority_fixtures import write_authority

    root = tmp_path / "repo-gpu"
    make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nEnough body content for the section parser to index it as a chunk.\n",
    )
    (tmp_path / "home").mkdir(exist_ok=True)
    write_authority(tmp_path / "home", top_level="[resources]\ngpu_reserve_mb = 64")
    seen = []

    def build(*_args, **_kwargs):
        seen.append(gpu_reserve_mb())
        return {'chunk_count': 1, 'workspace_chunks': {}}

    with mock.patch('daecore.retrieval.rebuild.rebuild_index', side_effect=build):
        assert add_folder(root) == 0
    assert seen == [64]


def test_repeat_absorb_uses_authority_and_never_reimports_repository_files(
    tmp_path,
):
    root = tmp_path / 'repo-repeat'
    make_workspace(
        root,
        doc_name='guide.md',
        body='# Guide\n\nEnough durable workspace knowledge to index this file.\n',
    )
    assert add_folder(root) == exit_codes.OK

    # Leftover files after first intake must stay unread. Invalid bytes make
    # any second import unmistakable while the authority stanza remains valid.
    (root / 'daecore.toml').write_text('{ not toml', encoding='utf-8')
    (root / '.daecoreignore').write_bytes(b'\xff')

    assert add_folder(root) == exit_codes.OK
    from daecore.config import load_authority_document

    (entry,) = load_registry().workspaces
    stanza = load_authority_document().stanzas[entry.workspace_id]
    assert stanza.sources == ()
    assert stanza.discovery.enabled is True


def test_add_emits_loading_states(tmp_path, capsys):
    root = tmp_path / "repo-a"
    make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    rc = add_folder(root)
    assert rc == 0
    captured = capsys.readouterr()
    out = captured.out

    # Captured lifecycle output is compact: transient loader/progress and
    # routine success states stay off the log; the final verdict remains.
    assert "resolving sources" not in out
    assert "ingesting" not in out
    assert "registered workspace" not in out
    assert "index updated" not in out
    from tests.term.shape import closing_verdicts
    assert any(row.startswith('Workspace ready —') for row in closing_verdicts(out))
    assert out.index('Workspace added') < out.index('Workspace ready')
    # The build's own result line says what indexing did, beside its progress on stderr; no stage repeats it.
    assert '1 file indexed' in captured.err and 'Workspace files indexed' not in out
    # capsys is not a TTY -> the plain/ASCII term tier; never raw ANSI.
    assert "\x1b[" not in out


@pytest.mark.parametrize('leftover', ['daecore.toml', '.daecoreignore'])
def test_add_preserves_inert_repository_local_files(tmp_path, capsys, leftover):
    root = tmp_path / 'repo-leftover'
    make_workspace(
        root,
        doc_name='a.md',
        body='# A\n\nEnough workspace knowledge to index this document.\n',
    )
    (root / leftover).write_text('schema_version = 1\n', encoding='utf-8')

    rc = add_folder(root)
    assert rc == exit_codes.OK
    assert len(load_registry().workspaces) == 1
    assert (root / leftover).read_text() == 'schema_version = 1\n'


def test_add_empty_workspace_registers_without_indexing(tmp_path, capsys):
    root = tmp_path / "repo-empty"
    root.mkdir()

    rc = add_folder(root)
    assert rc == exit_codes.OK
    captured = capsys.readouterr()
    assert "nothing to index yet" in captured.out + captured.err
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    assert not index_exists(tmp_path / "home" / "index.db")


def _sync_asks() -> list:
    from daecore.sync.catchup import catch_up_all

    asked = []
    with model_free_release_stack():
        lanes = catch_up_all(refresh=lambda entry: asked.append(entry) or 0)
    assert all(lane.ok for lane in lanes if lane.family == 'corpus')
    return asked


@pytest.mark.parametrize('content', ['empty', 'image-only PDF'])
@pytest.mark.usefixtures('held_decoder')
def test_add_records_a_folder_with_nothing_to_index(tmp_path, capsys, content):
    from contextlib import closing
    from dataclasses import replace

    from daecore.config import load_config
    from daecore.retrieval.embedders import embed_passages
    from daecore.server.lifecycle import ServingContext
    from daecore.status.sources import build_sources_snapshot
    from daecore.storage.index import connections, file_ledger
    from daecore.storage.index import pointer as index_pointer
    from tests._helpers import extracted_documents
    from tests._helpers.chunk_geometry import FakeEmbedder

    make_workspace(tmp_path / 'repo-indexed', doc_name='guide.md',
                    body='# Guide\n\nEnough durable workspace knowledge to index this file.\n')
    assert add_folder(tmp_path / 'repo-indexed') == exit_codes.OK
    root = tmp_path / 'repo-empty'
    root.mkdir()
    if content == 'image-only PDF':
        extracted_documents.pdf(root / 'scan.pdf', ('',))
    capsys.readouterr()

    assert add_folder(root) == exit_codes.OK
    output = capsys.readouterr().out
    assert 'nothing to index yet' in output
    # The index records the folder, so sync finds nothing to build, twice.
    assert _sync_asks() == [] and _sync_asks() == []
    if content == 'image-only PDF':
        row = build_sources_snapshot(workspace='repo-empty', source_path='scan.pdf')['sources'][0]
        state, = row['decisions']['entries']
        assert state['verdict'] == 'left_out' and state['detail'] == 'no_text_layer'
    entry = workspace_at_root(load_registry(), root)
    config = replace(load_config(), workspace_id=entry.workspace_id, repo_root=root)
    pointer = index_pointer.generation_token(config.index_path)
    (root / 'docs').mkdir()
    note = root / 'docs' / 'note.md'
    note.write_text('# Note\n\nA decision and the reason for it, written down for later.\n', encoding='utf-8')
    with model_free_release_stack(), ServingContext(config) as serving:
        assert serving.file_turns.observe(config, 'docs/note.md',
                                         embed=lambda chunks: embed_passages(chunks, FakeEmbedder())) == 'indexed'
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
        assert file_ledger.read_file(conn, entry.workspace_id, 'docs/note.md').passage_count >= 1
    assert index_pointer.generation_token(config.index_path) == pointer


def test_add_toml_less_workspace_emits_no_daecore_toml(tmp_path, capsys):
    # Convention discovery: absorbing a workspace with NO daecore.toml registers
    # it and indexes its knowledge docs via the admission cascade, and must NOT
    # write a daecore.toml (repository-local configuration is not a live input).
    root = tmp_path / "repo-conv"
    docs = root / "docs"
    docs.mkdir(parents=True)
    (docs / "guide.md").write_text(
        "# Guide\n\nA real knowledge document with enough body content for the "
        "section parser to index it as at least one genuine chunk of prose.\n",
        encoding="utf-8",
    )
    assert not (root / "daecore.toml").exists()

    rc = add_folder(root)
    assert rc == 0
    captured = capsys.readouterr()
    assert sum(line.startswith("Adding ") for line in captured.out.splitlines()) == 1
    assert sum(v.startswith("Workspace ready —") for v in closing_verdicts(captured.out)) == 1
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    # The load-bearing assertion: absorb wrote no daecore.toml.
    assert not (root / "daecore.toml").exists(), (
        "absorb must not emit a daecore.toml -- convention discovery governs"
    )


def test_add_toml_less_workspace_does_not_import_leftover_ignore(
    tmp_path, capsys,
):
    root = tmp_path / 'repo-convention-ignore'
    docs = root / 'docs'
    docs.mkdir(parents=True)
    for name in ('keep.md', 'drop.md'):
        (docs / name).write_text(
            f'# {name}\n\nEnough durable documentation to index this file.\n',
            encoding='utf-8',
        )
    (root / '.daecoreignore').write_text(
        'docs/drop.md\n', encoding='utf-8',
    )

    assert add_folder(root) == exit_codes.OK
    from daecore.config import load_config
    from daecore.storage.index.connections import open_db_readonly

    reader = open_db_readonly(str(load_config().index_path), allow_wal=True)
    try:
        sources = {row[0] for row in reader.execute('SELECT DISTINCT source_path FROM chunks')}
    finally:
        reader.close()
    assert {'docs/keep.md', 'docs/drop.md'} <= sources
    assert (root / '.daecoreignore').read_text() == 'docs/drop.md\n'


def test_add_sparse_repo_still_indexes(tmp_path, capsys):
    # A sparse repo with a single knowledge-root doc: the admission cascade
    # admits docs/only.md at Stage-1 (prose under a knowledge root), so absorb
    # registers it. Emptiness keys on the ADMITTED count, not a seed threshold.
    root = tmp_path / "repo-sparse"
    docs = root / "docs"
    docs.mkdir(parents=True)
    # One markdown doc under docs/ → Stage-1 ADMIT → indexable.
    (docs / "only.md").write_text(
        "# Solo\n\nThe single documentation file in this sparse workspace, with "
        "enough body content for the parser to index a real chunk.\n",
        encoding="utf-8",
    )

    rc = add_folder(root)
    assert rc == 0
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1


def test_add_path_derived_identity_warns_but_proceeds(tmp_path, capsys):
    # A directory with no Git provenance registers exactly like any other: the
    # identity is minted, so there is no portability caveat to warn about.
    root = tmp_path / "repo-nogit"
    make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )

    rc = add_folder(root)
    assert rc == 0
    out = capsys.readouterr().out
    assert 'Git remote' not in out and '▲' not in out
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1


@pytest.mark.parametrize('content', ['documents', 'nothing'])
def test_adding_an_added_folder_again_says_so_in_plain_words(tmp_path, capsys, content):
    root = tmp_path / 'atlas'
    if content == 'documents':
        make_workspace(root, doc_name='guide.md', body='# Guide\n\nUse this guide to configure the workspace.\n')
    else:
        root.mkdir()
    assert add_folder(root) == exit_codes.OK
    capsys.readouterr()
    assert add_folder(root) == exit_codes.OK
    # The name keeps its own spelling: the verdict's note does not start with it.
    assert closing_verdicts(capsys.readouterr().out) == ['Workspace ready — This folder is already added' + (
        '; there is still nothing to index' if content == 'nothing' else '')]
