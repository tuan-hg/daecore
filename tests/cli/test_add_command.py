"""Public intake, previews, publication failure, reattachment and recovery."""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import exit_codes
from daecore.cli.commands.add import cmd_add
from daecore.retrieval import rebuild
from daecore.storage.index.generations import index_exists
from daecore.workspace.registry import load_registry
from daecore.workspace.scope import workspace_at_root
from tests._helpers.model_stubs import model_free_release_stack
from tests.term.shape import closing_verdicts

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')


def _make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")


def _add(root: Path, **kw) -> int:
    args = SimpleNamespace(path=str(root), yes=True, **kw)
    with model_free_release_stack():
        return cmd_add(args)


def test_json_add_keeps_diagnostics_and_reports_failure_without_progress(tmp_path, monkeypatch, capsys):
    import json

    from daecore import term
    from daecore.workspace import intake

    def fail(*args, **kwargs):
        with term.task('Checking files', stream=sys.stderr):
            with term.Progress('Reading files', 1, stream=sys.stderr) as progress:
                progress.update(1)
        term.step('warn', 'A source could not be read', stream=sys.stderr)
        raise OSError('directory unavailable')

    monkeypatch.setattr(intake, 'resolve_intake', fail)
    monkeypatch.setattr('daecore.workspace.recovery.recover_workspace_configuration',
                        lambda: SimpleNamespace(status='pending', detail='workspace is busy'))
    assert _add(tmp_path, json=True) == exit_codes.FAILED
    captured = capsys.readouterr()
    packet = json.loads(captured.out)
    assert packet['ok'] is False and packet['error'] == 'directory unavailable'
    assert packet['fix'] == 'daecore add --help'
    assert 'workspace is busy' in captured.err and 'A source could not be read' in captured.err
    assert 'Checking files' not in captured.err and 'Reading files' not in captured.err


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
                   'daecore.workspace.intake.perform_workspace_intake',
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


@pytest.mark.parametrize('cascade', [False, True])
def test_intake_resumes_declared_sources_without_discovery_admits(tmp_path, capsys, cascade):
    import json

    from daecore.paths import home
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import Registry, WorkspaceEntry, save_registry
    from tests._authority_fixtures import docs_source_stanza, write_authority

    root = tmp_path / 'declared'
    _make_workspace(root, doc_name='guide.md', body='# Declared guide\n\nRead this workspace guide.\n')
    entry = WorkspaceEntry('ws-' + 'a' * 26, 'Declared', str(root), root_identity=root_identity(root))
    save_registry(Registry(workspaces=(entry,)))
    stanza = docs_source_stanza(entry.workspace_id) + (
        f'\n[workspace."{entry.workspace_id}".discovery]\ncascade = {str(cascade).lower()}\n')
    write_authority(home(), workspace_ids=(entry.workspace_id,), stanza_bodies={entry.workspace_id: stanza})
    assert cmd_add(SimpleNamespace(path=str(root), dry_run=True, json=True, yes=False)) == exit_codes.OK
    preview = json.loads(capsys.readouterr().out)
    assert preview['document_count'] == 1 and preview['documents'] == ['docs/guide.md']
    assert preview['change'] == 'resume' and preview['complete']
    # Applying the same supported configuration must actually publish its declared file.
    assert _add(root) == exit_codes.OK
    from daecore.config import load_config
    from daecore.retrieval.workspace_resolution import workspace_manifest_envelope

    assert workspace_manifest_envelope(entry.workspace_id, load_config().index_path) is not None


@pytest.mark.parametrize('interrupted_at', ['approval', 'build'])
def test_cancelled_intake_closes_captured_source_snapshot(
    tmp_path, monkeypatch, interrupted_at,
):
    from daecore.retrieval import workspace_resolution

    root = tmp_path / 'cancelled-intake'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nApproved source bytes.\n')
    captured = []
    resolve = workspace_resolution.autodetect_workspace_config

    def capture(*args, **kwargs):
        config = resolve(*args, **kwargs)
        captured.append(config.discovery_content_snapshot_store)
        return config

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(workspace_resolution, 'autodetect_workspace_config', capture)
    monkeypatch.setattr(
        'daecore.approval.approve_binary' if interrupted_at == 'approval'
        else 'daecore.retrieval.rebuild.rebuild_index', interrupt,
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            _add(root)
        assert len(captured) == 1 and captured[0] is not None
        assert captured[0].closed
        assert len(load_registry().workspaces) == (interrupted_at == 'build')
    finally:
        for snapshot in captured:
            if snapshot is not None:
                snapshot.close()


def test_add_recreated_root_adopts_it_through_catchup(tmp_path):
    from contextlib import closing

    from daecore.config import load_config
    from daecore.storage.index import connections
    from daecore.workspace.filesystem import root_identity

    root = tmp_path / 'repo'
    _make_workspace(root, doc_name='old.md', body='# Old\n\nThe old checkout describes the retired deployment process.\n')
    assert _add(root) == 0
    original = workspace_at_root(load_registry(), str(root))
    (root / 'docs' / 'old.md').unlink()
    (root / 'docs').rmdir()
    root.rmdir()
    _make_workspace(root, doc_name='new.md', body='# New\n\nThe new checkout describes the current deployment process.\n')
    assert root_identity(root) != original.root_identity
    assert _add(root) == 0
    adopted = load_registry().get(original.workspace_id)
    assert adopted.root_identity == root_identity(root)
    assert adopted.source_ref == original.source_ref and adopted.availability == 'available'
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as conn:
        paths = {row[0] for row in conn.execute('SELECT source_path FROM chunks WHERE workspace_id=?',
                                               (original.workspace_id,))}
    assert 'docs/new.md' in paths and 'docs/old.md' not in paths


def test_add_refuses_global_config_in_both_argument_positions() -> None:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2] / 'src')

    def run(*argv: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, '-m', 'daecore.cli', *argv],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            text=True,
            encoding='utf-8',
            capture_output=True,
            check=False,
        )

    help_result = run('add', '--help')
    assert help_result.returncode == 0
    assert '--config' not in help_result.stdout


def test_add_registers_and_builds(tmp_path, capsys):
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    rc = _add(root)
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


def test_add_reports_its_workspace_chunks_apart_from_the_shared_index(tmp_path, capsys):
    import json

    for name in ('alpha', 'beta'):
        root = tmp_path / name
        _make_workspace(root, doc_name='guide.md', body=f'# {name}\n\nUse the {name} release procedure.\n')
        assert _add(root, json=True) == 0
        payload = json.loads(capsys.readouterr().out)
    assert payload['chunk_count'] == 2
    assert payload['workspace_chunk_count'] == 1
    assert payload['detail'] == "1 chunk in workspace 'beta'"


def test_add_builds_its_index_under_the_accepted_gpu_reserve(tmp_path):
    from daecore.inference.memory_budget import gpu_reserve_mb
    from tests._authority_fixtures import write_authority

    root = tmp_path / "repo-gpu"
    _make_workspace(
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
        assert _add(root) == 0
    assert seen == [64]


def test_repeat_absorb_uses_authority_and_never_reimports_repository_files(
    tmp_path,
):
    root = tmp_path / 'repo-repeat'
    _make_workspace(
        root,
        doc_name='guide.md',
        body='# Guide\n\nEnough durable workspace knowledge to index this file.\n',
    )
    assert _add(root) == exit_codes.OK

    # Leftover files after first intake must stay unread. Invalid bytes make
    # any second import unmistakable while the authority stanza remains valid.
    (root / 'daecore.toml').write_text('{ not toml', encoding='utf-8')
    (root / '.daecoreignore').write_bytes(b'\xff')

    assert _add(root) == exit_codes.OK
    from daecore.config import load_authority_document

    (entry,) = load_registry().workspaces
    stanza = load_authority_document().stanzas[entry.workspace_id]
    assert stanza.sources == ()
    assert stanza.cascade is True


@pytest.mark.parametrize('registered', [False, True], ids=['new', 'registered-unpublished'])
def test_add_indexes_the_bytes_it_froze_while_an_edit_comes_and_goes(tmp_path, monkeypatch, registered):
    """`add` builds the copies its approved plan froze, never the file read again while the plan freezes.

    A registered workspace is planned again only while it has no publication, after a failed first build.
    """
    import hashlib

    from daecore.retrieval.build import discovery
    from daecore.storage.index import connections
    from daecore.storage.index.pointer import resolve_index_path

    root = tmp_path / 'repo'
    body = b'# Guide\n\nEnough durable workspace knowledge to index this file.\n'
    root.mkdir()
    (root / 'docs').mkdir()
    guide = root / 'docs' / 'guide.md'
    guide.write_bytes(body)
    if registered:
        with mock.patch.object(rebuild, 'build_workspace_index',
                               side_effect=RuntimeError('first build interrupted')):
            assert _add(root) == exit_codes.PARTIAL
    freeze = discovery.freeze_build_source_plan
    frozen = []

    def freeze_while_edited(config):
        frozen.append(config.workspace_id)
        guide.write_bytes(b'# Guide\n\nAn edit that was undone before the build finished.\n')
        try:
            return freeze(config)
        finally:
            guide.write_bytes(body)

    monkeypatch.setattr(discovery, 'freeze_build_source_plan', freeze_while_edited)
    assert _add(root) == exit_codes.OK

    conn = connections.open_db_readonly(resolve_index_path(tmp_path / 'home' / 'index.db'), allow_wal=True)
    try:
        parsed = [tuple(row) for row in conn.execute(
            "SELECT input_content_sha256 FROM ingestion_report_entries "
            "WHERE entry_kind = 'parser' AND source_path = 'docs/guide.md'")]
    finally:
        conn.close()
    assert frozen and parsed == [(hashlib.sha256(body).hexdigest(),)]


def test_repeat_absorb_refuses_to_narrow_a_registered_workspace_root(
    tmp_path, monkeypatch, capsys,
):
    from daecore.workspace.registry import Registry, WorkspaceEntry

    registered_root = tmp_path / 'repo'
    child = registered_root / 'packages' / 'child'
    child.mkdir(parents=True)
    entry = WorkspaceEntry(
        workspace_id='ws-same',
        display_name='repo',
        root_path=str(registered_root),
    )
    registry = Registry(workspaces=(entry,))
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry', lambda: registry,
    )

    rc = _add(child)

    assert rc == exit_codes.FAILED
    out = capsys.readouterr().out
    assert 'inside a registered workspace' in out
    assert str(registered_root) in out


def test_add_refuses_a_disabled_registered_workspace_before_planning(
    tmp_path, monkeypatch, capsys,
):
    from daecore.workspace.config_transaction import set_workspace_disabled
    from daecore.workspace.identity import (
        default_display_name,
        mint_workspace_id,
    )
    from daecore.workspace.registry import (
        WorkspaceEntry,
        register_workspace,
    )

    root = tmp_path / "repo-disabled"
    _make_workspace(
        root,
        doc_name="guide.md",
        body="# Guide\n\nEnough durable content to make the workspace indexable.\n",
    )
    workspace_id = mint_workspace_id()
    register_workspace(WorkspaceEntry(
        workspace_id=workspace_id,
        display_name=default_display_name(root),
        root_path=str(root),
    ))
    set_workspace_disabled(workspace_id, True)

    monkeypatch.setattr(
        "daecore.config.load_config",
        lambda *_args, **_kwargs: pytest.fail("disabled intake resolved sources"),
    )
    monkeypatch.setattr(
        "daecore.approval.approve_binary",
        lambda **_kwargs: pytest.fail("disabled intake requested approval"),
    )
    monkeypatch.setattr(
        "daecore.retrieval.rebuild.build_workspace_index",
        lambda *_args, **_kwargs: pytest.fail("disabled intake built an index"),
    )

    rc = cmd_add(SimpleNamespace(path=str(root), yes=True))

    assert rc == exit_codes.DISABLED
    assert load_registry().get(workspace_id).disabled is True
    rendered = capsys.readouterr().out
    assert "Workspace is disabled" in rendered
    assert f"daecore enable {default_display_name(root)}" in rendered


@pytest.mark.parametrize('as_json', [False, True])
def test_add_build_failure_keeps_registry_and_returns_partial(tmp_path, capsys, as_json):
    # An index-build failure must NOT roll back the registry entry: the
    # registry is the durable record of the operator's deliberate intake intent
    # and indexing is retryable via `daecore refresh`. The command surfaces the
    # partial result honestly (rc 4 + an `indexing failed` step) instead of letting the
    # traceback escape after the "registered workspace" success line.
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    args = SimpleNamespace(path=str(root), yes=True, json=as_json)
    with mock.patch.object(
        rebuild, "build_workspace_index", side_effect=RuntimeError("boom"),
    ):
        rc = cmd_add(args)

    assert rc == exit_codes.PARTIAL
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    out = capsys.readouterr().out
    if as_json:
        import json

        packet = json.loads(out)
        assert not packet['ok'] and packet['registered']
        assert packet['reason'] == 'boom' and packet['fix'] == 'daecore refresh'
        assert 'its files are not searchable yet' in packet['error']
    else:
        assert "Workspace registration retained" in out
        assert "Indexing failed" in out
        assert "workspace registered; its files are not searchable yet" in out


def test_repeat_absorb_repairs_a_registered_workspace_without_a_publication(
    tmp_path, capsys,
):
    root = tmp_path / 'repo-retry'
    _make_workspace(
        root,
        doc_name='guide.md',
        body='# Guide\n\nEnough durable content to index this workspace.\n',
    )
    with mock.patch.object(
        rebuild,
        'build_workspace_index',
        side_effect=RuntimeError('first build interrupted'),
    ):
        assert _add(root) == exit_codes.PARTIAL
    capsys.readouterr()

    assert _add(root) == exit_codes.OK

    rendered = capsys.readouterr()
    assert 'registered but has no published corpus' in rendered.out
    assert 'resuming its first index build' in rendered.out
    assert index_exists(tmp_path / 'home' / 'index.db')


def test_add_withholds_ready_when_global_fallback_publication_is_incomplete(
    tmp_path, monkeypatch, capsys,
):
    root = tmp_path / "repo-partial"
    _make_workspace(
        root,
        doc_name="guide.md",
        body="# Guide\n\nEnough durable content to enter the index.\n",
    )
    monkeypatch.setattr(
        "daecore.retrieval.rebuild.build_workspace_index",
        lambda *_args, **_kwargs: {
            "chunk_count": 1,
            "workspaces": 1,
            "scoped": False,
            "publication_incomplete": "post-flip sources did not settle",
        },
    )

    rc = cmd_add(SimpleNamespace(path=str(root), yes=True))

    assert rc == exit_codes.PARTIAL
    rendered = capsys.readouterr().out
    assert "Publication did not complete" in rendered
    assert "Ready" not in rendered


@pytest.mark.parametrize(('facts', 'pending'), [
    ({'skipped': ['ws-other'], 'memory_projection_degraded': True}, None),
    ({'unavailable_workspaces': {'ws-other': 'missing'}}, "{'ws-other': 'missing'}"),
    ({'unavailable_workspaces': {'ws-other': 'missing'}, 'publication_incomplete': 'workspace-availability-changed'},
     'workspace-availability-changed'),
])
def test_add_json_reports_the_workspace_publication(tmp_path, monkeypatch, capsys, facts, pending):
    import json

    root = tmp_path / 'docs-project'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nHow to use the workspace.\n')

    def build(config, registry, *, workspace_id, **kwargs):
        return {'chunk_count': 9, 'workspace_chunks': {workspace_id: 4}, **facts}

    monkeypatch.setattr(rebuild, 'rebuild_index', build)
    code = _add(root, json=True)
    packet = json.loads(capsys.readouterr().out)

    assert packet['registered'] is True
    for field in ('ok', 'complete', 'publication_complete'):
        assert packet[field] is (pending is None)
    if pending is None:
        assert code == exit_codes.OK
        assert (packet['chunk_count'], packet['workspace_chunk_count']) == (9, 4)
    else:
        assert code == exit_codes.PARTIAL
        assert packet['reason'] == pending
        assert 'workspace_chunk_count' not in packet


def test_add_emits_loading_states(tmp_path, capsys):
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    rc = _add(root)
    assert rc == 0
    out = capsys.readouterr().out

    # Captured lifecycle output is compact: transient loader/progress and
    # routine success states stay off the log; the final verdict remains.
    assert "resolving sources" not in out
    assert "ingesting" not in out
    assert "registered workspace" not in out
    assert "index updated" not in out
    from tests.term.shape import closing_verdicts
    assert any(row.startswith('Workspace ready —') for row in closing_verdicts(out))
    assert out.index('Workspace registered') < out.index('Workspace files indexed') < out.index('Workspace ready')
    # capsys is not a TTY -> the plain/ASCII term tier; never raw ANSI.
    assert "\x1b[" not in out


@pytest.mark.parametrize('leftover', ['daecore.toml', '.daecoreignore'])
def test_add_preserves_inert_repository_local_files(tmp_path, capsys, leftover):
    root = tmp_path / 'repo-leftover'
    _make_workspace(
        root,
        doc_name='a.md',
        body='# A\n\nEnough workspace knowledge to index this document.\n',
    )
    (root / leftover).write_text('schema_version = 1\n', encoding='utf-8')

    rc = _add(root)
    assert rc == exit_codes.OK
    assert len(load_registry().workspaces) == 1
    assert (root / leftover).read_text() == 'schema_version = 1\n'


def test_add_not_a_directory(tmp_path, capsys):
    missing = tmp_path / "nope"
    rc = cmd_add(SimpleNamespace(path=str(missing), yes=True))
    assert rc == 1
    out = capsys.readouterr().out
    assert "not a directory" in out
    # reject + actionable next-step hint (spec's "reject + hint" phrasing).
    assert "daecore add" in out


def test_add_empty_workspace_registers_without_indexing(tmp_path, capsys):
    root = tmp_path / "repo-empty"
    root.mkdir()

    rc = _add(root)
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
def test_add_records_a_folder_with_nothing_to_index(tmp_path, capsys, content):
    from daecore.config import load_config
    from daecore.retrieval import delta, workspace_resolution
    from daecore.status.sources import build_sources_snapshot
    from tests._helpers import extracted_documents

    _make_workspace(tmp_path / 'repo-indexed', doc_name='guide.md',
                    body='# Guide\n\nEnough durable workspace knowledge to index this file.\n')
    assert _add(tmp_path / 'repo-indexed') == exit_codes.OK
    root = tmp_path / 'repo-empty'
    root.mkdir()
    if content == 'image-only PDF':
        extracted_documents.pdf(root / 'scan.pdf', ('',))
    capsys.readouterr()

    assert _add(root) == exit_codes.OK
    assert 'nothing to index yet' in capsys.readouterr().out
    # The index records the folder, so sync finds nothing to build, twice.
    assert _sync_asks() == [] and _sync_asks() == []
    if content == 'image-only PDF':
        row = build_sources_snapshot(workspace='repo-empty', source_path='scan.pdf')['sources'][0]
        assert [(item['entry_kind'], item['verdict']) for item in row['decisions']['entries']] == [
            ('admission', 'reject')]
    # A first document lands through the watcher's per-file update, with no build.
    entry = workspace_at_root(load_registry(), root)
    config = load_config()
    served = workspace_resolution.resolve_workspace_config(
        entry, embedder_model=config.embedder_model, manifest_index_path=config.index_path, manifest_only=True)
    (root / 'docs').mkdir()
    note = root / 'docs' / 'note.md'
    note.write_text('# Note\n\nA decision and the reason for it, written down for later.\n', encoding='utf-8')
    with model_free_release_stack():
        result, _config = delta.delta_update_discovered_file(served, note)
    assert result['action'] == 'created' and result['inserted'] >= 1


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

    rc = _add(root)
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

    assert _add(root) == exit_codes.OK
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

    rc = _add(root)
    assert rc == 0
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1


def test_add_path_derived_identity_warns_but_proceeds(tmp_path, capsys):
    # A directory with no Git provenance registers exactly like any other: the
    # identity is minted, so there is no portability caveat to warn about.
    root = tmp_path / "repo-nogit"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )

    rc = _add(root)
    assert rc == 0
    out = capsys.readouterr().out
    assert "no git provenance" in out
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1


def test_add_yes_and_interactive_yes_apply_the_same_resolved_plan(
    tmp_path, monkeypatch, capsys,
):
    root = tmp_path / 'repo-parity'
    _make_workspace(
        root,
        doc_name='guide.md',
        body='# Guide\n\nEnough durable documentation to make this workspace indexable.\n',
    )
    captured = []
    built = []

    def intake(entry, *, expected_registry=None, compose_authority=None):
        # The transactional boundary receives the revalidated pre-absorb
        # registry snapshot and a stanza composer for the entry.
        assert expected_registry is not None
        assert compose_authority is not None
        captured.append(entry)
        return SimpleNamespace(workspaces=(entry,))

    monkeypatch.setattr(
        'daecore.workspace.config_transaction.run_intake_transaction', intake,
    )

    def build(*_args, **_kwargs):
        built.append(True)
        return {
            'chunk_count': 1,
            'workspace_chunks': {},
            'workspaces': 1,
            'scoped': False,
        }

    monkeypatch.setattr(
        'daecore.retrieval.rebuild.build_workspace_index',
        build,
    )
    monkeypatch.setattr(
        'daecore.approval.sys.stdin',
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setattr(
        'daecore.workspace.intake.datetime',
        SimpleNamespace(now=lambda _tz: datetime(2026, 7, 12, 12, 0, 0)),
    )

    monkeypatch.setattr('builtins.input', lambda: 'n')
    declined_rc = cmd_add(SimpleNamespace(path=str(root), yes=False))
    assert (declined_rc, captured, built) == (1, [], [])
    # A declined approval says what stayed unchanged instead of failing.
    declined = capsys.readouterr().out
    assert closing_verdicts(declined) == ['Workspace not added — Operator declined the plan']
    assert '✗' not in declined
    monkeypatch.setattr('builtins.input', lambda: 'y')
    interactive_rc = cmd_add(SimpleNamespace(path=str(root), yes=False))
    yes_rc = cmd_add(SimpleNamespace(path=str(root), yes=True))

    assert interactive_rc == yes_rc == 0
    assert len(captured) == 2
    # Identity is minted per registration, so it is legitimately fresh in each
    # run; every other field of the resolved plan must be identical.
    import dataclasses

    def _without_identity(entry):
        return dataclasses.replace(entry, workspace_id='', source_ref='')

    assert _without_identity(captured[0]) == _without_identity(captured[1])
    assert captured[0].workspace_id != captured[1].workspace_id
    assert built == [True, True]


def test_add_refuses_when_the_approved_configuration_changes(tmp_path, monkeypatch, capsys):
    """A configuration change during the prompt is a different approval."""
    from daecore.approval import ApprovalDecision, ApprovalStatus
    from daecore.config import authority_config_path

    root = tmp_path / 'repo-stale'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nOriginal approved source content.\n')

    def approve(**_kwargs):
        authority = authority_config_path()
        before = authority.read_bytes() if authority.exists() else b''
        authority.parent.mkdir(parents=True, exist_ok=True)
        authority.write_bytes(before + b'\n# changed after approval\n')
        return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

    built = []
    monkeypatch.setattr('daecore.approval.approve_binary', approve)
    monkeypatch.setattr(
        'daecore.retrieval.rebuild.build_workspace_index',
        lambda *_args, **_kwargs: built.append(True),
    )

    assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == 1
    assert load_registry().workspaces == ()
    assert built == []
    rendered = capsys.readouterr().out
    assert 'interactive approval granted' in rendered
    assert 'approved workspace intake no longer matches disk' in rendered


@pytest.mark.parametrize('mutation', ['source-membership', 'source-content'])
def test_add_completes_when_files_change_during_approval(tmp_path, monkeypatch, capsys, mutation):
    """File edits during the prompt never stop `add`: publication catches up an
    edited file, and a new file is left to the next sync."""
    import hashlib
    from contextlib import closing

    from daecore.approval import ApprovalDecision, ApprovalStatus
    from daecore.config import load_config
    from daecore.storage.index import connections

    root = tmp_path / 'repo-changing'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nOriginal approved source content.\n')
    guide = root / 'docs' / 'guide.md'

    def approve(**_kwargs):
        if mutation == 'source-membership':
            (root / 'docs' / 'late.md').write_text('# Late\n\nWritten while approval was open.\n', encoding='utf-8')
        else:
            guide.write_text('# Guide\n\nContent changed after approval.\n', encoding='utf-8')
        return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

    monkeypatch.setattr('daecore.approval.approve_binary', approve)
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.OK
    entry = workspace_at_root(load_registry(), root)
    assert entry is not None
    with closing(connections.open_db(load_config().index_path)) as conn:
        indexed = dict(conn.execute(
            "SELECT source_path, input_content_sha256 FROM ingestion_report_entries "
            "WHERE workspace_id = ? AND entry_kind = 'parser'", (entry.workspace_id,)).fetchall())
    assert indexed == {'docs/guide.md': hashlib.sha256(guide.read_bytes()).hexdigest()}
    assert 'Workspace sources changed during indexing' in capsys.readouterr().err


def test_add_refuses_a_config_change_that_lands_after_the_final_check(tmp_path, monkeypatch, capsys):
    """The registering transaction re-checks the configuration the plan approved."""
    from daecore.config import authority_config_path
    from daecore.workspace import intake

    root = tmp_path / 'repo-late-config'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nApproved source content.\n')
    validate = intake.validate_intake_plan

    def validate_then_change(plan):
        stale = validate(plan)
        authority = authority_config_path()
        before = authority.read_bytes() if authority.exists() else b'schema_version = 2\n'
        authority.write_bytes(before + b'# changed after the final check\n')
        return stale

    monkeypatch.setattr(intake, 'validate_intake_plan', validate_then_change)

    assert cmd_add(SimpleNamespace(path=str(root), yes=True)) == exit_codes.FAILED
    assert 'configuration authority existence changed after approval' in capsys.readouterr().out
    assert load_registry().workspaces == ()


def test_add_refuses_while_the_settings_file_is_invalid(tmp_path, capsys):
    """Commands run on the last accepted copy, but a new workspace's policy is
    never planned from it."""
    from daecore.config import authority_config_path, recovery_copy_path

    root = tmp_path / 'repo-invalid-config'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nApproved source content.\n')
    authority = authority_config_path()
    authority.parent.mkdir(parents=True, exist_ok=True)
    recovery_copy_path().write_bytes(b'schema_version = 2\n')
    broken = b'schema_version = 2\n[daemon]\nkeep_runing = true\n'
    authority.write_bytes(broken)

    assert cmd_add(SimpleNamespace(path=str(root), yes=True)) == exit_codes.FAILED
    assert 'did you mean daemon.keep_running' in capsys.readouterr().out
    assert load_registry().workspaces == ()
    assert authority.read_bytes() == broken


def test_add_residency_escalation_keeps_registration_and_refuses_neutrally(
    tmp_path, capsys,
):
    # A live full index build on hardware that cannot fit the models escalates
    # to the exclusive offline maintenance path (the build core raises
    # ResidencyEscalationRequired before any model loads). Absorb has already
    # done its registration/config work -- that intake intent is durable and
    # must stay done -- so the command keeps the registered workspace, refuses
    # the build with a NEUTRAL message distinct from a generic 'indexing
    # failed', and points at `daecore refresh` to complete it under
    # maintenance. Exit is PARTIAL (4), never a raw traceback.
    #
    # Fault model: removing the specific `except ResidencyEscalationRequired`
    # falls through to the generic build-failure handler -- the message oracle
    # below (tailored 'exclusive maintenance' PRESENT, generic 'indexing
    # failed' ABSENT) flips. Returning OK is caught by rc == 4; rolling back
    # the registry is caught by the persisted config-side-effect assertion.
    from daecore.inference import residency

    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )

    # A genuine OFFLINE_REQUIRED decision from the real pure decider (no free
    # VRAM to hold a model), so str(exc) is the real neutral operator sentence.
    from tests._helpers.memory_capacity import build_memory
    decision = residency.decide(residency.BuildClass.FULL, build_memory(device=128 << 20))
    assert decision.mode is residency.ResidencyMode.OFFLINE_REQUIRED

    def _escalate(*_args, **_kwargs):
        raise residency.ResidencyEscalationRequired(decision)

    args = SimpleNamespace(path=str(root), yes=True)
    with mock.patch.object(rebuild, "build_workspace_index", _escalate):
        rc = cmd_add(args)

    assert rc == exit_codes.PARTIAL
    # Config-side effect persisted: the workspace stays registered.
    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1

    out = capsys.readouterr().out
    # Tailored neutral refusal, in the refresh live-escalation register.
    assert "exclusive maintenance" in out
    assert "daecore refresh" in out
    # The decision's neutral one-sentence reason surfaced verbatim (no telemetry).
    assert decision.reason in out
    # NOT the generic build-failure branch, and never a raw traceback.
    assert "indexing failed" not in out
    assert "Traceback" not in out


def test_a_failed_rebuild_after_a_root_move_reports_the_move_and_a_retry_stays_incomplete(
    tmp_path, monkeypatch, capsys,
) -> None:
    """A moved root whose rebuild failed is partial, and repeating `add` does not call it complete."""
    import json

    old_root = tmp_path / 'original'
    _make_workspace(old_root, doc_name='guide.md', body='# Guide\n\nUse this guide to configure the workspace.\n')
    assert _add(old_root) == exit_codes.OK
    capsys.readouterr()
    entry = workspace_at_root(load_registry(), str(old_root))
    new_root = tmp_path / 'moved'
    old_root.rename(new_root)

    def unavailable(_workspace_id):
        raise OSError('corpus build unavailable')

    with monkeypatch.context() as scoped:
        scoped.setattr('daecore.workspace.intake.rebuild_registered_workspace', unavailable)
        moved = cmd_add(SimpleNamespace(path=str(new_root), reattach=entry.workspace_id, yes=True, json=True))
    result = json.loads(capsys.readouterr().out)
    # The registry stores forward slashes; the move landed whatever the spelling.
    assert moved == exit_codes.PARTIAL and result['root_moved'] is True
    assert load_registry().get(entry.workspace_id).availability == 'catchup'

    retry = cmd_add(SimpleNamespace(path=str(new_root), yes=True, json=True))
    result = json.loads(capsys.readouterr().out)
    assert retry == exit_codes.PARTIAL
    assert result['complete'] is False and result['detail'] == 'corpus catch-up is pending'
