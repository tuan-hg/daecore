"""Public intake, previews, publication failure, reattachment and recovery."""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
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


@pytest.mark.parametrize('enabled', [False, True])
def test_intake_resumes_declared_sources_without_discovery_admits(tmp_path, capsys, enabled):
    import json

    from daecore.paths import home
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import Registry, WorkspaceEntry
    from tests._authority_fixtures import docs_source_stanza, write_authority
    from tests._helpers.workspace_registry import save_registry

    root = tmp_path / 'declared'
    _make_workspace(root, doc_name='guide.md', body='# Declared guide\n\nRead this workspace guide.\n')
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
    assert _add(root) == exit_codes.OK
    from contextlib import closing

    from daecore.config import load_config
    from daecore.storage.index import connections, file_ledger

    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as conn:
        row = file_ledger.read_file(conn, entry.workspace_id, 'docs/guide.md')
        assert (row.lane, row.source_name, row.verdict) == ('declared', 'docs', 'indexed')


@pytest.mark.parametrize('interrupted_at', ['approval', 'build'])
def test_interrupted_intake_registers_only_after_approval(tmp_path, monkeypatch, interrupted_at):
    root = tmp_path / 'cancelled-intake'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nApproved document.\n')

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        'daecore.approval.approve_binary' if interrupted_at == 'approval'
        else 'daecore.retrieval.rebuild.rebuild_index', interrupt,
    )
    with pytest.raises(KeyboardInterrupt):
        _add(root)
    assert len(load_registry().workspaces) == (interrupted_at == 'build')
    assert not index_exists(tmp_path / 'home' / 'index.db')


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
    # Some file systems give the next new folder the number the removed one had, and the
    # recreated root would then be the same folder to Daecore. These take those numbers first.
    for holder in ('holds-a-number', 'holds-another'):
        (tmp_path / holder).mkdir()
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


def test_add_waits_for_daecore_to_let_go_of_the_index_then_builds(tmp_path, monkeypatch, capsys):
    import threading

    from daecore.cli.commands.retrieval import refresh_reporting
    from daecore.config import load_config
    from daecore.storage.index.generations import build_priority_path, generation_lease

    root = tmp_path / 'repo-a'
    _make_workspace(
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
        waits.append(build_priority_path().exists())
        release.set()

    monkeypatch.setattr(refresh_reporting, 'announce_build_wait', waiting)
    holder = threading.Thread(target=hold, name='test-index-update')
    holder.start()
    try:
        assert taken.wait(30)
        rc = _add(root)
    finally:
        release.set()
        holder.join()
    assert (rc, waits) == (0, [True])
    assert index_exists(tmp_path / 'home' / 'index.db')


def test_add_reports_its_workspace_chunks_apart_from_the_shared_index(tmp_path, capsys):
    import json

    for name in ('alpha', 'beta'):
        root = tmp_path / name
        _make_workspace(root, doc_name='guide.md', body=f'# {name}\n\nUse the {name} release procedure.\n')
        assert _add(root, json=True) == 0
        payload = json.loads(capsys.readouterr().out)
    assert payload['chunk_count'] == 2
    assert payload['workspace_chunk_count'] == 1
    assert payload['detail'] == "1 passage in workspace 'beta'"


@pytest.mark.parametrize('key', ['s', 'y', 'n'])
def test_document_review_key_binds_the_displayed_lines_and_build(tmp_path, monkeypatch, capsys, key):
    import json
    import re
    import tomllib
    from contextlib import closing

    from daecore.cli.commands.sources import cmd_sources
    from daecore.config import authority_config_path, load_config
    from daecore.storage.index import connections
    from tests._authority_fixtures import write_authority

    root = tmp_path / 'review'
    _make_workspace(root, doc_name='note\u200e[2].md', body='# Draft\n\nShort memo.\n')
    (root / 'guide.md').write_text('The team reviews these instructions before every release. ' * 10)
    (root / 'private.md').write_text('Short ignored document.')
    path = write_authority(authority_config_path().parent, global_ignore=('/private.md',))
    before = path.read_bytes()
    prompt = []

    def choose(*_args):
        prompt.append(capsys.readouterr().out)
        return key if len(prompt) == 1 else 'n'

    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', choose)
    with model_free_release_stack():
        rc = cmd_add(SimpleNamespace(path=str(root), yes=False))
    output = ''.join(prompt)
    assert '1 nearly empty' in output, output + capsys.readouterr().out
    assert 'private.md' not in output
    block = re.search(r'(?ms)^# Document review, \d{4}-\d{2}-\d{2}\n.*?^\]$', output).group()
    ((wsid, stanza),) = tomllib.loads(block)['workspace'].items()
    patterns = stanza['ignore']['patterns']
    assert patterns == ['/docs/note\u200e' + r'\[2\].md']
    if key == 'n':
        assert rc == exit_codes.FAILED and not load_registry().workspaces
        assert path.read_bytes() == before
        return
    assert rc == exit_codes.OK
    (entry,) = load_registry().workspaces
    assert entry.workspace_id == wsid
    label = json.dumps(f'{entry.display_name} — {entry.root_path}', ensure_ascii=False)[1:-1]
    header = f'\n# {label}\n# Evidence: daecore sources --workspace review\n[workspace."{wsid}"]\n'
    expected = header + ('\n' + block + '\n' if key == 's' else '')
    assert path.read_bytes() == before + expected.encode()
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as conn:
        indexed = {r[0] for r in conn.execute('SELECT DISTINCT source_path FROM chunks WHERE workspace_id=?', (wsid,))}
    capsys.readouterr()
    assert cmd_sources(SimpleNamespace(workspace='review', test_ignore=patterns, json=True)) == 0
    (preview,) = json.loads(capsys.readouterr().out)['workspaces']
    assert preview['kept'] == ['guide.md']
    assert indexed == (set(preview['kept']) if key == 's' else set(preview['kept'] + preview['excluded']))
    assert preview['excluded'] == ([] if key == 's' else ['docs/note\u200e[2].md'])


def test_add_review_previews_native_copies_without_decoding_and_yes_skips_review(tmp_path, monkeypatch, capsys):
    from daecore.config import authority_config_path
    from daecore.document_extraction.session import ExtractionSession
    from daecore.workspace import intake

    root = tmp_path / 'papers'
    root.mkdir()
    for name in ('first.pdf', 'second.pdf'):
        (root / name).write_bytes(b'These bytes need no PDF decoder for an exact comparison.')
    monkeypatch.setattr(ExtractionSession, 'extract', lambda *_a, **_kw: pytest.fail('preview requested a decode'))
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    output = capsys.readouterr().out
    assert 'second.pdf' in output and '1 copy' in output and 'nearly empty' not in output
    assert 'only for exact copies' in output and 'daecore sources --review' in output
    assert not load_registry().workspaces
    # A noninteractive registration never measures even an obviously flagged text.
    monkeypatch.setattr(intake, 'review_intake', lambda *_: pytest.fail('unexpected preview'))
    second = tmp_path / 'text'
    _make_workspace(second, doc_name='short.md', body='A short note.')
    assert _add(second) == exit_codes.OK
    assert b'# Document review' not in authority_config_path().read_bytes()


def test_saved_review_lines_only_remove_flagged_files(tmp_path, monkeypatch, capsys):
    import tomllib
    from contextlib import closing

    from daecore.config import authority_config_path, load_config
    from daecore.status.source_review import preview_ignore_lines
    from daecore.storage.index import connections

    root = tmp_path / 'review'
    flagged = {'a.md', 'b.md', 'mixed/a.md', 'mixed/b.md', 'mixed/deep/a.md', 'mixed/deep/b.md'}
    keep = {'guide.md', 'mixed/guide.md'}
    for name in sorted(flagged | keep):
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name if name in flagged else (f'The guide for {name} explains how we run the checks. ' * 9))
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *_: 's')
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.OK, capsys.readouterr().out
    entry, = load_registry().workspaces
    lines = tomllib.loads(authority_config_path().read_text(encoding='utf-8'))['workspace'][entry.workspace_id]['ignore']['patterns']
    assert set(lines) == {'/a.md', '/b.md', '/mixed/a.md', '/mixed/b.md', '/mixed/deep/'}
    previous = SimpleNamespace(ignore_patterns=(), sources=(), discovery=SimpleNamespace(enabled=True))
    assert set(preview_ignore_lines(root, previous, lines)['excluded']) == flagged
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as conn:
        assert {row[0] for row in conn.execute('SELECT DISTINCT source_path FROM chunks')} == keep


def test_add_refuses_to_save_when_the_excluded_listing_changed_during_review(tmp_path, monkeypatch, capsys):
    from daecore.workspace import intake

    root = tmp_path / 'review'
    root.mkdir()
    (root / 'draft.md').write_text('Short draft.')
    guide = root / 'guide.md'
    guide.write_text('The team reviews the release instructions before every build. ' * 10)
    inspect = intake.review_intake

    def lose_guide(*args):
        report = inspect(*args)
        guide.unlink()
        return report

    monkeypatch.setattr(intake, 'review_intake', lose_guide)
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    output = capsys.readouterr().out
    assert 'listing changed during review' in output
    assert 'Save rules and exclude matches' not in output
    assert not load_registry().workspaces


def test_file_arriving_under_a_review_folder_during_the_save_prompt_refuses_add(tmp_path, monkeypatch, capsys):
    from daecore.config import authority_config_path

    root = tmp_path / 'review'
    folder = root / 'drafts'
    folder.mkdir(parents=True)
    for name in ('first.md', 'second.md'):
        (folder / name).write_text('Short draft.')
    authority = authority_config_path()
    previous = authority.read_bytes() if authority.exists() else None
    def save(*_):
        (folder / 'guide.md').write_text('A useful guide arrived during approval.')
        return 's'
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', save)
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    output = capsys.readouterr().out
    assert '/drafts/' in output and 'listing changed during review' in output
    assert (authority.read_bytes() if authority.exists() else None) == previous
    assert not load_registry().workspaces


def test_preapproval_uses_normalized_units_and_never_opens_an_ignored_document(tmp_path, monkeypatch, capsys):
    from daecore import file_read
    from daecore.config import authority_config_path
    from tests._authority_fixtures import write_authority

    root = tmp_path / 'manuals'
    root.mkdir()
    body = 'The technician checks the control before starting each shift. ' * 8
    (root / 'one.md').write_text(body)
    (root / 'two.md').write_text(body.replace('technician checks', 'technician   checks'))
    # With equal times neither file is the older version, so the later path is the copy.
    stamp = (root / 'one.md').stat().st_mtime_ns
    os.utime(root / 'two.md', ns=(stamp, stamp))
    private = root / 'unselected.md'
    private.write_text('Confidential note.')
    authority = write_authority(authority_config_path().parent, global_ignore=('/unselected.md',))
    before = authority.read_bytes()
    opened = set()
    real_open = file_read.open_checked_regular

    def observe(path, **kwargs):
        if Path(path).parent == root:
            opened.add(Path(path).name)
            assert Path(path) != private
        return real_open(path, **kwargs)

    monkeypatch.setattr(file_read, 'open_checked_regular', observe)
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    assert {'one.md', 'two.md'} <= opened
    assert '1 copy' in capsys.readouterr().out
    assert authority.read_bytes() == before and not load_registry().workspaces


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
    assert stanza.discovery.enabled is True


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
    )
    from tests._helpers.workspace_registry import register_workspace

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
        assert "Indexing failed" in out and out.count('fix: daecore refresh') == 1
        # The verdict says the registration stays; the failure is not repeated beneath it.
        assert closing_verdicts(out) == ['Added in part — The workspace is added; its files are not searchable yet']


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
    assert 'Added before  its files are not indexed yet' in rendered.out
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
    assert "The search index did not finish updating" in rendered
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
    # The cause is told once, its fix beneath it, and the verdict does not repeat it.
    assert out.count("not a directory") == 1
    assert out.index("not a directory") < out.index("fix: daecore add --help")
    assert closing_verdicts(out) == ['Add did not finish']


@pytest.mark.parametrize('stdin_is_terminal', [True, False], ids=['answered-no', 'no-terminal'])
def test_add_that_is_not_approved_adds_nothing(tmp_path, monkeypatch, capsys, stdin_is_terminal):
    """Answering no cancels; with no terminal and no `--yes`, the refusal names the flag. Either way the
    screen says nothing was added once, and the registry stays empty."""
    root = tmp_path / 'repo-unapproved'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nThe team reviews these steps before every release.\n')
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: stdin_is_terminal))
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    with model_free_release_stack():
        assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    out = capsys.readouterr().out
    assert not load_registry().workspaces
    if stdin_is_terminal:
        assert closing_verdicts(out) == ['Cancelled — Nothing was added']
    else:
        assert 'Not approved' in out and '--yes' in out
        assert closing_verdicts(out) == ['Add did not finish — Nothing was added']


@pytest.mark.parametrize('found', ['nothing', 'unreadable'])
def test_the_review_shows_a_row_only_for_what_the_look_found(tmp_path, monkeypatch, capsys, found):
    """A look that finds nothing adds no row before the question; files it could not check show under their own
    label, never as suggestions."""
    from daecore.workspace import intake

    root = tmp_path / 'repo-review'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\n' + 'The team reviews these steps before every release. ' * 8)
    looked = []
    real = intake.review_intake

    def look(*args):
        report = real(*args)
        looked.append(report)
        if found == 'unreadable':
            report['unexamined'] = 2
        return report

    monkeypatch.setattr(intake, 'review_intake', look)
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr('builtins.input', lambda *_: 'n')
    assert cmd_add(SimpleNamespace(path=str(root), yes=False)) == exit_codes.FAILED
    out = capsys.readouterr().out
    assert looked and not looked[0]['groups']
    assert 'Suggestions' not in out and 'daecore sources --review' not in out
    assert ('Not checked  Could not preview 2 files.' in out) == (found == 'unreadable')


def test_an_interactive_preview_shows_the_plan_without_reading_the_files(tmp_path, monkeypatch, capsys):
    """`--dry-run` answers with the review's short summary and never measures the files, even at a terminal."""
    from daecore.workspace import intake

    root = tmp_path / 'repo-preview'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nThe team reviews these steps before every release.\n')
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(intake, 'review_intake', lambda *_: pytest.fail('a preview measured the files'))
    assert cmd_add(SimpleNamespace(path=str(root), yes=False, dry_run=True)) == exit_codes.OK
    out = capsys.readouterr().out
    assert 'Files  1 to index' in out and 'Suggestions' not in out
    assert closing_verdicts(out) == ['Preview only — Nothing was added']
    assert not load_registry().workspaces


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
@pytest.mark.usefixtures('held_decoder')
def test_add_records_a_folder_with_nothing_to_index(tmp_path, capsys, content):
    from contextlib import closing
    from dataclasses import replace

    from daecore.config import load_config
    from daecore.retrieval.embedders import embed_passages
    from daecore.server.lifecycle import ServingContext
    from daecore.status.sources import build_sources_snapshot
    from daecore.storage.index import connections, file_ledger, generations
    from tests._helpers import extracted_documents
    from tests._helpers.chunk_geometry import FakeEmbedder

    _make_workspace(tmp_path / 'repo-indexed', doc_name='guide.md',
                    body='# Guide\n\nEnough durable workspace knowledge to index this file.\n')
    assert _add(tmp_path / 'repo-indexed') == exit_codes.OK
    root = tmp_path / 'repo-empty'
    root.mkdir()
    if content == 'image-only PDF':
        extracted_documents.pdf(root / 'scan.pdf', ('',))
    capsys.readouterr()

    assert _add(root) == exit_codes.OK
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
    pointer = generations.generation_token(config.index_path)
    (root / 'docs').mkdir()
    note = root / 'docs' / 'note.md'
    note.write_text('# Note\n\nA decision and the reason for it, written down for later.\n', encoding='utf-8')
    with model_free_release_stack(), ServingContext(config) as serving:
        assert serving.file_turns.observe(config, 'docs/note.md',
                                         embed=lambda chunks: embed_passages(chunks, FakeEmbedder())) == 'indexed'
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
        assert file_ledger.read_file(conn, entry.workspace_id, 'docs/note.md').passage_count >= 1
    assert generations.generation_token(config.index_path) == pointer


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
    assert 'Git remote' not in out and '▲' not in out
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
    monkeypatch.setattr('daecore.workspace.intake.utc_now', lambda: datetime(2026, 7, 12, 12, 0, 0, tzinfo=UTC))

    monkeypatch.setattr('builtins.input', lambda: 'n')
    declined_rc = cmd_add(SimpleNamespace(path=str(root), yes=False))
    assert (declined_rc, captured, built) == (1, [], [])
    # A declined approval says what stayed unchanged instead of failing.
    declined = capsys.readouterr().out
    assert closing_verdicts(declined) == ['Cancelled — Nothing was added']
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
        return ApprovalDecision(ApprovalStatus.APPROVED, 'you answered yes')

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
    assert 'Approve adding — you answered yes' in rendered
    assert 'Files or settings changed after you approved' in rendered
    assert closing_verdicts(rendered) == ['Add did not finish — Nothing was added']


@pytest.mark.parametrize('mutation', ['source-membership', 'source-content'])
@pytest.mark.parametrize('registered', [False, True], ids=['new', 'registered-unpublished'])
def test_add_completes_when_files_change_during_approval(tmp_path, monkeypatch, mutation, registered):
    """File edits during the prompt never stop `add`: publication catches up an
    edited file, and a new file is left to the next sync."""
    import hashlib
    from contextlib import closing

    from daecore.approval import ApprovalDecision, ApprovalStatus
    from daecore.config import load_config
    from daecore.storage.index import connections, file_ledger

    root = tmp_path / 'repo-changing'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nOriginal approved source content.\n')
    guide = root / 'docs' / 'guide.md'

    if registered:
        with mock.patch.object(rebuild, 'build_workspace_index', side_effect=RuntimeError('interrupted')):
            assert _add(root) == exit_codes.PARTIAL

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
        indexed = file_ledger.read_files(conn, entry.workspace_id)
        record = file_ledger.read_workspace(conn, entry.workspace_id)
    assert {key: row.stored_fingerprint for key, row in indexed.items()} == {
        'docs/guide.md': hashlib.sha256(guide.read_bytes()).hexdigest()}
    assert record.sweep_requested > record.sweep_covered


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
    assert "Daecore's settings file was created or deleted since the review" in capsys.readouterr().out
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
    # below (tailored 'needs Daecore stopped' PRESENT, generic 'indexing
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
    assert "Indexing needs Daecore stopped" in out
    assert "daecore refresh" in out
    # The decision's neutral one-sentence reason surfaced verbatim (no telemetry).
    assert decision.reason in out
    # NOT the generic build-failure branch, and never a raw traceback.
    assert "indexing failed" not in out
    assert "Traceback" not in out


def test_a_failed_rebuild_after_a_root_move_is_told_once_and_both_screens_point_to_sync(
    tmp_path, monkeypatch, capsys,
) -> None:
    """The move's screen says the move landed and its files are not searchable yet; a repeated add says the
    files still wait. Each names `daecore sync` once, the repair for a workspace waiting to catch up."""
    old_root = tmp_path / 'original'
    _make_workspace(old_root, doc_name='guide.md', body='# Guide\n\nUse this guide to configure the workspace.\n')
    assert _add(old_root) == exit_codes.OK
    entry = workspace_at_root(load_registry(), str(old_root))
    new_root = tmp_path / 'moved'
    old_root.rename(new_root)

    def unavailable(_workspace_id):
        raise OSError('corpus build unavailable')

    with monkeypatch.context() as scoped:
        scoped.setattr('daecore.workspace.intake.rebuild_registered_workspace', unavailable)
        # One answer to both questions: whether to approve a proven move, and whether an unproven one is a move.
        scoped.setattr('sys.stdin', SimpleNamespace(isatty=lambda: True))
        scoped.setattr('builtins.input', lambda *_prompt: 'y')
        capsys.readouterr()
        assert cmd_add(SimpleNamespace(path=str(new_root), yes=False)) == exit_codes.PARTIAL
    moved = capsys.readouterr().out
    assert load_registry().get(entry.workspace_id).availability == 'catchup'
    assert moved.count('corpus build unavailable') == 1 and moved.count('fix: daecore sync') == 1
    assert closing_verdicts(moved) == [f'Moved in part — It now lives at {new_root}; its files are not searchable yet']
    assert cmd_add(SimpleNamespace(path=str(new_root), yes=True)) == exit_codes.PARTIAL
    retry = capsys.readouterr().out
    assert 'Not searchable yet' in retry and retry.count('fix: daecore sync') == 1
    assert closing_verdicts(retry) == ['Added in part']


@pytest.mark.parametrize('content', ['documents', 'nothing'])
def test_adding_an_added_folder_again_says_so_in_plain_words(tmp_path, capsys, content):
    root = tmp_path / 'atlas'
    if content == 'documents':
        _make_workspace(root, doc_name='guide.md', body='# Guide\n\nUse this guide to configure the workspace.\n')
    else:
        root.mkdir()
    assert _add(root) == exit_codes.OK
    capsys.readouterr()
    assert _add(root) == exit_codes.OK
    # The name keeps its own spelling: the verdict's note does not start with it.
    assert closing_verdicts(capsys.readouterr().out) == ['Workspace ready — This folder is already added' + (
        '; there is still nothing to index' if content == 'nothing' else '')]


def test_a_failed_rebuild_of_a_replaced_folder_reports_it_and_a_retry_stays_incomplete(
    tmp_path, monkeypatch, capsys,
) -> None:
    """A workspace given the folder that replaced its own is partial when the rebuild failed, and repeating `add`
    does not call it complete."""
    import json
    import shutil

    root, clone = tmp_path / 'original', tmp_path / 'clone'
    _make_workspace(root, doc_name='guide.md', body='# Guide\n\nUse this guide to configure the workspace.\n')
    assert _add(root) == exit_codes.OK
    capsys.readouterr()
    entry = workspace_at_root(load_registry(), str(root))
    shutil.copytree(root, clone)  # Beside the original, so it is another folder.
    shutil.rmtree(root)
    clone.rename(root)

    def unavailable(_workspace_id):
        raise OSError('corpus build unavailable')

    with monkeypatch.context() as scoped:
        scoped.setattr('daecore.workspace.intake.rebuild_registered_workspace', unavailable)
        replaced = cmd_add(SimpleNamespace(path=str(root), yes=True, json=True))
    result = json.loads(capsys.readouterr().out)
    # The registry stores forward slashes; the change landed whatever the spelling.
    assert replaced == exit_codes.PARTIAL and result['root_moved'] is True
    assert load_registry().get(entry.workspace_id).availability == 'catchup'

    retry = cmd_add(SimpleNamespace(path=str(root), yes=True, json=True))
    result = json.loads(capsys.readouterr().out)
    assert retry == exit_codes.PARTIAL
    assert result['complete'] is False and result['detail'] == 'corpus catch-up is pending'


@pytest.mark.parametrize('assume_yes', [True, False], ids=['--yes', 'terminal'])
def test_one_blank_line_sets_the_review_apart_from_the_approval(tmp_path, monkeypatch, capsys, assume_yes):
    root = tmp_path / 'repo-apart'
    # Long enough that the look at the files flags nothing, so the question is the plain yes-or-no one.
    _make_workspace(root, doc_name='a.md', body='# Alpha\n\n' + 'The alpha workspace documentation describes the '
                                                'release process the team follows. ' * 8)
    monkeypatch.setenv('NO_COLOR', '1')
    if not assume_yes:
        monkeypatch.setattr('daecore.approval.sys.stdin', SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr('builtins.input', lambda: 'y')
    with mock.patch.object(rebuild, 'build_workspace_index', side_effect=RuntimeError('boom')):
        cmd_add(SimpleNamespace(path=str(root), yes=assume_yes))

    lines = capsys.readouterr().out.splitlines()
    # The question, or the approval row when --yes answers it, follows the review after one blank line.
    first = next(index for index, line in enumerate(lines) if '[y/N]' in line or '· Approve adding' in line)
    assert lines[first - 1] == '' and lines[first - 2].strip(), lines
