"""The public sources path over real registry and encrypted file ledger."""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace

import pytest

from daecore.cli.entry import main
from daecore.status.sources import SourceSelectionError, build_sources_snapshot
from daecore.storage.index import chunk_projection, connections, file_ledger
from daecore.storage.index.file_ledger import LedgerFile, LedgerWorkspace
from daecore.workspace.registry import WorkspaceEntry
from tests._helpers.workspace_registry import register_workspace


def _failed_folders(since):
    return file_ledger.ListingHistory(since, frozenset(since), frozenset()).dump()


def _indexed(path):
    return LedgerFile('ws-alpha', path, 'declared', 'docs', stored_lane='declared', stored_source_name='docs',
                      stored_fingerprint='b' * 64, stored_reader='markdown', passage_count=1, verdict='indexed',
                      reason='parsed', verdict_reader='markdown', verdict_fingerprint='b' * 64)


def test_sources_review_json_names_the_evidence_and_never_warns_for_a_suggestion(source_home, monkeypatch, capsys):
    from contextlib import closing

    from daecore.documents.markdown_reader import read_markdown
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown

    home, root = source_home
    with (home / 'daecore.toml').open('a', encoding='utf-8') as authority:
        authority.write('\n[[workspace."ws-alpha".sources]]\nname="docs"\npath="."\nfiles=["**/*.md"]\n')
    with closing(connections.open_db(home / 'index.db')) as conn:
        for path in ('README.md', 'docs/README.md'):
            (root / path).write_bytes(b'One short rule.')
            result = read_markdown(b'One short rule.', path)
            write_document(conn, measured_markdown('ws-alpha', path, result))
        conn.commit()
    monkeypatch.setattr(sys, 'argv', ['daecore', 'sources', '--review', '--json', '-w', 'Alpha'])
    with pytest.raises(SystemExit) as done:
        main()
    assert done.value.code == 0, capsys.readouterr()
    report = json.loads(capsys.readouterr().out)['workspaces'][0]
    assert report['flagged_count'] == 2
    assert all(group['declaration'] == 'docs' for group in report['groups'])
    files = [file for group in report['groups'] for file in group['files']]
    assert all(not file['memory_cites'] and not file['has_inbound_reference'] for file in files)
    assert files[0]['signals']['nearly_empty'] == {'words': 3}
    assert next(file for file in files if file['path'] == 'docs/README.md')['signals']['copy']['passages'] == [
        {'unit': 1, 'other_unit': 1, 'text': 'One short rule.'}]
    monkeypatch.setattr(sys, 'argv', ['daecore', 'sources', '--review', '-w', 'Alpha'])
    with pytest.raises(SystemExit) as done:
        main()
    output = capsys.readouterr().out
    assert done.value.code == 0
    assert 'nearly empty (3 words)' in output and 'Narrow the declaration docs' in output
    # The groups sit under their workspace, and the closing line counts the flagged files.
    lines = output.splitlines()
    assert lines.index('Suggestions in Alpha') < next(n for n, line in enumerate(lines) if 'nearly empty (3 words)' in line)
    assert lines[-1].startswith('✓ 2 files suggested for review')


def test_sources_ignore_line_option_tests_the_combination_and_preserves_authority(source_home, monkeypatch, capsys):
    home, root = source_home
    for path in ('docs/a.md', 'docs/keep.md', 'README.md'):
        (root / path).write_bytes(b'Short public rule.')
    authority = home / 'daecore.toml'
    before = authority.read_bytes()
    monkeypatch.setattr(sys, 'argv', ['daecore', 'sources', '-w', 'Alpha', '--json',
                                     '--test-ignore', 'docs/*.md', '--test-ignore', '!docs/keep.md'])
    with pytest.raises(SystemExit) as done:
        main()
    assert done.value.code == 0, capsys.readouterr()
    scope, = json.loads(capsys.readouterr().out)['workspaces']
    assert scope['excluded'] == ['docs/a.md'] and scope['kept'] == ['README.md', 'docs/keep.md']
    assert authority.read_bytes() == before
    monkeypatch.setattr(sys, 'argv', ['daecore', 'sources', '-w', 'Alpha',
                                     '--test-ignore', 'docs/*.md', '--test-ignore', '!docs/keep.md'])
    with pytest.raises(SystemExit) as done:
        main()
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert done.value.code == 0
    # Each list counts its files, an empty one is left out, and the closing line says nothing was saved.
    assert lines[lines.index('Excluded · 1 file') + 1] == 'docs/a.md' and 'Kept · 2 files' in lines
    assert not any(line.startswith('Newly included') for line in lines)
    assert lines[-1] == 'daecore.toml is unchanged'
    assert lines[-2].startswith('✓ 1 file excluded · 2 kept · 0 newly included')
    assert authority.read_bytes() == before


def test_private_health_counts_one_file_once_when_it_has_several_suggestions(source_home):
    from contextlib import closing
    from types import SimpleNamespace

    from daecore.documents.markdown_reader import read_markdown
    from daecore.server.review_health import ReviewHealth
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown

    home, _ = source_home
    with closing(connections.open_db(home / 'index.db')) as conn:
        for path in ('first.md', 'second.md'):
            write_document(conn, measured_markdown('ws-alpha', path, read_markdown(b'One short rule.', path)))
        conn.commit()
    pending = []
    context = SimpleNamespace(config=lambda: SimpleNamespace(index_path=home / 'index.db'),
                              run_background=lambda name, read: pending.append(read) is None)
    observation = ReviewHealth()
    assert observation.observe(context) is None
    assert observation.observe(context) is None
    assert len(pending) == 1
    pending.pop()()
    assert observation.observe(context)['flagged_files'] == {'ws-alpha': 2}


def test_sources_counts_files_per_signal_after_attention_rows(source_home, capsys, monkeypatch):
    from contextlib import closing

    from daecore.documents.markdown_reader import read_markdown
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown

    home, _ = source_home
    with closing(connections.open_db(home / 'index.db')) as conn:
        for path in ('first.md', 'second.md', 'third.md'):
            write_document(conn, measured_markdown('ws-alpha', path, read_markdown(b'One short rule.', path)))
        from daecore.time_utils import utc_now

        file_ledger.write_files(conn, [LedgerFile('ws-alpha', 'queued.md', 'discovered', pending='read',
                                                  queued_at=utc_now().isoformat())])
        conn.commit()
    row, = build_sources_snapshot(workspace='Alpha')['sources']
    assert row['suggestions'] == {'nearly_empty': 3, 'copy': 2}
    monkeypatch.setattr(sys, 'argv', ['daecore', 'sources', '-w', 'Alpha'])
    with pytest.raises(SystemExit) as done:
        main()
    output = capsys.readouterr().out
    assert done.value.code == 0
    # One row counts every kind of suggestion, after the files that need attention.
    plain = ' '.join(output.split())
    assert plain.index('queued.md') < plain.index('Suggestions — 2 copies · 3 nearly empty files')
    assert output.count('daecore sources --review') == 1


def test_status_counts_flagged_files_in_an_offline_workspace(source_home, capsys, monkeypatch):
    from contextlib import closing

    from daecore.documents.markdown_reader import read_markdown
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown

    home, root = source_home
    second = root.with_name('other-workspace')
    second.mkdir()
    register_workspace(WorkspaceEntry('ws-beta', 'Beta', str(second)))
    with closing(connections.open_db(home / 'index.db')) as conn:
        write_document(conn, measured_markdown('ws-alpha', 'rule.md', read_markdown(b'Short rule.', 'rule.md')))
        conn.commit()
    monkeypatch.setattr(sys, 'argv', ['daecore', 'status', '--json'])
    with pytest.raises(SystemExit):
        main()
    snapshot = json.loads(capsys.readouterr().out)
    by_id = {row['workspace_id']: row for row in snapshot['inventory']['corpus']['data']['workspaces']}
    assert by_id['ws-alpha']['flagged_files'] == 1
    assert by_id['ws-beta']['flagged_files'] == 0
    monkeypatch.setattr(sys, 'argv', ['daecore', 'status'])
    with pytest.raises(SystemExit):
        main()
    assert '1 flagged for review' in ' '.join(capsys.readouterr().out.split())


def test_cleanup_offers_survive_restart_and_only_a_measured_increase_renews_them(source_home):
    from contextlib import closing
    from types import SimpleNamespace

    from daecore.documents.markdown_reader import read_markdown
    from daecore.server.review_health import ReviewHealth
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown

    home, _ = source_home
    context = SimpleNamespace(config=lambda: SimpleNamespace(index_path=home / 'index.db'),
                              run_background=lambda name, read: read() is None)

    def offers():
        observer = ReviewHealth()
        observation = observer.observe(context)
        assert observer.observe(context) == observation
        return observer.cleanup_offers(observation, ('ws-alpha',))

    with closing(connections.open_db(home / 'index.db')) as conn:
        for path in ('first.md', 'second.md'):
            write_document(conn, measured_markdown('ws-alpha', path, read_markdown(b'Short rule.', path)))
            conn.commit()
            assert offers() == {'ws-alpha'}
            assert offers() == set()
        conn.execute('DELETE FROM document_hygiene')
        conn.commit()
        observer = ReviewHealth()
        assert observer.observe(context)['flagged_files'] == {'ws-alpha': 0}
        write_document(conn, measured_markdown('ws-alpha', 'third.md', read_markdown(b'Short.', 'third.md')))
        conn.commit()
        assert offers() == {'ws-alpha'}


@pytest.mark.parametrize(('damaged', 'kept'), [
    (b'broken', {}), (b'[]', {}), (b'{"other":3,"bad":true}', {'other': 3}),
])
def test_damaged_offer_counts_are_repaired(source_home, damaged, kept):
    from contextlib import closing
    from types import SimpleNamespace

    from daecore.documents.markdown_reader import read_markdown
    from daecore.server.review_health import ReviewHealth
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown

    home, _ = source_home
    receipt = home / 'document-review-offers.json'
    receipt.write_bytes(damaged)
    with closing(connections.open_db(home / 'index.db')) as conn:
        write_document(conn, measured_markdown('ws-alpha', 'rule.md', read_markdown(b'Short rule.', 'rule.md')))
        conn.commit()
    observer = ReviewHealth()
    context = SimpleNamespace(config=lambda: SimpleNamespace(index_path=home / 'index.db'),
                              run_background=lambda name, read: read() is None)
    observation = observer.observe(context)
    assert observer.cleanup_offers(observation, ('ws-alpha',)) == {'ws-alpha'}
    assert json.loads(receipt.read_bytes()) == {**kept, 'ws-alpha': 1}
    assert not observer.cleanup_offers(observation, ('ws-alpha',))


def test_status_without_an_index_marks_workspace_counts_unknown(source_home, monkeypatch, capsys):
    home, _ = source_home
    (home / 'index.db').rename(home / 'unused.db')
    monkeypatch.setattr(sys, 'argv', ['daecore', 'status', '--json'])
    with pytest.raises(SystemExit):
        main()
    corpus = json.loads(capsys.readouterr().out)['inventory']['corpus']['data']
    row, = corpus['workspaces']
    assert row['workspace_id'] == 'ws-alpha' and row['state_counts'] is None and row['flagged_files'] is None
    monkeypatch.setattr(sys, 'argv', ['daecore', 'status'])
    with pytest.raises(SystemExit):
        main()
    report = ' '.join(capsys.readouterr().out.split())
    assert 'file state counts unknown' in report and '0 out of date' not in report


def test_failed_review_measurement_is_unknown_until_a_success(source_home, monkeypatch, caplog):
    from contextlib import closing
    from datetime import datetime
    from types import SimpleNamespace

    from daecore.documents.markdown_reader import read_markdown
    from daecore.server import review_health
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown

    home, _ = source_home
    now = [0.]
    monkeypatch.setattr(review_health, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    pending = []
    context = SimpleNamespace(config=lambda: SimpleNamespace(index_path=home / 'index.db'),
                              run_background=lambda name, measure: pending.append(measure) is None)
    observer = review_health.ReviewHealth()

    def measure():
        now[0] += 100
        observer.observe(context)
        pending.pop()()
        return observer.observe(context)

    with closing(connections.open_db(home / 'index.db')) as conn:
        doc = measured_markdown('ws-alpha', 'guide.md', read_markdown(b'Short rule.', 'guide.md'))
        write_document(conn, doc)
        conn.commit()
        assert measure()['flagged_files'] == {'ws-alpha': 1}
        features, = conn.execute('SELECT features FROM document_hygiene').fetchone()
        conn.execute("UPDATE document_hygiene SET features='{}'")
        conn.execute('UPDATE ledger_workspaces SET membership_epoch=membership_epoch+1')
        conn.commit()
        unknown = measure()
        assert unknown['state'] == 'unknown' and unknown['error'] == 'KeyError'
        assert unknown.get('flagged_files') is None
        assert datetime.fromisoformat(unknown['retry_at']) > datetime.fromisoformat(unknown['observed_at'])
        assert measure()['error'] == 'KeyError'
        errors = [r for r in caplog.records if r.name == review_health.__name__ and 'KeyError' in r.getMessage()]
        assert len(errors) == 1
        conn.execute("UPDATE document_hygiene SET features=json_set(features, '$.word_count', NULL)")
        conn.commit()
        assert measure()['error'] == 'TypeError'
        assert sum('TypeError' in r.getMessage() for r in caplog.records if r.name == review_health.__name__) == 1
        conn.execute('UPDATE document_hygiene SET features=?', (features,))
        conn.commit()
        recovered = measure()
        assert recovered['flagged_files'] == {'ws-alpha': 1} and 'error' not in recovered


@pytest.mark.parametrize('changing', [False, True])
def test_review_health_reports_a_failed_generation_lookup(source_home, monkeypatch, caplog, changing):
    from types import SimpleNamespace

    from daecore.server import review_health
    from daecore.storage.index.pointer import GenerationSnapshotChangedError

    def fail(_path):
        raise (GenerationSnapshotChangedError if changing else ValueError)('test lookup')

    monkeypatch.setattr(review_health, 'capture_generation_snapshot', fail)
    context = SimpleNamespace(config=lambda: SimpleNamespace(index_path=source_home[0] / 'index.db'))
    observation = review_health.ReviewHealth()
    result = observation.observe(context)
    assert result['state'] == 'unknown' and result['retry_at'] > result['observed_at']
    assert result['error'] == ('GenerationSnapshotChangedError' if changing else 'ValueError')
    assert observation.observe(context) == result
    assert [r.levelname for r in caplog.records if r.name == review_health.__name__] == ([] if changing else ['WARNING'])


@pytest.mark.usefixtures('canonical_store_authority')
def test_review_reads_inbound_links_and_current_citations_at_report_time(source_home, capsys):
    from contextlib import closing
    from types import SimpleNamespace

    from daecore.cli.commands.sources import cmd_sources
    from daecore.config import load_config
    from daecore.documents.identity import document_id
    from daecore.documents.markdown_reader import read_markdown
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.store import MemoryStore
    from daecore.status.source_review import build_review
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.document_targets import document_target
    from tests._helpers.hygiene import measured_markdown

    home, root = source_home
    texts = {'docs/index.md': 'Read [that rule](rule.md).', 'docs/rule.md': 'Keep the original.',
             'docs/note.md': 'Use the second path.'}
    with closing(connections.open_db(home / 'index.db')) as conn:
        for path, text in texts.items():
            (root / path).write_bytes(text.encode())
            write_document(conn, measured_markdown('ws-alpha', path, read_markdown(text.encode(), path)))
        conn.commit()
    path = 'docs/note.md'
    target = document_id('ws-alpha', path)
    with closing(MemoryStore(load_config())) as store:
        store.remember('The second path was chosen.', citations=(CitationInput(target, target_quote=texts[path]),),
                       corpus_resolver=lambda ref: document_target(ref, texts[path], scope='ws-alpha', path=path))
    report = build_review(workspace='Alpha')['workspaces'][0]
    assert {g['ignore_line'] for g in report['groups']} == {None, '/docs/rule.md', '/docs/index.md'}
    lines = [g['ignore_line'] for g in report['groups'] if g['ignore_line']]
    tested, = build_review(workspace='Alpha', lines=lines)['workspaces']
    assert set(tested['excluded']) == set(texts) - {path}
    assert all(g['selected_count'] == g['selected_flagged_count'] == 1 for g in report['groups'])
    files = {file['path']: file for group in report['groups'] for file in group['files']}
    assert files[path]['memory_cites'] and files[path]['has_inbound_reference']
    assert files['docs/rule.md']['has_inbound_reference'] and not files['docs/rule.md']['memory_cites']
    assert not files['docs/index.md']['has_inbound_reference']
    assert cmd_sources(SimpleNamespace(workspace='Alpha', review=True, json=False)) == 0
    body, block = capsys.readouterr().out.split('Suggested ignore patterns')
    assert 'cited by a memory' in body
    assert '--ignore LINE' in block
    assert '"/docs/index.md"' in block and '"/docs/rule.md"' in block
    assert 'note.md' not in block and '"/docs/"' not in block
    # A saved line can be wider than the suggested ones, so it names the files a memory cites.
    assert cmd_sources(SimpleNamespace(workspace='Alpha', ignore=['/docs/'], json=False)) == 0
    shown = ' '.join(capsys.readouterr().out.split())
    assert 'Daecore will no longer index 3 files' in shown and f'Saved memories cite 1 of these files — {path}' in shown


@pytest.fixture
def source_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    root = tmp_path / 'workspace'
    (root / 'docs').mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    register_workspace(WorkspaceEntry(workspace_id='ws-alpha', display_name='Alpha', root_path=str(root)))
    # The workspace discovers its files and ignores one by name.
    (home / 'daecore.toml').write_text(
        'schema_version = 2\n\n[workspace."ws-alpha".ignore]\npatterns = ["private.md"]\n', encoding='utf-8')
    # The default source view reads persisted availability; it must never
    # walk or probe these source directories to invent freshness.
    index = home / 'index.db'
    conn = connections.open_db(index)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        file_ledger.write_workspace(conn, LedgerWorkspace('ws-alpha', 'a' * 64, '[]', True))
        file_ledger.write_files(conn, [_indexed(path) for path in ('README.md', 'docs/README.md')])
        conn.commit()
    finally:
        conn.close()
    return home, root


def test_ignore_lines_use_registered_nonserving_workspaces_and_ledger_keys(source_home, tmp_path):
    from daecore.status.source_review import build_review

    home, root = source_home
    other = tmp_path / 'pending'
    other.mkdir()
    (other / 'guide.md').write_bytes(b'text')
    with (home / 'daecore.toml').open('a', encoding='utf-8') as authority:
        authority.write('\n[workspace."ws-pending"]\n')
    register_workspace(WorkspaceEntry('ws-pending', 'Pending', str(other), availability='catchup'))
    preview, = build_review(workspace='Pending', lines=['/guide.md'])['workspaces']
    assert preview['excluded'] == ['guide.md']
    assert build_review(workspace='Pending')['workspaces'] == []


def test_ignore_preview_reports_keys_for_absolute_declarations(source_home):
    from daecore.status.source_review import build_review

    home, root = source_home
    (root / 'docs/rule.md').write_bytes(b'Keep this rule.')
    with (home / 'daecore.toml').open('a', encoding='utf-8') as authority:
        authority.write(f'\n[[workspace."ws-alpha".sources]]\nname="rules"\npath="{(root/"docs").as_posix()}"\n'
                        'files=["*.md"]\n')
    scope, = build_review(workspace='Alpha', lines=['/docs/rule.md'])['workspaces']
    assert scope['kept'] == ['docs/rule.md'] and scope['excluded'] == []


def test_review_uses_the_declaration_or_ignore_line_the_current_build_would_use(source_home):
    from contextlib import closing

    from daecore.documents.markdown_reader import read_markdown
    from daecore.status.source_review import build_review
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown

    home, root = source_home
    path = 'docs/README.md'
    body = b'A short guide.'
    (root / path).write_bytes(body)
    with closing(connections.open_db(home / 'index.db')) as conn:
        write_document(conn, measured_markdown('ws-alpha', path, read_markdown(body, path)))
        conn.commit()
    def suggestion():
        group, = build_review(workspace='Alpha')['workspaces'][0]['groups']
        assert group['selected_count'] == 1
        return group
    discovered = suggestion()
    assert discovered['ignore_line'] == '/docs/README.md' and discovered['declaration'] is None
    with (home / 'daecore.toml').open('a', encoding='utf-8') as authority:
        authority.write('\n[[workspace."ws-alpha".sources]]\nname="manual"\npath="docs"\nfiles=["*.md"]\n')
    declared = suggestion()
    assert declared['ignore_line'] is None and declared['current_declaration']['name'] == 'manual'
    (root / path).unlink()
    gone, = build_review(workspace='Alpha')['workspaces'][0]['groups']
    assert gone['selected_count'] == 0 and gone['declaration'] is None and gone['ignore_line'] is None


def test_review_finds_a_citation_to_a_linked_projects_original_document(source_home):
    from contextlib import closing

    from daecore.config import load_config
    from daecore.documents.identity import document_id
    from daecore.documents.markdown_reader import read_markdown
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.store import MemoryStore
    from daecore.status.source_review import build_review
    from daecore.storage.index.document_writers import write_document
    from daecore.workspace.project_links import ProjectDescriptor
    from daecore.workspace.registry import Registry, load_registry
    from tests._helpers.document_targets import document_target
    from tests._helpers.hygiene import measured_markdown

    home, root = source_home
    old = WorkspaceEntry('ws-old', 'Alpha', str(root.parent / 'previous'))
    registry = load_registry()
    local, = registry.workspaces
    path, text = 'docs/guide.md', 'Keep the original.'
    (root / path).write_bytes(text.encode())
    with closing(connections.open_db(home / 'index.db')) as conn:
        write_document(conn, measured_markdown(local.workspace_id, path, read_markdown(text.encode(), path)))
        conn.commit()
    with closing(MemoryStore(load_config())) as store:
        store.update_project(Registry((old,)), ProjectDescriptor.local(old, None))
        target = document_id(old.workspace_id, path)
        store.remember('The original guide explains the decision.', citations=(CitationInput(target, target_quote=text),),
                       corpus_resolver=lambda ref: document_target(ref, text, scope=old.workspace_id, path=path))
        store.update_project(Registry(), ProjectDescriptor.local(old, None), removed=True)
        store.update_project(registry, ProjectDescriptor.local(local, None),
                             accepted=store.database.project_view(registry).offers(local, None))
    group, = build_review(workspace='Alpha')['workspaces'][0]['groups']
    reviewed, = group['files']
    assert reviewed['memory_cites'] and reviewed['has_inbound_reference']


def test_one_bad_workspace_leaves_other_health_counts_readable(source_home):
    from contextlib import closing
    from types import SimpleNamespace

    from daecore.documents.markdown_reader import read_markdown
    from daecore.server.review_health import ReviewHealth
    from daecore.storage.index.document_writers import write_document
    from tests._helpers.hygiene import measured_markdown

    home, root = source_home
    register_workspace(WorkspaceEntry('ws-other', 'Other', str(root.parent / 'other')))
    with closing(connections.open_db(home / 'index.db')) as conn:
        for ws in ('ws-alpha', 'ws-other'):
            doc = measured_markdown(ws, 'guide.md', read_markdown(b'Short guide.', 'guide.md'))
            write_document(conn, doc)
        conn.execute("UPDATE document_hygiene SET features='{}' WHERE document_id=?", (doc.id,))
        conn.commit()
    pending = []
    ctx = SimpleNamespace(config=lambda: SimpleNamespace(index_path=home/'index.db'),
                          run_background=lambda name, task: pending.append(task) is None)
    observer = ReviewHealth()
    observer.observe(ctx)
    pending.pop()()
    report = observer.observe(ctx)
    assert report['flagged_files'] == {'ws-alpha': 1}
    assert report['workspace_errors'] == {'ws-other': 'KeyError'} and report['retry_at']



def test_decoder_pause_has_one_finding_and_keeps_individual_file_failures_visible(source_home):
    from contextlib import closing
    from types import SimpleNamespace

    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.document_extraction.level import RuntimeLevel, protections
    from daecore.retrieval.assurance_provider.workspace_checks import (
        FILE_CHECK,
        WorkspaceLedgerProvider,
    )
    from daecore.runtime_enrollment import enroll_runtime
    from daecore.security.key_material import home_identity, resolve_master
    from tests._helpers.runtime_targets import make_runtime_target

    home, _ = source_home
    runtime = make_runtime_target(home, 'daecore-test')
    (runtime.parent / 'current').write_text(str(runtime), encoding='utf-8')
    home_identity(home=home, create=True)
    enroll_runtime(runtime)
    store = RuntimeLevel(home, runtime)
    store.check(lambda _: {})
    config = SimpleNamespace(index_path=home / 'index.db')
    since = '2020-01-01T00:00:00Z'
    waiting = LedgerFile('ws-alpha', 'new.PDF', 'declared', 'docs', pending='read', queued_at=since)
    with closing(connections.open_db(config.index_path)) as conn:
        file_ledger.write_files(conn, [waiting, replace(waiting, source_path='docs/.pdf'),
            replace(waiting, source_path='failed.pdf', attempt_cause='decoder_start', attempted_at=since, attempt_count=1),
            replace(_indexed('kept.html'), pending='read', queued_at=since)])
        conn.commit()
    report = build_sources_snapshot(workspace='Alpha', include_all=True)
    entries = {row['source_path']: row for row in report['sources'][0]['decisions']['entries']}
    assert not entries['new.PDF']['needs_attention'] and not entries['kept.html']['needs_attention']
    assert entries['docs/.pdf']['needs_attention'] and entries['failed.pdf']['needs_attention']
    health = build_builtin_catalog().health_contracts[f'{FILE_CHECK}.health']
    provider = WorkspaceLedgerProvider(FILE_CHECK, config, resolve_master(home=home, config=config).key)
    assert provider.observe(health).counts['overdue_files'] == 2
    store.check(lambda _: dict.fromkeys(protections(sys.platform), 'denied'))
    assert provider.observe(health).counts['overdue_files'] == 4


def test_path_rules_use_cwd_or_explicit_root_without_requiring_file_existence(source_home):
    _, root = source_home
    local = build_sources_snapshot(source_path='README.md', cwd=root / 'docs')
    explicit = build_sources_snapshot(workspace='Alpha', source_path='README.md', cwd=root / 'docs')
    absolute = build_sources_snapshot(workspace='Alpha', source_path=str(root / 'docs/README.md'))
    assert local['scope']['path'] == absolute['scope']['path'] == 'docs/README.md'
    assert explicit['scope']['path'] == 'README.md'
    for result in (local, explicit, absolute):
        assert result['complete']
        decisions = result['sources'][0]['decisions']
        assert {row['source_path'] for row in decisions['entries']} == {result['scope']['path']}
        assert [row['source_name'] for row in decisions['entries']] == ['docs']


@pytest.mark.parametrize('kwargs', [
    {'workspace': 'Alpha', 'source_path': '../escape.md'},
    {'source_path': 'README.md'},
    {'include_all': True},
])
def test_invalid_selection_never_opens_the_index(source_home, tmp_path, kwargs, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('invalid scope reached the encrypted index')

    monkeypatch.setattr(connections, 'open_db_readonly', forbidden)
    with pytest.raises((SourceSelectionError, ValueError)):
        build_sources_snapshot(cwd=tmp_path, **kwargs)


def test_ambiguous_workspace_is_not_chosen_by_name(source_home, tmp_path):
    register_workspace(WorkspaceEntry(workspace_id='ws-other', display_name='Alpha', root_path=str(tmp_path / 'other')))
    with pytest.raises(ValueError, match='matches 2 workspaces'):
        build_sources_snapshot(workspace='Alpha')


def test_workspace_move_between_selection_and_observation_refuses_old_path(source_home, monkeypatch, tmp_path):
    from daecore.sync.snapshot import load_source_snapshot

    def moved():
        register_workspace(WorkspaceEntry(workspace_id='ws-alpha', display_name='Alpha',
                                          root_path=str(tmp_path / 'moved')))
        return load_source_snapshot()

    monkeypatch.setattr('daecore.status.sources.load_source_snapshot', moved)
    with pytest.raises(RuntimeError, match='registration changed'):
        build_sources_snapshot(workspace='Alpha', source_path='README.md')


def test_ignored_files_have_no_stored_decision_and_their_live_eligibility_explains_why(source_home):
    _, root = source_home
    overview = build_sources_snapshot(cwd=root)
    assert overview['scope']['workspace_id'] is None
    assert overview['sources'][0]['decisions']['entries'] == []
    complete = build_sources_snapshot(workspace='Alpha', include_all=True)
    assert not complete['needs_action']
    assert not any(row['needs_attention'] for row in complete['sources'][0]['decisions']['entries'])
    assert {item['source_path'] for item in complete['sources'][0]['decisions']['entries']} == {'README.md', 'docs/README.md'}
    (root / 'private.md').write_text('ignored', encoding='utf-8')
    ignored = build_sources_snapshot(workspace='Alpha', source_path='private.md')['sources'][0]
    assert not ignored['decisions']['entries'] and 'ignore' in ignored['eligibility']['reason']


def test_human_sources_preserves_the_saved_sync_policy(source_home, capsys):
    from daecore.cli.commands.sources import render_sources

    payload = build_sources_snapshot()
    for automatic, expected in ((True, 'on'), (False, 'off'), (None, 'unavailable')):
        payload['policy']['automatic'] = automatic
        render_sources(payload)
        closing = capsys.readouterr().out.strip().splitlines()[-1]
        # The closing line carries the sync setting beside what is connected.
        assert f'automatic sync {expected}' in closing and '1 workspace' in closing


def _row(kind, family, display, **changes):
    return {'kind': kind, 'family': family, 'display_attribution': display, 'source_ref': f'{family}:{display}@1a2b',
            'source_id': changes.get('workspace_id') or f'{family}:{display}',
            'consent': 'consented' if kind == 'native' else 'not_applicable', 'enabled': 'enabled',
            'availability': 'available', 'lifecycle': 'current', 'paths': [f'C:/data/{display}'],
            'imported_count': None, 'indexed_count': None, 'searchable_files': None, 'repair': None,
            'decisions': None, 'decisions_error': None, **changes}


def test_two_connections_in_one_workspace_show_what_a_command_calls_them(capsys):
    from daecore.cli.commands.sources import render_sources

    rows = [_row('native', 'claude', 'work', source_id=name, source_ref=f'claude:{name}@1a2b', imported_count=count)
            for name, count in (('one', 3), ('two', 4))]
    rows.append(_row('native', 'codex', 'Codex', imported_count=5))

    render_sources({'policy': {'automatic': True}, 'sources': rows, 'sections': {}, 'scope': {'workspace_id': None},
                    'watcher': None, 'pending_unknown': False, 'complete': True, 'needs_action': False})

    lines = [' '.join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert 'Claude Code · work · claude:one@1a2b 3 memories' in lines
    assert 'Claude Code · work · claude:two@1a2b 4 memories' in lines
    assert 'Codex 5 memories' in lines


def test_sources_name_each_source_plainly_and_keep_ids_for_commands(capsys):
    from pathlib import Path

    from daecore.cli.commands.sources import render_sources

    rows = [_row('corpus', 'workspace', 'Atlas', searchable_files=124, indexed_count=986,
                 decisions={'summary': {}, 'entry_scope': 'attention', 'empty_files': 0, 'entries': [], 'entries_truncated': False}),
            _row('native', 'claude', 'Atlas', imported_count=424),
            _row('native', 'codex', 'Codex', imported_count=309),
            _row('native', 'claude', 'Claude Code', consent='unconsented', enabled='disabled', lifecycle='available',
                 repair='daecore sync connect claude:unregistered@08a8ee61')]
    payload = {'policy': {'automatic': True}, 'sources': rows, 'sections': {}, 'scope': {'workspace_id': None},
               'watcher': None, 'pending_unknown': False, 'complete': True, 'needs_action': False}
    render_sources(payload)
    out = capsys.readouterr().out
    # The names are longer than a screen's usual label column, so they set one column for both groups.
    assert len({line.index(count) for count in ('124 searchable', '424 memories', '309 memories')
                for line in out.splitlines() if count in line}) == 1
    plain = ' '.join(out.split())
    # A connected source says only its counts; a state shows when it is something else.
    assert 'Atlas 124 searchable files · 986 passages' in plain and 'connected ·' not in plain
    assert 'Claude Code · Atlas 424 memories' in plain and 'Codex 309 memories' in plain
    # A folder nobody connected is one quiet line, not a demand for approval.
    assert '1 more Claude Code memory folder found, not connected' in plain
    assert '@' not in plain
    assert 'automatic sync on · 1 workspace · 2 agent memory sources' in plain
    render_sources(payload, verbose=True)
    detailed = ' '.join(capsys.readouterr().out.split())
    assert f"986 passages · {Path('C:/data/Atlas')}" in detailed and str(Path('C:/data/Codex')) in detailed
    assert 'reference: claude:Atlas@1a2b' in detailed  # what sync disconnect takes
    assert 'connect: daecore sync connect claude:unregistered@08a8ee61' in detailed


def test_each_workspace_lists_its_files_under_its_own_name(capsys):
    from daecore.cli.commands.sources import render_sources

    left_out = {'source_path': 'big.pdf', 'kind': 'file', 'state': 'left_out', 'since': None, 'cause': 'too large',
                'notes': {}, 'read_notes': [], 'pending': None, 'fix': 'Split the file into smaller files.',
                'passage_count': None, 'needs_attention': True}
    attention = {'summary': {}, 'entry_scope': 'attention', 'empty_files': 0, 'entries_truncated': False}
    rows = [_row('corpus', 'workspace', 'Atlas', searchable_files=3, indexed_count=9, suggestions={'copy': 2},
                 decisions={**attention, 'entries': []}),
            _row('corpus', 'workspace', 'Remit', searchable_files=5, indexed_count=20, suggestions={},
                 decisions={**attention, 'entries': [left_out]})]
    render_sources({'policy': {'automatic': True}, 'sources': rows, 'sections': {}, 'scope': {'workspace_id': None},
                    'watcher': None, 'pending_unknown': False, 'complete': True, 'needs_action': True})
    lines = capsys.readouterr().out.splitlines()
    # One group holds every workspace; each one's files follow under its name, never a shared heading.
    assert lines.count('Workspaces') == 1 and 'Needs attention' not in lines
    atlas, remit = lines.index('Files in Atlas'), lines.index('Files in Remit')
    assert atlas < [n for n, line in enumerate(lines) if 'Suggestions' in line][0] < remit
    assert remit < [n for n, line in enumerate(lines) if 'big.pdf' in line][0]


def test_workspaces_with_the_same_name_are_told_apart(capsys):
    from daecore.cli.commands.sources import render_sources
    from daecore.workspace.identity import qualified_name

    attention = {'summary': {}, 'entry_scope': 'attention', 'empty_files': 2, 'entries': [], 'entries_truncated': False}
    rows = [_row('corpus', 'workspace', 'Atlas', workspace_id=f'ws-{n}', searchable_files=1, indexed_count=1,
                 decisions=attention) for n in ('one', 'two')]
    render_sources({'policy': {'automatic': True}, 'sources': rows, 'sections': {}, 'scope': {'workspace_id': None},
                    'watcher': None, 'pending_unknown': False, 'complete': True, 'needs_action': False})
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    # As `add` prints a name another workspace shares, so each one's files sit under the right heading.
    for workspace_id in ('ws-one', 'ws-two'):
        name = qualified_name('Atlas', workspace_id)
        assert f'Files in {name}' in lines and any(line.startswith(f'{name} ') for line in lines)


def test_an_unreadable_part_is_told_once_where_it_belongs(capsys):
    from daecore.cli.commands.sources import render_sources

    sections = {'workspaces': {'complete': False, 'error': 'registry file is damaged'},
                'consent': {'complete': False, 'error': 'consent ledger unreadable'},
                'watcher': {'complete': False, 'error': 'service did not answer'}}
    render_sources({'policy': {'automatic': None}, 'sources': [], 'sections': sections,
                    'scope': {'workspace_id': None}, 'watcher': None, 'pending_unknown': False,
                    'complete': False, 'needs_action': False})
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    workspaces, memory = lines.index('Workspaces'), lines.index('Agent memory')
    assert lines[workspaces + 1] == '▲ Workspace list unavailable — registry file is damaged'
    assert lines[memory + 1] == '▲ Agent memory connections unavailable — consent ledger unreadable'
    # What no group owns comes before the groups.
    assert lines.index('▲ Live updates unavailable — service did not answer') < workspaces
    assert not any('Source list unavailable' in line or 'None' in line for line in lines)


def test_a_file_listing_shows_no_agent_memory_and_live_updates_keep_their_heading(source_home, capsys):
    from daecore.cli.commands.sources import render_sources

    payload = build_sources_snapshot(workspace='Alpha', include_all=True)
    assert all(row['kind'] == 'corpus' for row in payload['sources'])
    payload['pending_unknown'] = True
    render_sources(payload)
    lines = capsys.readouterr().out.splitlines()
    # The listing reads no agent memory, so it claims none.
    assert 'Agent memory' not in lines and 'agent memory source' not in lines[-1]
    assert lines.index('Live updates') < [n for n, line in enumerate(lines) if 'Pending updates' in line][0]
    payload = build_sources_snapshot()
    payload['pending_unknown'] = True
    render_sources(payload)
    lines = capsys.readouterr().out.splitlines()
    assert lines.index('Live updates') == [n for n, line in enumerate(lines) if 'Pending updates' in line][0] - 1


def test_sources_say_when_a_missing_folder_leaves(capsys):
    from daecore.cli.commands.sources import render_sources

    gone = [{'path': 'C:/data/memory', 'leaves_at': 1792637520.0}]
    payload = {
        'sources': [_row('native', 'claude', 'One', lifecycle='missing', availability='unavailable',
                         missing_folders=gone),
                    _row('native', 'codex', 'Two', missing_folders=gone)],
        'sections': {}, 'scope': {'workspace_id': None}, 'watcher': {}, 'pending_unknown': False,
        'policy': {'automatic': True}, 'complete': True, 'needs_action': False,
    }

    render_sources(payload)
    brief = capsys.readouterr().out
    render_sources(payload, verbose=True)
    verbose = capsys.readouterr().out

    assert 'folder missing' in brief and '1 folder missing' in brief
    assert 'leaves after' not in brief
    assert verbose.count('its memory leaves after') == 2


def test_scoped_unreadable_registry_is_a_failure_not_bad_user_input(source_home, capsys):
    from argparse import Namespace

    from daecore.cli.commands.sources import cmd_sources
    from daecore.workspace.registry import registry_path

    registry_path().write_text('{broken', encoding='utf-8')
    assert cmd_sources(Namespace(workspace='Alpha', json=True)) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload['ok'] is False
    assert payload.get('code') != 'source_selection'


@pytest.mark.parametrize('section', ['policy', 'consent', 'discovery'])
@pytest.mark.parametrize('payload', [
    b'\xff', b'[' * 12000 + b']' * 12000, b'{"schema_version":true,"automatic":true}',
], ids=['encoding', 'nesting', 'boolean_schema'])
def test_corrupt_source_authorities_keep_independent_evidence_and_recover(source_home, section, payload):
    from daecore.daemon.sync_policy import sync_policy_path
    from daecore.memory.consent import consent_path
    from daecore.sync.discovery import discovery_path

    path = {'policy': sync_policy_path, 'consent': consent_path, 'discovery': discovery_path}[section]()
    path.write_bytes(payload)
    broken = build_sources_snapshot()
    assert broken['complete'] is False and broken['sections'][section]['complete'] is False
    assert broken['sections']['workspaces']['complete']
    assert broken['sources'][0]['decisions']['summary']['walk_complete'] is True
    path.unlink()
    assert build_sources_snapshot()['complete']


def test_invalid_consent_lifecycle_stays_within_the_consent_error_boundary(source_home):
    from daecore.memory.consent import (
        CONSENT_SCHEMA_VERSION,
        NativeConsentError,
        consent_path,
        consent_state,
    )
    from tests._helpers.records import source_id_fixture

    root = str(source_home[1])
    entry = {
        'consent_key': 'imported:codex', 'source_id': source_id_fixture(), 'source_ref': 'codex',
        'kind': 'codex', 'enabled': True, 'lifecycle': [], 'workspace_id': None,
        'source_paths': [root], 'source_segments': {root: ''},
        'consented_at': '2026-10-11T00:00:00Z', 'updated_at': '2026-10-11T00:00:00Z',
    }
    consent_path().write_text(json.dumps({'schema_version': CONSENT_SCHEMA_VERSION, 'sources': [entry]}), encoding='utf-8')
    with pytest.raises(NativeConsentError, match='invalid lifecycle'):
        consent_state()
    result = build_sources_snapshot()
    assert not result['complete'] and result['sections']['workspaces']['complete']


def test_selected_sources_do_not_inherit_another_workspaces_fault(source_home):
    register_workspace(WorkspaceEntry(workspace_id='ws-beta', display_name='Beta',
                               root_path=str(source_home[1].parent / 'other'), availability='missing'))
    healthy = build_sources_snapshot(workspace='Alpha')
    failed = build_sources_snapshot(workspace='Beta')
    assert healthy['complete'] and not healthy['needs_action']
    assert failed['needs_action']
    assert {row['source_id'] for row in healthy['sources']} == {'ws-alpha'}
    assert healthy['watcher_scope'] == 'installation'


def test_explicit_workspace_does_not_resolve_an_irrelevant_cwd(source_home, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('an explicit workspace overview must not resolve cwd')

    monkeypatch.setattr('daecore.filesystem_walk.resolved_logical_path', forbidden)
    assert build_sources_snapshot(workspace='Alpha')['complete']


def test_attention_is_bounded_and_full_listing_keeps_every_decision(source_home):
    home, _ = source_home
    conn = connections.open_db(home / 'index.db')
    try:
        file_ledger.write_files(conn, [LedgerFile('ws-alpha', f'unreadable-{n:02d}.md', 'declared', 'docs',
                                                  attempt_cause='unreadable', attempt_count=1, attempted_at='2026-01-01')
                                       for n in range(55)])
        conn.commit()
    finally:
        conn.close()
    overview = build_sources_snapshot(workspace='Alpha')
    decisions = overview['sources'][0]['decisions']
    assert overview['needs_action'] and decisions['entries_truncated']
    assert len(decisions['entries']) == 10
    assert decisions['remaining'] == 45
    all_decisions = build_sources_snapshot(workspace='Alpha', include_all=True)['sources'][0]['decisions']
    assert not all_decisions['entries_truncated'] and len(all_decisions['entries']) == 57


def test_empty_files_have_one_count_outside_the_ten_rows(source_home, capsys):
    from argparse import Namespace
    from contextlib import closing

    from daecore.cli.commands.sources import cmd_sources
    from daecore.file_status import warning_parameters
    from daecore.time_utils import utc_now

    home, _ = source_home
    with closing(connections.open_db(home / 'index.db')) as conn:
        file_ledger.write_files(conn, [
            LedgerFile('ws-alpha', f'empty-{i}.md', 'discovered', None, verdict='left_out',
                       reason='empty', verdict_reader='markdown') for i in range(13)] + [
            LedgerFile('ws-alpha', f'new-{i}.md', 'discovered', None, pending='read',
                       queued_at='2020-01-01T00:00:00Z') for i in range(11)])
        conn.commit()
        assert file_ledger.file_warning_counts(conn, ('ws-alpha',), **warning_parameters(utc_now())) == {
            'fixable_files': 0, 'overdue_files': 11,
        }
    report = build_sources_snapshot(workspace='Alpha')['sources'][0]['decisions']
    assert len(report['entries']) == 10 and all(row['state'] == 'not_indexed_yet' for row in report['entries'])
    assert (report['remaining'], report['empty_files'], report['state_counts']['left_out']) == (1, 13, 13)
    assert cmd_sources(Namespace(workspace='Alpha')) == 3
    human = capsys.readouterr().out
    assert human.count('13 empty files left out') == 1 and 'empty-' not in human
    assert cmd_sources(Namespace(workspace='Alpha', path='empty-4.md', json=True)) == 0
    entry, = json.loads(capsys.readouterr().out)['sources'][0]['decisions']['entries']
    assert (entry['source_path'], entry['reason'], entry['needs_attention']) == ('empty-4.md', 'empty', False)


@pytest.mark.parametrize('kind,age,warns', [
    ('not_indexed_yet', 24, False), ('not_indexed_yet', 25, True), ('out_of_date', 25, True),
    ('indexed', 24, False), ('indexed', 25, True), ('malformed', 1, True), ('empty', 25, False),
    ('folder', 23, False), ('folder', 24, False), ('folder', 25, True),
])
def test_doctor_and_sources_apply_the_same_file_and_folder_warnings(source_home, monkeypatch, capsys, kind, age, warns):
    from argparse import Namespace
    from contextlib import closing
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.cli.commands.doctor import cmd_doctor
    from daecore.cli.commands.sources import cmd_sources
    from daecore.doctor.contracts import doctor_verdict
    from daecore.retrieval.assurance_provider.workspace_checks import (
        FILE_CHECK,
        FOLDER_CHECK,
        WorkspaceLedgerProvider,
    )
    from daecore.security.key_material import resolve_master
    from tests._helpers.doctor import doctor_result

    home, _ = source_home
    now = datetime(2026, 11, 27, 15, 30, tzinfo=UTC)
    since = (now - timedelta(hours=age)).isoformat()
    monkeypatch.setattr('daecore.status.sources.utc_now', lambda: now)
    config = SimpleNamespace(index_path=home / 'index.db')
    with closing(connections.open_db(config.index_path)) as conn:
        if kind == 'folder':
            file_ledger.write_workspace(conn, LedgerWorkspace('ws-alpha', 'a' * 64, '[]', False, walk_error='PermissionError',
                                                              unlisted_folders=_failed_folders({'private': since})))
        else:
            row = LedgerFile('ws-alpha', 'changed.md', 'discovered', None)
            if kind in ('indexed', 'out_of_date'):
                row = replace(_indexed('changed.md'), pending='read', queued_at=since)
                if kind == 'out_of_date':
                    row = replace(row, attempt_cause='locked', attempted_at=since, attempt_count=1)
            elif kind == 'not_indexed_yet':
                row = replace(row, pending='read', queued_at=since)
            else:
                row = replace(row, verdict='left_out', reason=kind, verdict_reader='text')
            file_ledger.write_files(conn, [row])
        conn.commit()
    assert cmd_sources(Namespace(workspace='Alpha', json=True)) == (3 if warns else 0)
    report = json.loads(capsys.readouterr().out)
    assert report['complete'] and report['needs_action'] is warns
    if kind == 'folder':
        assert report['sections']['file_decisions']['complete'] and report['sources'][0]['decisions_error'] is None
        assert cmd_sources(Namespace(workspace='Alpha')) == (3 if warns else 0)
        screen = capsys.readouterr().out
        assert 'cannot list this folder' in screen and 'PermissionError' not in screen

    stem = FOLDER_CHECK if kind == 'folder' else FILE_CHECK
    health = build_builtin_catalog().health_contracts[f'{stem}.health']
    key = resolve_master(home=home, config=config).key
    evidence = WorkspaceLedgerProvider(stem, config, key, clock=lambda: now).observe(health)
    assert evidence.counts == (dict(unlisted_folders=1, overdue_folders=int(warns)) if kind == 'folder' else
                               dict(fixable_files=int(kind == 'malformed'), overdue_files=int(warns and kind != 'malformed')))
    checks = [replace(check, verdict=doctor_verdict(evidence.verdict), reason_code=evidence.reason_code,
                      counts=evidence.counts) if check.check_id == health.health_id else check
              for area in doctor_result().areas for check in area.checks]
    result = doctor_result(checks=checks)
    monkeypatch.setattr('daecore.status.snapshot.setup_absent', lambda: False)
    monkeypatch.setattr('daecore.doctor.session.run_doctor', lambda **_: result)
    assert cmd_doctor(Namespace(json=False)) == (3 if warns else 0)
    if kind == 'folder':
        assert '1 folder Daecore cannot list' in capsys.readouterr().out


@pytest.mark.parametrize('age_hours', [23, 24, 25])
@pytest.mark.parametrize('state', ['out_of_date', 'not_indexed_yet'])
def test_files_out_of_date_or_not_yet_indexed_warn_only_after_a_day(source_home, age_hours, state, capsys, monkeypatch):
    from argparse import Namespace
    from contextlib import closing
    from datetime import UTC, datetime, timedelta

    from daecore import exit_codes
    from daecore.cli.commands.sources import cmd_sources

    now = datetime.now(UTC)
    monkeypatch.setattr('daecore.status.sources.utc_now', lambda: now)
    queued = (now - timedelta(hours=age_hours)).isoformat()
    with closing(connections.open_db(source_home[0] / 'index.db')) as conn:
        # Enough fresh rows sort before this file to fill the default list.
        recent = [LedgerFile('ws-alpha', f'a{n:02}.md', 'discovered', pending='read', queued_at=now.isoformat())
                  for n in range(51)]
        if state == 'out_of_date':
            waiting = replace(_indexed('waiting.md'), attempt_cause='input_unreadable', attempt_count=2,
                              attempted_at=now.isoformat())
        else:
            waiting = LedgerFile('ws-alpha', 'waiting.md', 'declared', 'docs')
        file_ledger.write_files(conn, [*recent, replace(waiting, pending='read', queued_at=queued)])
        conn.commit()

    warn = age_hours > 24
    expected = exit_codes.DRIFT if warn else exit_codes.OK
    for mode in ({}, {'all': True}, {'path': 'waiting.md'}):
        assert cmd_sources(Namespace(workspace='Alpha', json=True, **mode)) == expected
        report = json.loads(capsys.readouterr().out)
        assert report['needs_action'] is warn
        entries = report['sources'][0]['decisions']['entries']
        assert entries and any(item['needs_attention'] for item in entries) is warn
    item, = build_sources_snapshot(workspace='Alpha', source_path='waiting.md')['sources'][0]['decisions']['entries']
    assert (item['state'], item['queued_at'], item['since']) == (state, queued, queued)
    assert item['passage_count'] == (1 if state == 'out_of_date' else None)


def test_paths_and_status_read_the_same_file_states_even_without_searchable_passages(source_home, monkeypatch, capsys):
    from argparse import Namespace
    from contextlib import closing

    from daecore.cli.commands.sources import cmd_sources
    from daecore.cli.commands.status import command as status
    from daecore.status.snapshot import build_status_snapshot

    home, root = source_home
    queued = '2026-01-04T09:00:00Z'
    rows = [
        replace(_indexed('notes.md'), notes='{"recovered":"Repaired a damaged page."}'),
        replace(_indexed('records.md'), notes='{"skipped_records":2}'),
        replace(_indexed('history.md'), pending='read', queued_at=queued, attempt_cause='input_unreadable',
                attempted_at=queued, attempt_count=1),
        LedgerFile('ws-alpha', 'arrival.md', 'discovered', None, pending='read', queued_at=queued),
        LedgerFile('ws-alpha', 'large.md', 'discovered', None, verdict='left_out', verdict_reader='text',
                   reason='file_limit', detail='Document exceeds the size limit.'),
    ]
    with closing(connections.open_db(home / 'index.db')) as conn:
        file_ledger.write_files(conn, rows)
        conn.commit()
    for row, state, phrase, exit_code in zip(
        rows, ('indexed', 'indexed', 'out_of_date', 'not_indexed_yet', 'left_out'),
        ('Repaired a damaged page.', '2 records not indexed', 'search uses the previous version', 'queued since',
         'Split the file'), (0, 0, 3, 3, 3), strict=True,
    ):
        (root / row.source_path).write_text('a file', encoding='utf-8')
        args = Namespace(workspace='Alpha', path=row.source_path)
        assert cmd_sources(args) == exit_code
        shown = ' '.join(capsys.readouterr().out.split())
        assert state.replace('_', ' ') in shown.lower() and phrase in shown
        if row.queued_at:
            assert 'since' in shown
        if row.attempt_cause:
            # A stored cause code is shown as words, never as the code.
            assert 'cannot open the file' in shown and 'input_unreadable' not in shown
        args.json = True
        assert cmd_sources(args) == exit_code
        result = json.loads(capsys.readouterr().out)
        assert result['schema_version'] == 7
        item, = result['sources'][0]['decisions']['entries']
        assert (item['kind'], item['state'], item['source_path']) == ('file', state, row.source_path)
        if row.notes:
            assert item['read_notes'] == (['recovered'] if row.source_path == 'notes.md' else ['partial'])
    overview = build_sources_snapshot(workspace='Alpha')['sources'][0]['decisions']
    snapshot = build_status_snapshot(requested_root=root)
    inventory = snapshot.inventory['corpus']['data']
    assert inventory['files'] == 0
    assert overview['state_counts'] == inventory['workspaces'][0]['state_counts'] == {
        'indexed': 4, 'out_of_date': 1, 'not_indexed_yet': 1, 'left_out': 1,
    }
    monkeypatch.setattr(status, 'build_status_snapshot', lambda *, recent_returns: snapshot)
    assert status.cmd_status(Namespace()) == 0
    rendered = ' '.join(capsys.readouterr().out.split())
    assert all(label in rendered for label in ('1 out of date', '1 not indexed yet', '1 left out'))


def test_unlisted_folders_and_files_share_ten_places_with_their_exact_remainder(source_home, capsys, monkeypatch):
    from argparse import Namespace
    from contextlib import closing
    from datetime import datetime

    from daecore.cli.commands.sources import cmd_sources

    since = '2026-01-04T09:00:00Z'
    monkeypatch.setattr('daecore.status.sources.utc_now', lambda: datetime.fromisoformat('2026-01-04T12:00:00Z'))
    folders = {f'archive/{i:02d}': since for i in range(12)}
    with closing(connections.open_db(source_home[0] / 'index.db')) as conn:
        file_ledger.write_workspace(conn, LedgerWorkspace('ws-alpha', 'a' * 64, '[]', False,
                                                         unlisted_folders=_failed_folders(folders)))
        file_ledger.write_files(conn, [LedgerFile('ws-alpha', 'z.pdf', 'discovered', None, verdict='left_out',
                                                  verdict_reader='pdf', reason='malformed')])
        conn.commit()
    # The last walk was incomplete even though the command can report what it found.
    assert cmd_sources(Namespace(workspace='Alpha', json=True)) == 3
    report = json.loads(capsys.readouterr().out)
    assert report['needs_action']
    decisions = report['sources'][0]['decisions']
    assert len(decisions['entries']) == 10 and decisions['remaining'] == 3
    file, *unlisted = decisions['entries']
    assert file['source_path'] == 'z.pdf' and file['needs_attention']
    assert [entry['source_path'] for entry in unlisted] == sorted(folders)[:9]
    for entry in unlisted:
        assert entry['kind'] == 'folder' and entry['since'] and not entry['needs_attention']
    assert cmd_sources(Namespace(workspace='Alpha')) == 3
    shown = ' '.join(capsys.readouterr().out.split())
    assert 'cannot list this folder since' in shown and '3 more' in shown


def test_path_reports_the_winning_ignore_pattern_including_the_folder_it_pruned(source_home):
    _, root = source_home
    (root / '.git').mkdir()
    (root / '.git/HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (root / '.gitignore').write_text('*.md\n', encoding='utf-8')
    (root / 'docs/.gitignore').write_text('!*.md\nraw/\n', encoding='utf-8')
    (root / 'docs/raw').mkdir()
    for path in ('docs/raw/data.md', 'docs/private.md', 'docs/visible.md'):
        (root / path).write_text('content', encoding='utf-8')
    for path, source, pattern, matched in (
        ('docs/raw', str(root / 'docs/.gitignore'), 'raw/', 'docs/raw'),
        ('docs/raw/data.md', str(root / 'docs/.gitignore'), 'raw/', 'docs/raw'),
        ('docs/private.md', 'daecore.toml', 'private.md', 'docs/private.md'),
    ):
        observed = build_sources_snapshot(workspace='Alpha', source_path=path)['sources'][0]
        assert observed['decisions']['entries'] == []
        assert observed['eligibility']['state'] == 'ignored'
        assert observed['eligibility']['ignore_rule'] == dict(source=source, pattern=pattern, path=matched)
    eligible = build_sources_snapshot(workspace='Alpha', source_path='docs/visible.md')['sources'][0]['eligibility']
    assert eligible['lane'] == 'discovered' and 'ignore_rule' not in eligible


def test_an_ignored_folder_in_a_workspace_awaiting_build_names_its_rule(source_home, tmp_path):
    home, _ = source_home
    root = tmp_path / 'first-build'
    (root / 'docs').mkdir(parents=True)
    with (home / 'daecore.toml').open('a', encoding='utf-8') as authority:
        authority.write('\n[workspace."ws-new".ignore]\npatterns=["/docs/"]\n')
    register_workspace(WorkspaceEntry('ws-new', 'New', str(root), availability='catchup'))
    row, = build_sources_snapshot(workspace='New', source_path='docs')['sources']
    assert 'path_unavailable' not in row and row['decisions'] is None
    assert row['eligibility']['ignore_rule'] == {'pattern': '/docs/', 'source': 'daecore.toml', 'path': 'docs'}


def test_only_a_held_loss_lists_among_indexed_files_queued_under_a_day(source_home, capsys):
    from argparse import Namespace
    from contextlib import closing
    from datetime import UTC, datetime, timedelta

    from daecore.cli.commands.sources import cmd_sources

    queued = (datetime.now(UTC) - timedelta(hours=23)).replace(microsecond=0).isoformat()
    with closing(connections.open_db(source_home[0] / 'index.db')) as conn:
        marks = {'edit.md': 'read', 'gone.md': 'withdraw', 'unseen.md': 'confirm', 'held.md': 'held'}
        # A burst fills a whole page before the held path in alphabetical order.
        burst = {f'branch-{n:02}.md': 'read' for n in range(12)}
        queued_files = burst | marks
        file_ledger.write_files(conn, [_indexed(path) for path in queued_files])
        file_ledger.mark(conn, 'ws-alpha', queued_files, queued)
        conn.commit()
    assert cmd_sources(Namespace(workspace='Alpha', json=True)) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['complete'] and not report['needs_action']
    decisions = report['sources'][0]['decisions']
    assert decisions['remaining'] == 0
    held, = decisions['entries']
    assert (held['source_path'], held['pending'], held['state'], held['needs_attention']) == (
        'held.md', 'held', 'indexed', False)
    assert cmd_sources(Namespace(workspace='Alpha')) == 0
    shown = capsys.readouterr().out
    assert 'held.md' in shown and 'daecore sync' in shown and 'edit.md' not in shown
    for name, kind in marks.items():
        assert cmd_sources(Namespace(workspace='Alpha', path=name, json=True)) == 0
        item, = json.loads(capsys.readouterr().out)['sources'][0]['decisions']['entries']
        assert (item['source_path'], item['state'], item['pending'], item['needs_attention']) == (name, 'indexed', kind, False)
        assert datetime.fromisoformat(item['since']) == datetime.fromisoformat(queued)


def test_only_partial_and_recovered_read_notes_take_attention_rows(source_home):
    from contextlib import closing

    notes = {
        'drawings.docx': {'omissions': ['drawings'], 'recovered': 'Reopened document'},
        'records.json': {'skipped_records': 2},
        'records.csv': {'malformed_records': 1},
        'partial.pdf': {'partial': True},
        'recovered.pdf': {'recovered': True},
        'encoding.txt': {'replaced_count': 3, 'first_replacements': [4, 10, 18]},
        'clean.md': {'omissions': [], 'malformed_records': 0, 'skipped_records': 0, 'partial': False, 'recovered': ''},
    }
    with closing(connections.open_db(source_home[0] / 'index.db')) as conn:
        file_ledger.write_files(conn, [replace(_indexed(path), notes=json.dumps(value)) for path, value in notes.items()])
        conn.commit()

    overview = build_sources_snapshot(workspace='Alpha')
    decisions = overview['sources'][0]['decisions']
    assert overview['complete'] and not overview['needs_action'] and decisions['remaining'] == 0
    assert {row['source_path']: row['read_notes'] for row in decisions['entries']} == {
        'drawings.docx': ['partial', 'recovered'], 'records.json': ['partial'], 'records.csv': ['partial'],
        'partial.pdf': ['partial'], 'recovered.pdf': ['recovered'],
    }
    entry, = build_sources_snapshot(workspace='Alpha', source_path='encoding.txt')['sources'][0]['decisions']['entries']
    assert entry['notes'] == notes['encoding.txt'] and not entry['read_notes']


def test_path_shows_the_characters_the_decoder_replaced(source_home, capsys):
    from argparse import Namespace
    from contextlib import closing

    from daecore.cli.commands.sources import cmd_sources

    home, root = source_home
    notes = {'replaced_count': 3, 'first_replacements': [4, 10, 18]}
    with closing(connections.open_db(home / 'index.db')) as conn:
        file_ledger.write_files(conn, [replace(_indexed('encoding.txt'), notes=json.dumps(notes))])
        conn.commit()
    (root / 'encoding.txt').write_text('a file', encoding='utf-8')

    # Shown when the one file is asked about, never as a problem.
    assert cmd_sources(Namespace(workspace='Alpha', path='encoding.txt')) == 0
    shown = ' '.join(capsys.readouterr().out.split())
    assert 'indexed' in shown and '3 unreadable characters replaced' in shown and 'damaged' not in shown


def test_damaged_parts_a_reader_kept_are_named_in_one_phrase():
    from daecore.file_status import recovered_text

    assert recovered_text({'wrong width': 2, 'duplicate key': 1, 'nesting limit': 3}) == (
        '2 rows kept with the wrong number of columns; 1 repeated key kept; '
        '3 blocks past the nesting limit kept as text')
    # A reason with no words of its own is still shown, with its count.
    assert recovered_text({'a new kind of damage': 2}) == 'a new kind of damage (2)'


@pytest.mark.parametrize('kind', ['unreadable', 'malformed', 'unsupported', 'file_limit', 'not_local', 'decoder_crash',
                                  'malformed_records', 'empty', 'queued_empty', 'new_refusal'])
def test_file_attention_survives_listing_mode_and_clears_after_repair(source_home, capsys, kind):
    from argparse import Namespace

    from daecore.cli.commands.sources import cmd_sources

    parser = LedgerFile('ws-alpha', 'sample.md', 'declared', 'docs')
    if kind == 'unreadable':
        parser = replace(parser, attempt_cause=kind, attempt_count=1, attempted_at='2026-01-01')
    elif kind == 'malformed_records':
        parser = replace(_indexed('sample.md'), notes='{"malformed_records":1}')
    elif kind == 'queued_empty':
        parser = replace(parser, verdict='left_out', reason='empty', verdict_reader='markdown',
                         pending='read', queued_at='2026-01-01T00:00:00Z')
    else:
        parser = replace(parser, verdict='left_out', reason=kind, verdict_reader='markdown')
    conn = connections.open_db(source_home[0] / 'index.db')
    try:
        file_ledger.write_files(conn, [parser])
        conn.commit()
    finally:
        conn.close()
    expected = 0 if kind in {'empty', 'queued_empty', 'malformed_records', 'new_refusal'} else 3
    for extra in ({}, {'all': True}, {'path': 'sample.md'}):
        assert cmd_sources(Namespace(workspace='Alpha', json=True, **extra)) == expected
        payload = json.loads(capsys.readouterr().out)
        assert payload['complete'] and payload['needs_action'] is (expected == 3)
        entries = payload['sources'][0]['decisions']['entries']
        assert any(item['needs_attention'] for item in entries) is (expected == 3)
        if not extra and kind in {'empty', 'queued_empty'}:
            assert payload['sources'][0]['decisions']['empty_files'] == 1
            assert entries == [] and payload['sources'][0]['decisions']['remaining'] == 0
            assert cmd_sources(Namespace(workspace='Alpha')) == 0
            shown = capsys.readouterr().out
            assert '1 empty file left out' in shown and 'sample.md' not in shown
            continue
        sample = next(item for item in entries if item['source_path'] == 'sample.md')
        assert bool(sample['fix']) is (kind in {'malformed', 'unsupported', 'file_limit', 'not_local', 'decoder_crash'})
        if kind == 'malformed_records':
            assert any(item['source_path'] == 'sample.md' and item['notes'] for item in entries)
        if kind == 'new_refusal':
            assert any((item['state'], item['reason']) == ('left_out', kind) for item in entries)
        assert cmd_sources(Namespace(workspace='Alpha', **extra)) == expected
        output = capsys.readouterr().out
        if expected == 3:
            assert any('sample.md' in line and ('▲' in line or '!' in line) for line in output.splitlines())
        else:
            assert 'needs attention' not in output
    # A scoped healthy file stays healthy even when another file needs action.
    assert cmd_sources(Namespace(workspace='Alpha', path='README.md', json=True)) == 0
    capsys.readouterr()
    conn = connections.open_db(source_home[0] / 'index.db')
    try:
        file_ledger.write_files(conn, [_indexed('sample.md')])
        conn.commit()
    finally:
        conn.close()
    assert cmd_sources(Namespace(workspace='Alpha', all=True, json=True)) == 0
    assert not json.loads(capsys.readouterr().out)['needs_action']


@pytest.mark.parametrize('encoding', ['ascii', 'utf-8'])
def test_sources_decorations_follow_stream_encoding(source_home, monkeypatch, encoding):
    import io

    from daecore.cli.commands.sources import render_sources

    payload = build_sources_snapshot(workspace='Alpha', include_all=True)
    payload['watcher'] = {'corpus': {'state': 'active', 'queue_depth': 2, 'inflight': 1}}
    with io.BytesIO() as buffer, io.TextIOWrapper(buffer, encoding=encoding, errors='strict') as stream:
        with monkeypatch.context() as patch:
            patch.setattr(sys, 'stdout', stream)
            render_sources(payload, verbose=True)
        stream.flush()
        output = buffer.getvalue().decode(encoding)
    assert 'Sources' in output and 'README.md' in output
    assert ('2 queued · 1 in progress' if encoding == 'utf-8' else '2 queued - 1 in progress') in output


def test_sources_keep_each_since_value_together_in_narrow_terminal_rows(source_home, monkeypatch):
    from contextlib import closing

    from daecore import term
    from daecore.cli.commands.sources import render_sources
    from tests.term.shape import strip_ansi
    from tests.term.streams import ColorTTY

    since = '2026-11-26T11:30:00Z'
    with closing(connections.open_db(source_home[0] / 'index.db')) as conn:
        file_ledger.write_files(conn, [replace(_indexed('maps/route-review.pdf'), pending='read', queued_at=since,
                                               attempt_cause='file is locked', attempt_count=1, attempted_at=since)])
        file_ledger.write_workspace(conn, LedgerWorkspace('ws-alpha', 'a' * 64, '[]', False,
                                                          unlisted_folders=_failed_folders({'archive/scans': since})))
        conn.commit()
    snapshot = build_sources_snapshot(workspace='Alpha')
    monkeypatch.setenv('COLUMNS', '48')
    stream = ColorTTY()
    monkeypatch.setattr(sys, 'stdout', stream)
    render_sources(snapshot)
    assert strip_ansi(stream.getvalue()).count(f'since {term.format_when(since)}') == 2


@pytest.mark.parametrize('argv', [['sync', 'status'], ['reports', 'sources']])
def test_retired_source_routes_refuse_before_work(monkeypatch, argv):
    monkeypatch.setattr(sys, 'argv', ['daecore', *argv])
    monkeypatch.setattr('daecore.cli.handlers.LazyHandler.__call__',
                        lambda *args: pytest.fail('retired route reached a handler'))
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2


def test_sources_json_shows_its_times_in_local_time(monkeypatch, capsys):
    from argparse import Namespace
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.cli.commands import sources as command
    from daecore.local_zone import tzinfo_zone

    at = '2026-10-22T02:52:00+00:00'
    observed = {
        'complete': True, 'needs_action': False, 'generated_at': at,
        'sources': [{'last_reconciled_at': at, 'missing_folders': [{'leaves_at': 1792637520.0}],
                     'decisions': {'summary': {'last_sweep_at': at}}}],
        'watcher': {'corpus': {'index_rebuild': {'started_at': 1792637520.0}, 'pause': {'latched_at': at},
                               'pauses': [{'latched_at': at}]},
                    'workspace_lifecycle': {'workspaces': [{'missing_since': 1792637520.0,
                                                            'removal_eligible_after': 1792637520.0}]}},
    }
    monkeypatch.setattr(command, 'build_sources_snapshot', lambda **_kwargs: observed)
    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    assert command.cmd_sources(Namespace(json=True)) == 0
    shown = json.loads(capsys.readouterr().out)
    source, corpus = shown['sources'][0], shown['watcher']['corpus']
    assert {shown['generated_at'], source['last_reconciled_at'], source['missing_folders'][0]['leaves_at'],
            source['decisions']['summary']['last_sweep_at'],
            corpus['index_rebuild']['started_at'], corpus['pause']['latched_at'], corpus['pauses'][0]['latched_at'],
            *shown['watcher']['workspace_lifecycle']['workspaces'][0].values()} == {'2026-10-21T21:52:00-05:00'}
    # The observation keeps UTC.
    assert observed['generated_at'] == at


def test_unreadable_consent_keeps_workspace_evidence_and_returns_partial(source_home, monkeypatch, capsys):
    from daecore.memory.consent import consent_path

    home, _ = source_home
    consent_path().write_text('{broken', encoding='utf-8')
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in home.rglob('*') if path.is_file()}
    monkeypatch.setattr(sys, 'argv', ['daecore', 'sources', '--json'])
    with pytest.raises(SystemExit) as outcome:
        main()
    assert outcome.value.code == 4
    result = json.loads(capsys.readouterr().out)
    assert result['ok'] is False and result['schema_version'] == 7
    assert result['sections']['consent']['complete'] is False
    assert result['sections']['workspaces']['complete'] is True
    assert result['sources'][0]['decisions']['summary']['walk_complete'] is True
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in home.rglob('*') if path.is_file()}
    # SQLite can materialize coordination sidecars on the first WAL-mode
    # read. No database frames or application-owned state may be written.
    sidecars = {str(home / 'index.db-wal'), str(home / 'index.db-shm')}
    assert set(after) - set(before) <= sidecars
    assert {path: digest for path, digest in after.items() if path not in sidecars} == before
    assert (home / 'index.db-wal').read_bytes() == b''
    consent_path().unlink()
    assert build_sources_snapshot()['complete'] is True


def test_missing_index_preserves_connections_and_unknown_counts(source_home):
    home, _ = source_home
    # Switch to a different, genuinely absent index through the real pointer
    # capture seam; the connection failure remains real.
    from unittest.mock import patch

    with patch('daecore.storage.index.pointer.observed_index_base', return_value=home / 'absent.db'):
        result = build_sources_snapshot()
    assert not result['complete']
    assert result['sources'][0]['source_ref']
    assert result['sources'][0]['decisions'] is None
    assert result['sources'][0]['indexed_count'] is None
    assert result['sections']['file_decisions']['error']


def test_a_path_never_recorded_is_explained_and_an_unreadable_ledger_is_not_success(source_home):
    home, _ = source_home
    missing = build_sources_snapshot(workspace='Alpha', source_path='not-recorded.md')
    assert missing['complete']
    row = missing['sources'][0]
    assert row['decisions_error'] is None and row['decisions']['entries'] == []
    assert row['eligibility'] == {'path': 'not-recorded.md', 'lane': None, 'declared_by': None,
                                  'also_declared_by': [], 'reason': 'no such file'}
    conn = connections.open_db(home / 'index.db')
    try:
        conn.execute('DROP TABLE ledger_files')
        conn.commit()
    finally:
        conn.close()

    damaged = build_sources_snapshot(workspace='Alpha', source_path='README.md')
    assert not damaged['complete']
    assert damaged['sources'][0]['decisions_error']
    assert damaged['sources'][0]['eligibility'] is not None


def test_sources_reports_searchable_counts_not_the_last_scan(source_home):
    from contextlib import closing

    from tests._helpers.chunks import projected_chunk

    home, _ = source_home
    with closing(connections.open_db(home / 'index.db')) as conn:
        for number, path in enumerate(('README.md', 'README.md', 'docs/README.md', 'archive/old.md')):
            chunk_projection.insert_chunk(
                conn, chunk=projected_chunk(f'passage {number}', workspace_id='ws-alpha', source_path=path),
                embedding=[1.0, 0.0, 0.0], now_epoch=1,
            )
        conn.commit()
    row = build_sources_snapshot(workspace='Alpha')['sources'][0]
    # What status reports too, not the last scan's tally of 2; a passage in an
    # archive folder is searchable like any other.
    assert (row['indexed_count'], row['searchable_files']) == (4, 3)


def test_searchable_counts_and_read_scope_follow_availability_while_passages_stay(source_home, capsys, request):
    from argparse import Namespace
    from contextlib import closing
    from types import SimpleNamespace

    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.cli.commands.sources import cmd_sources
    from daecore.retrieval.assurance_provider.workspace_checks import (
        FILE_CHECK,
        FOLDER_CHECK,
        WorkspaceLedgerProvider,
    )
    from daecore.security.key_material import resolve_master
    from daecore.server.scoping import resolve_workspace_selection
    from daecore.status.snapshot import build_status_snapshot
    from daecore.status.watch import observations
    from daecore.workspace.registry import load_registry
    from tests._helpers.chunks import projected_chunk
    from tests._helpers.workspace_registry import save_registry

    home, root = source_home
    register_workspace(WorkspaceEntry('ws-beta', 'Beta', str(root.parent / 'other')))
    with closing(connections.open_db(home / 'index.db')) as conn:
        file_ledger.write_workspace(conn, LedgerWorkspace('ws-beta', 'a' * 64, '[]', True))
        file_ledger.write_workspace(conn, LedgerWorkspace('ws-alpha', 'a' * 64, '[]', False,
                                                         unlisted_folders=_failed_folders({'archive': '2020-01-01T00:00:00Z'})))
        file_ledger.write_files(conn, [
            LedgerFile('ws-alpha', f'queued-{i}.md', 'discovered', pending='read', queued_at='2020-01-01T00:00:00Z')
            for i in range(12)] + [LedgerFile('ws-alpha', 'empty.md', 'discovered', verdict='left_out',
                                               reason='empty', verdict_reader='text')])
        file_ledger.write_files(conn, [LedgerFile('ws-beta', 'queued.md', 'discovered', pending='read',
                                                  queued_at='2026-01-01T00:00:00Z')])
        for scope in ('ws-alpha', 'ws-beta'):
            chunk_projection.insert_chunk(conn, chunk=projected_chunk(scope, workspace_id=scope, source_path='README.md'),
                                          embedding=[1.0, 0.0, 0.0], now_epoch=1)
        conn.commit()

    watch = observations()
    request.addfinalizer(watch.close)
    config = SimpleNamespace(index_path=home / 'index.db')
    key = resolve_master(home=home, config=config).key
    checks = build_builtin_catalog().health_contracts
    assert next(watch).inventory['corpus']['data']['files'] == 2
    for availability in ('missing', 'catchup', 'available'):
        registry = load_registry()
        save_registry(replace(registry, workspaces=tuple(
            replace(entry, availability=availability) if entry.workspace_id == 'ws-alpha' else entry
            for entry in registry.workspaces)))
        cmd_sources(Namespace(workspace='Alpha', json=True))
        row, = json.loads(capsys.readouterr().out)['sources']
        counts = build_status_snapshot(requested_root=root).inventory['corpus']['data']
        serving = resolve_workspace_selection('all').workspace_ids
        visible = availability == 'available'
        decisions = row['decisions']
        assert (len(decisions['entries']), decisions['remaining'], decisions['empty_files']) == (
            (10, 3, 1) if visible else (0, 0, 0))
        if not visible:
            assert row['repair'] and row['availability'] == 'unavailable'
            for mode in ({'all': True}, {'path': 'README.md'}):
                cmd_sources(Namespace(workspace='Alpha', json=True, **mode))
                hidden, = json.loads(capsys.readouterr().out)['sources']
                assert hidden['decisions']['entries'] == []
                if 'path' in mode and availability == 'catchup':
                    assert hidden['eligibility']['path'] == mode['path'] and 'path_unavailable' not in hidden
                else:
                    assert hidden.get('eligibility') is None
                if 'path' in mode and availability == 'missing':
                    assert hidden['path_unavailable'] == mode['path'] and hidden['repair']
        for stem, expected in (
                (FILE_CHECK, dict(fixable_files=0, overdue_files=13 if visible else 1)),
                (FOLDER_CHECK, dict(unlisted_folders=int(visible), overdue_folders=int(visible)))):
            observation = WorkspaceLedgerProvider(stem, config, key).observe(checks[f'{stem}.health'])
            assert observation.counts == expected
        assert (row['searchable_files'], row['indexed_count']) == (int(visible), int(visible))
        states = row['decisions']['state_counts']
        assert (states['indexed'] if states is not None else None) == (2 if visible else None)
        beta = next(item for item in counts['workspaces'] if item['workspace_id'] == 'ws-beta')
        assert beta['state_counts'] == dict(indexed=0, out_of_date=0, not_indexed_yet=1, left_out=0)
        assert {item['workspace_id'] for item in counts['workspaces']} == set(serving) == (
            {'ws-alpha', 'ws-beta'} if visible else {'ws-beta'})
        assert (counts['chunks'], counts['files']) == (1 + visible, 1 + visible)
        assert next(watch).inventory['corpus']['data'] == counts
        with closing(connections.open_db(home / 'index.db')) as conn:
            assert file_ledger.read_file(conn, 'ws-alpha', 'README.md').verdict == 'indexed'
            assert conn.execute("SELECT count(*) FROM chunks WHERE workspace_id='ws-alpha'").fetchone()[0] == 1


def test_sources_keeps_its_decisions_when_the_searchable_count_fails(source_home, monkeypatch, capsys):
    from argparse import Namespace

    from daecore.cli.commands.sources import cmd_sources

    def unavailable(conn, *, serving):
        raise TimeoutError('the read deadline passed')

    monkeypatch.setattr('daecore.status.sources.corpus_counts', unavailable)
    row = build_sources_snapshot(workspace='Alpha')['sources'][0]
    assert row['decisions'] is not None and row['decisions_error'] is None
    assert row['searchable_files'] is None
    assert cmd_sources(Namespace(workspace='Alpha')) == 0
    assert 'Alpha' in capsys.readouterr().out


@pytest.mark.parametrize(('owed', 'expected'), [(1, '1 full rescan due'), (2, '2 full rescans due')])
def test_owed_rescans_read_in_the_right_number(owed, expected):
    import io

    from daecore.cli.source_output import render_watcher

    stream = io.StringIO()
    render_watcher({'corpus': {'state': 'active', 'dirty_scopes': owed}}, pending_unknown=False, stream=stream)
    assert expected in stream.getvalue()


@pytest.mark.parametrize(('relative', 'lane', 'reason', 'shown'), [
    ('docs/guide.md', 'discovered', None, 'included by automatic discovery'),
    ('docs/private.md', None, 'ignore policy excludes this file',
     "ignored by the rule 'private.md' in daecore.toml"),
    ('notes.txt', None, "unsupported discovery suffix '.txt'", "ignored: unsupported discovery suffix '.txt'"),
])
def test_a_path_says_which_lane_takes_it_now(source_home, capsys, relative, lane, reason, shown):
    from daecore.cli.commands.sources import render_sources

    _, root = source_home
    for name in ('docs/guide.md', 'docs/private.md', 'notes.txt'):
        (root / name).write_text('# Note\n\nA decision and its reason.\n', encoding='utf-8')
    payload = build_sources_snapshot(workspace='Alpha', source_path=relative)
    assert payload['complete'] and payload['sections']['eligibility']['complete']
    eligibility = payload['sources'][0]['eligibility']
    assert (eligibility['lane'], eligibility['reason']) == (lane, reason)
    render_sources(payload)
    assert shown in ' '.join(capsys.readouterr().out.split())
