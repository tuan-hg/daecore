"""The eligibility rules decide from names and metadata, before any document is read."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from daecore.eligibility import (
    ExcludedPath,
    consider_discovered,
    walk_discovered,
    within_declaration,
)
from daecore.ignore_policy import WorkspaceIgnore

_NOTE = '# Note\n\nThis note records a decision and the reason for it.\n'


def _workspace(root: Path, *, gitignore: str = '') -> Path:
    """A repository holding two notes, with the given `.gitignore`."""
    (root / '.git').mkdir(parents=True)
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (root / '.gitignore').write_text(gitignore, encoding='utf-8')
    (root / 'docs').mkdir()
    for name in ('keep.md', 'secret.md'):
        (root / 'docs' / name).write_text(_NOTE, encoding='utf-8')
    return root


# The same file named by a repository ignore line and by a `daecore.toml` pattern.
_LAYERS = pytest.mark.parametrize(('gitignore', 'patterns'), [
    ('secret.md\n', ()),
    ('', ('docs/secret.md',)),
], ids=['gitignore', 'daecore-toml'])


@_LAYERS
def test_the_walk_and_one_path_leave_out_a_file_an_ignore_line_names(tmp_path, gitignore, patterns):
    root = _workspace(tmp_path / 'ws', gitignore=gitignore)
    files, excluded, report = walk_discovered(root, ignore_rules=WorkspaceIgnore(root, patterns))
    left_out = ExcludedPath('docs/secret.md', 'ignore policy excludes this file')
    assert [item.rel_path for item in files] == ['docs/keep.md']
    assert left_out in excluded and report.complete
    assert consider_discovered(root, root / 'docs' / 'secret.md',
                               ignore_rules=WorkspaceIgnore(root, patterns)) == left_out


@_LAYERS
def test_admission_never_reads_a_file_an_ignore_line_names(tmp_path, monkeypatch, gitignore, patterns):
    from daecore import source_capture
    from daecore.admission.cascade import classify_workspace
    from daecore.admission.prototypes import RELEASE_BANDS

    root = _workspace(tmp_path / 'ws', gitignore=gitignore)
    read: list[str] = []
    capture = source_capture.capture_source

    def recording_capture(path, **options):
        read.append(Path(path).name)
        return capture(path, **options)

    monkeypatch.setattr(source_capture, 'capture_source', recording_capture)
    report = classify_workspace(root, embed_fn=None, reuse_decisions=False,
                                ignore_rules=WorkspaceIgnore(root, patterns), bands=RELEASE_BANDS)
    assert [verdict.rel_path for verdict in report.admitted] == ['docs/keep.md']
    assert 'docs/secret.md' not in {verdict.rel_path for verdict in report.rejected}
    assert read == ['keep.md']


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_sync_never_reads_a_discovered_file_an_ignore_line_now_names(tmp_path, monkeypatch):
    """The published receipt still admits the file. Sync's check reports it changed without reading it,
    so the update that follows withdraws it."""
    from types import SimpleNamespace

    import numpy as np

    from daecore.config import load_config
    from daecore.retrieval import embedders, freshness, workspace_resolution
    from daecore.retrieval.build import global_build
    from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.opens import counted_opens
    from tests.admission._support import _inject_stub_prototypes, _MarkerEmbedder

    # The admission gate's model stage and its reference documents answer at once.
    _inject_stub_prototypes(monkeypatch)
    teacher = _MarkerEmbedder({'JUNKMARK': [0., 1.]}, [1., 0.])
    monkeypatch.setattr(embedders, 'make_admission_embedder', lambda **_kwargs: SimpleNamespace(
        embed=lambda texts, **_options: teacher(texts), close=lambda: None))
    embedder = SimpleNamespace(embed=lambda texts, **_options: [np.ones(768, dtype=np.float32) for _ in texts],
                               close=lambda: None)
    root = _workspace(tmp_path / 'ws')
    entry = WorkspaceEntry(workspace_id='ws-a', display_name='ws', root_path=str(root),
                           added_at='2026-11-24T00:00:00Z')
    register_workspace(entry)
    sync_authority_with_registry({'ws-a': '[workspace."ws-a".discovery]\ncascade = true\n'})
    config = load_config(repo_root=root)
    monkeypatch.delenv('DAECORE_CLASSIFIER_DIR', raising=False)
    monkeypatch.setattr(embedders, 'make_embedder', lambda *_args, **_kwargs: embedder)
    global_build.build_global_index(config, load_registry())
    (root / '.gitignore').write_text('secret.md\n', encoding='utf-8')
    secret, keep = root / 'docs' / 'secret.md', root / 'docs' / 'keep.md'
    with counted_opens(secret, keep) as opens:
        served = workspace_resolution.resolve_workspace_config(
            entry, embedder_model=config.embedder_model, manifest_index_path=config.index_path,
            persistent_admission_cache=False,
        )
        assert freshness.files_changed_since_indexed(served).paths == (secret.resolve(),)
    # The file discovery still takes is hashed, which shows the count sees the check's reads.
    assert opens[secret] == 0 and opens[keep] > 0


def test_an_edit_event_never_reads_a_discovered_file_an_ignore_line_now_names(tmp_path):
    """The receipt admitted the file before the ignore line existed. The event's
    unchanged-file check must not open it to compare its bytes."""
    from daecore.admission.report import AdmissionReport, FileVerdict
    from daecore.config import Config
    from daecore.retrieval import delta
    from daecore.retrieval.workspace_resolution import sources_from_admission_report
    from tests._helpers.opens import counted_opens

    root = _workspace(tmp_path / 'ws')
    report = AdmissionReport(
        root=root,
        admitted=tuple(FileVerdict(f'docs/{name}', 'admit', 'stage2', 'x') for name in ('keep.md', 'secret.md')),
        rejected=(), unsure=(), walker_excluded=(),
    )
    config = Config(
        repo_root=root, config_path=None, index_path=tmp_path / 'index.db', embedder_model='test',
        reranker_model='test', sources=sources_from_admission_report(report), admission_report=report,
        ignore_patterns=('docs/secret.md',),
    )
    secret, keep = root / 'docs' / 'secret.md', root / 'docs' / 'keep.md'
    with counted_opens(secret, keep) as opens:
        assert delta.unchanged_source_projection(config, secret) is None
        assert delta.unchanged_source_projection(config, keep) is None
    # The file discovery still takes is hashed, which shows the count sees the reader's opens.
    assert opens[secret] == 0 and opens[keep] > 0


@pytest.mark.parametrize(('declared', 'path', 'within'), [
    ('docs', 'docs/a/b.py', True),
    ('docs', 'docs', True),
    ('pyproject.toml', 'pyproject.toml', True),
    ('docs', 'docs2/a.md', False),
    ('docs', 'notes/a.md', False),
    ('docs/a.md', 'docs/a.md.bak', False),
])
def test_a_declaration_can_select_only_its_file_or_inside_its_folder(tmp_path, declared, path, within):
    assert within_declaration(declared, tmp_path, tmp_path / path) is within


def test_one_path_answers_what_the_declarations_and_the_walk_take(tmp_path):
    from types import SimpleNamespace

    from daecore.eligibility import decide_path, expand_paths
    from daecore.filesystem_walk import logical_relative_path

    root = _workspace(tmp_path / 'ws', gitignore='secret.md\n')
    for rel, body in (('build/keep.md', _NOTE), ('build/generated.md', _NOTE), ('declared/a.md', _NOTE),
                      ('declared/b.txt', 'plain text'), ('pyproject.toml', '[project]\n'), ('notes/empty.md', '')):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body, encoding='utf-8')
    declarations = (
        SimpleNamespace(name='first', path='declared', files=('*',)),
        SimpleNamespace(name='second', path='declared', files=('a.md',)),
        SimpleNamespace(name='kept', path='build', files=('keep.md',)),
        SimpleNamespace(name='project', path='pyproject.toml', files=()),
    )
    taken: dict[str, tuple[str, str | None]] = {}
    for item in declarations:
        for path in expand_paths(item.path, item.files, root):
            taken.setdefault(logical_relative_path(path, root), ('declared', item.name))
    walked, _excluded, _report = walk_discovered(root, ignore_rules=WorkspaceIgnore(root, ('build/',)))
    for item in walked:
        taken.setdefault(item.rel_path, ('discovered', None))

    answered = {}
    for path in (path for path in root.rglob('*') if path.is_file() and '.git' not in path.relative_to(root).parts):
        verdict = decide_path(root, path, declarations=declarations, discovers=True,
                              ignore_rules=WorkspaceIgnore(root, ('build/',)))
        if verdict.lane is not None:
            answered[verdict.rel_path] = (verdict.lane, verdict.owner)
    assert answered == taken
    assert set(taken) == {'build/keep.md', 'declared/a.md', 'declared/b.txt', 'pyproject.toml', 'docs/keep.md'}
    overlap = decide_path(root, root / 'declared' / 'a.md', declarations=declarations, discovers=True,
                          ignore_rules=WorkspaceIgnore(root, ('build/',)))
    assert (overlap.owner, overlap.also) == ('first', ('second',))


def _directory_link(path: Path, target: Path) -> None:
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def test_a_file_reached_through_a_link_belongs_to_the_declaration_whose_link_selects_it(tmp_path):
    """The first declaration selects `x.md` through a linked folder; a later one names the file itself.
    Expansion resolves the link, so both select the one file and the first owns it, however it is spelled."""
    from types import SimpleNamespace

    from daecore.eligibility import decide_path, expand_paths

    root = _workspace(tmp_path / 'ws')
    (root / 'real').mkdir()
    (root / 'real' / 'x.md').write_text(_NOTE, encoding='utf-8')
    _directory_link(root / 'docs' / 'linked', root / 'real')
    declarations = (
        SimpleNamespace(name='through-link', path='docs', files=('linked/x.md',)),
        SimpleNamespace(name='by-name', path='real/x.md', files=()),
    )
    assert [expand_paths(item.path, item.files, root) for item in declarations] == [[root / 'real' / 'x.md']] * 2
    for spelled in (root / 'real' / 'x.md', root / 'docs' / 'linked' / 'x.md'):
        verdict = decide_path(root, spelled, declarations=declarations, discovers=False, ignore_rules=None)
        assert (verdict.rel_path, verdict.owner, verdict.also) == ('real/x.md', 'through-link', ('by-name',))


def test_a_declaration_that_cannot_be_expanded_leaves_every_path_undecided(tmp_path):
    """A build refuses such a declaration, so no path gets an answer that build would not give."""
    from types import SimpleNamespace

    from daecore.eligibility import decide_path

    root = _workspace(tmp_path / 'ws')
    declarations = (
        SimpleNamespace(name='docs', path='docs', files=('*.md',)),
        SimpleNamespace(name='outside', path='..', files=('*.md',)),
    )
    with pytest.raises(ValueError, match='outside repo_root'):
        decide_path(root, root / 'docs' / 'keep.md', declarations=declarations, discovers=False, ignore_rules=None)


@pytest.mark.skipif(os.path.normcase('.Daecore') != '.daecore', reason='this file system tells case apart')
def test_daecore_s_own_folder_in_another_case_is_never_selected(tmp_path):
    from types import SimpleNamespace

    from daecore.eligibility import decide_path, expand_paths

    root = _workspace(tmp_path / 'ws')
    (root / '.Daecore').mkdir()
    (root / '.Daecore' / 'notes.md').write_text(_NOTE, encoding='utf-8')
    with pytest.raises(ValueError, match='never indexable'):
        expand_paths('.Daecore', ('*',), root)
    assert expand_paths('.', ('*.md',), root) == [root / 'docs' / 'keep.md', root / 'docs' / 'secret.md']
    verdict = decide_path(root, root / '.Daecore' / 'notes.md',
                          declarations=(SimpleNamespace(name='all', path='.', files=('**/*.md',)),),
                          discovers=True, ignore_rules=WorkspaceIgnore(root, ()))
    assert verdict.lane is None and verdict.reason == "matched skip-dir '.Daecore'"
