"""Ignore patterns match like `.gitignore` lines, and workspaces follow repository rules.

The git parity test proves agreement with git on generated trees; these cases
pin the rules the configuring guide promises, as readable examples, and the
workspace boundaries that git itself has no opinion on.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

from daecore.ignore_policy import IgnoreRules, PatternList, WorkspaceIgnore, ignore_file_digest


def _rules(*patterns: str) -> IgnoreRules:
    return IgnoreRules((PatternList('\n'.join(patterns)),))


def _repository(path: Path, *, ignore_case: bool | None = None, gitignore: str | None = None) -> Path:
    (path / '.git').mkdir(parents=True)
    (path / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    if ignore_case is not None:
        flag = 'true' if ignore_case else 'false'
        (path / '.git' / 'config').write_text(f'[core]\n\tignorecase = {flag}\n', encoding='utf-8')
    if gitignore is not None:
        (path / '.gitignore').write_text(gitignore, encoding='utf-8')
    return path


def test_the_last_matching_line_wins() -> None:
    assert _rules('*.log', '!keep.log').is_ignored('keep.log') is False
    assert _rules('!keep.log', '*.log').is_ignored('keep.log') is True


def test_coverage_compares_matching_rules_but_still_detects_changed_input_bytes(tmp_path):
    root = _repository(tmp_path, gitignore='*.log\n!keep.log\n')
    before = WorkspaceIgnore(root)
    first = before.coverage_inputs()
    (root / '.gitignore').write_text('# Comments do not change matching.\n\n*.log  \n!keep.log\n', encoding='utf-8')
    assert not before.coverage_unchanged()
    assert WorkspaceIgnore(root).coverage_inputs() == first
    (root / '.gitignore').write_text('!keep.log\n*.log\n', encoding='utf-8')
    assert WorkspaceIgnore(root).coverage_inputs() != first


@pytest.mark.parametrize(('before', 'after', 'path', 'directory'), [
    ('#literal', r'\#literal', '#literal', False),
    ('name ', 'name\\ ', 'name', False),
    ('cache', 'cache/', 'cache', False),
    ('*.log\n!keep.log', '!keep.log\n*.log', 'keep.log', False),
])
def test_matching_digests_keep_meaningful_escape_and_order_changes(before, after, path, directory):
    assert _rules(before).is_ignored(path, is_dir=directory) != _rules(after).is_ignored(path, is_dir=directory)
    assert PatternList(before).matching_digest != PatternList(after).matching_digest


def test_a_slash_at_the_start_or_in_the_middle_anchors_to_the_root() -> None:
    rules = _rules('scripts/kaggle/', '/TODO.md', 'notes')
    assert rules.is_ignored('scripts/kaggle/run.md') is True
    assert rules.is_ignored('tools/scripts/kaggle/run.md') is False
    assert rules.is_ignored('TODO.md') is True
    assert rules.is_ignored('docs/TODO.md') is False
    # Without a slash, a pattern matches a name at any depth.
    assert rules.is_ignored('docs/notes/a.md') is True


def test_a_trailing_slash_matches_folders_only() -> None:
    rules = _rules('cache/')
    assert rules.is_ignored('cache', is_dir=False) is False
    assert rules.is_ignored('cache', is_dir=True) is True
    assert rules.is_ignored('cache/nested/item.md') is True


def test_only_a_double_star_crosses_folders() -> None:
    assert _rules('docs/*.md').is_ignored('docs/guide.md') is True
    assert _rules('docs/*.md').is_ignored('docs/archive/guide.md') is False
    assert _rules('docs/**/*.md').is_ignored('docs/guide.md') is True
    assert _rules('docs/**/*.md').is_ignored('docs/archive/guide.md') is True
    assert _rules('**/notes').is_ignored('a/b/notes') is True
    assert _rules('docs/**').is_ignored('docs/a/b.md') is True
    assert _rules('docs/**').is_ignored('docs', is_dir=True) is False


def test_nothing_inside_an_excluded_folder_comes_back() -> None:
    rules = _rules('tests/', '!tests/knowledge-fixtures/')
    assert rules.is_ignored('tests/knowledge-fixtures/keep.md') is True
    assert rules.excluded_ancestor('tests/knowledge-fixtures/keep.md') == 'tests'


def test_bringing_the_folder_back_first_reaches_inside_it() -> None:
    rules = _rules('tests/', '!/tests/', '/tests/*', '!/tests/knowledge-fixtures/')
    assert rules.is_ignored('tests/knowledge-fixtures/keep.md') is False
    assert rules.is_ignored('tests/unit/skip.md') is True
    # The anchored lines bring back only the root folder.
    assert rules.is_ignored('src/tests/unit.md') is True


def test_comments_escapes_and_trailing_spaces() -> None:
    assert _rules('#notes.md').is_ignored('#notes.md') is False
    assert _rules('\\#notes.md').is_ignored('#notes.md') is True
    assert _rules('\\!draft.md').is_ignored('!draft.md') is True
    assert _rules('trailing.md   ').is_ignored('trailing.md') is True
    assert _rules('space\\ ').is_ignored('space ') is True


def test_a_case_insensitive_list_folds_ascii_letters_only() -> None:
    rules = IgnoreRules((PatternList('*.MD\nÉ.txt', ignore_case=True),))
    assert rules.is_ignored('guide.md') is True
    assert rules.is_ignored('É.txt') is True
    assert rules.is_ignored('é.txt') is False


def test_literal_patterns_compile_no_regular_expression(monkeypatch) -> None:
    # The shipped noise floor is literal folder names, checked for every
    # folder a scan visits and every watcher event: they must stay lookups.
    def refuse(*_args, **_kwargs):
        raise AssertionError('a literal pattern compiled a regular expression')

    monkeypatch.setattr(re, 'compile', refuse)
    rules = _rules('node_modules/', '/MagicMock/', 'docs/private', '*.log')
    assert rules.is_ignored('src/node_modules/pkg/index.js') is True
    assert rules.is_ignored('MagicMock/call.md') is True
    assert rules.is_ignored('docs/private/a.md') is True
    assert rules.is_ignored('notes/run.log') is True
    assert rules.is_ignored('src/MagicMock/call.md') is False


def test_case_follows_the_repository_setting(tmp_path) -> None:
    folded = _repository(tmp_path / 'folded', ignore_case=True)
    exact = _repository(tmp_path / 'exact', ignore_case=False)
    assert WorkspaceIgnore(folded, ['*.log']).is_ignored('app.LOG') is True
    assert WorkspaceIgnore(exact, ['*.log']).is_ignored('app.LOG') is False


def test_outside_a_repository_case_follows_the_platform(tmp_path) -> None:
    folds = sys.platform in ('win32', 'darwin')
    assert WorkspaceIgnore(tmp_path, ['*.log']).is_ignored('app.LOG') is folds


def test_daecore_patterns_override_repository_rules_but_not_reach_inside(tmp_path) -> None:
    repository = _repository(tmp_path / 'repo', gitignore='eval/private/\nnotes/\n')
    rules = WorkspaceIgnore(repository, ['!eval/private/', '!notes/drafts/'])
    assert rules.is_ignored('eval/private/report.md') is False
    # The repository still excludes notes/, so its drafts folder stays out.
    assert rules.is_ignored('notes/drafts/idea.md') is True
    assert WorkspaceIgnore(repository).is_ignored('eval/private/report.md') is True


def test_a_workspace_its_repository_ignores_uses_only_its_patterns(tmp_path) -> None:
    repository = _repository(tmp_path / 'repo', gitignore='private/\n*.tmp\n')
    (repository / 'private').mkdir()
    rules = WorkspaceIgnore(repository / 'private', ['*.log'])
    assert rules.is_ignored('notes.md') is False
    assert rules.is_ignored('scratch.tmp') is False
    assert rules.is_ignored('run.log') is True
    # A folder the repository does not ignore keeps the repository's rules.
    (repository / 'docs').mkdir()
    assert WorkspaceIgnore(repository / 'docs').is_ignored('scratch.tmp') is True


def test_a_nested_repository_applies_its_own_rules(tmp_path) -> None:
    outer = _repository(tmp_path / 'outer', gitignore='docs/\n/vendor/\n')
    _repository(outer / 'lib', gitignore='build/\n')
    _repository(outer / 'vendor')
    rules = WorkspaceIgnore(outer)
    assert rules.is_ignored('docs/guide.md') is True
    # The outer repository's rules stop at the nested repository's folder.
    assert rules.is_ignored('lib/docs/guide.md') is False
    assert rules.is_ignored('lib/build/out.md') is True
    # Whether the nested folder is entered at all is the outer repository's call.
    assert rules.is_ignored('vendor/README.md') is True
    assert WorkspaceIgnore(outer, ['!/vendor/']).is_ignored('vendor/README.md') is False


def test_a_workspace_lists_the_ignore_files_it_read(tmp_path) -> None:
    repository = _repository(tmp_path / 'repo', gitignore='drafts/\n')
    (repository / 'docs' / 'deep').mkdir(parents=True)
    (repository / 'docs' / '.gitignore').write_text('*.tmp\n', encoding='utf-8')
    rules = WorkspaceIgnore(repository)
    rules.is_ignored('docs/deep/note.md')

    listed = {Path(path): (in_tree, digest) for path, in_tree, digest in rules.ignore_files()}
    assert listed[repository / '.gitignore'] == (
        True, ignore_file_digest(repository / '.gitignore', in_tree=True),
    )
    assert listed[repository / 'docs' / '.gitignore'][1] is not None
    # A repository's own excludes files are listed even when absent; a folder
    # without a .gitignore is not.
    assert listed[repository / '.git' / 'info' / 'exclude'] == (False, None)
    assert listed[Path(os.environ['HOME']) / '.config' / 'git' / 'ignore'] == (False, None)
    assert repository / 'docs' / 'deep' / '.gitignore' not in listed


def test_a_symlinked_gitignore_has_no_digest_but_a_linked_excludes_file_does(tmp_path) -> None:
    target = tmp_path / 'rules'
    target.write_text('*.md\n', encoding='utf-8')
    link = tmp_path / '.gitignore'
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f'symbolic links unavailable: {exc}')
    assert ignore_file_digest(link, in_tree=True) is None
    assert ignore_file_digest(link, in_tree=False) == ignore_file_digest(target, in_tree=False)


def test_a_walk_can_skip_the_folders_no_line_reaches() -> None:
    def reaches(folder: str, *patterns: str) -> bool:
        return PatternList('\n'.join(patterns)).may_match_inside(folder)

    # A line without a slash matches a name at any depth.
    assert reaches('a/b', '*.md')
    # An anchored line reaches only as deep as its segments, along its prefix.
    assert reaches('', '/*.md') and not reaches('sub', '/*.md')
    assert reaches('docs', 'docs/logs/*.md') and reaches('docs/logs', 'docs/logs/*.md')
    assert not reaches('src', 'docs/logs/*.md')
    assert not reaches('docs/logs/old', 'docs/logs/*.md')
    # `**`, and a set or escape that might hide a slash, reach any depth.
    assert reaches('docs/a/b', 'docs/**') and reaches('x/y', '/[ab]/c.md')
    # A `!` line only drops paths, so it never makes a folder worth entering.
    assert not reaches('', '!/notes/*.md')
    # A base confines the lines: a folder above it may hold matches, one beside it none.
    based = PatternList('*.md', base='docs')
    assert based.may_match_inside('') and based.may_match_inside('docs/x')
    assert not based.may_match_inside('src')
    # Literal segments compare under the list's case rule.
    assert PatternList('/Docs/*.md', ignore_case=True).may_match_inside('docs')
    assert not PatternList('/Docs/*.md').may_match_inside('docs')


def test_every_pattern_list_of_a_workspace_follows_its_case_rule(tmp_path) -> None:
    from daecore.ignore_policy import workspace_ignore_case

    assert workspace_ignore_case(_repository(tmp_path / 'folds', ignore_case=True)) is True
    assert workspace_ignore_case(_repository(tmp_path / 'keeps', ignore_case=False)) is False
