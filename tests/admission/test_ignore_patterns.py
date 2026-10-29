"""Ignore patterns layer in order and match like `.gitignore` lines.

`daecore.toml` layers apply in order (installation ``[ignore]`` first, then the
workspace stanza) and the last matching pattern wins. The git parity test
proves agreement with git on generated trees; these cases pin the rules the
configuring guide promises, as readable examples.
"""
from __future__ import annotations

import re

from daecore.ignore_policy import IgnoreRules, PatternList, compile_pattern_layers


def _rules(*patterns: str) -> IgnoreRules:
    return compile_pattern_layers(patterns)


def test_a_later_layer_wins() -> None:
    assert compile_pattern_layers(['*.log'], ['!keep.log']).is_ignored('keep.log') is False
    assert compile_pattern_layers(['!keep.log'], ['*.log']).is_ignored('keep.log') is True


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
    rules = IgnoreRules((PatternList('node_modules/\n/MagicMock/\ndocs/private\n*.log\n'),))
    assert rules.is_ignored('src/node_modules/pkg/index.js') is True
    assert rules.is_ignored('MagicMock/call.md') is True
    assert rules.is_ignored('docs/private/a.md') is True
    assert rules.is_ignored('notes/run.log') is True
    assert rules.is_ignored('src/MagicMock/call.md') is False
