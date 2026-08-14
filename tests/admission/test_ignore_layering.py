"""Layered ignore compilation and negation-aware directory pruning.

Ignore patterns compose in layers (installation ``[ignore]`` first, workspace
stanza second) with unchanged last-match-wins evaluation. The discovery walker
may prune an ignored directory only when no later ``!`` negation could
re-allow content beneath it — ``tests/`` must stay traversable while
``!tests/knowledge-fixtures/`` exists.
"""
from __future__ import annotations

import daecore.admission.ignore_policy as ignore_policy
from daecore.admission.ignore_policy import (
    _compile_ignore,
    _is_ignored,
    compile_pattern_layers,
    dir_is_pruned,
    negation_descend_prefixes,
)


def _rules(*patterns: str):
    return compile_pattern_layers(patterns)


def test_compile_pattern_layers_matches_joined_text_compile() -> None:
    layered = compile_pattern_layers(['*.log', 'build/'], ['!keep.log'])
    joined = _compile_ignore('*.log\nbuild/\n!keep.log')
    assert layered == joined


def test_layer_order_is_rule_order() -> None:
    rules = compile_pattern_layers(['*.log'], ['!keep.log'])
    assert _is_ignored('keep.log', rules) is False
    reversed_rules = compile_pattern_layers(['!keep.log'], ['*.log'])
    assert _is_ignored('keep.log', reversed_rules) is True


def test_dir_pruned_without_negation() -> None:
    rules = _rules('tests/')
    prefixes = negation_descend_prefixes(rules)
    assert dir_is_pruned('tests', rules, prefixes) is True
    assert dir_is_pruned('docs', rules, prefixes) is False


def test_negation_keeps_ancestor_chain_descendable() -> None:
    rules = _rules('tests/', '!tests/knowledge-fixtures/')
    prefixes = negation_descend_prefixes(rules)
    # `tests` may contain the re-allowed subtree: never prune it.
    assert dir_is_pruned('tests', rules, prefixes) is False
    # The re-allowed dir itself is not even ignored (last match wins).
    assert dir_is_pruned('tests/knowledge-fixtures', rules, prefixes) is False
    # A sibling subtree with no possible re-allow beneath it stays prunable.
    assert dir_is_pruned('tests/unit', rules, prefixes) is True


def test_file_negation_keeps_directory_chain() -> None:
    rules = _rules('docs/', '!docs/archive/INDEX.md')
    prefixes = negation_descend_prefixes(rules)
    assert dir_is_pruned('docs', rules, prefixes) is False
    assert dir_is_pruned('docs/archive', rules, prefixes) is False
    assert dir_is_pruned('docs/other', rules, prefixes) is True


def test_metachar_cuts_the_static_prefix() -> None:
    rules = _rules('eval/', '!eval/*/keep')
    prefixes = negation_descend_prefixes(rules)
    assert dir_is_pruned('eval', rules, prefixes) is False
    # With a wildcard directly under eval/, every subdirectory of eval could
    # hold re-allowed content — the conservative gate keeps them traversable.
    assert dir_is_pruned('eval/runs', rules, prefixes) is False


def test_unanchored_negation_disables_pruning_entirely() -> None:
    rules = _rules('build/', '!keep.md')
    prefixes = negation_descend_prefixes(rules)
    assert dir_is_pruned('build', rules, prefixes) is False


def test_suffix_chain_matches_nested_occurrences() -> None:
    # Unanchored `tests/` also ignores `src/tests`; the negation's leading
    # component keeps that nested occurrence traversable too.
    rules = _rules('tests/', '!tests/knowledge-fixtures/')
    prefixes = negation_descend_prefixes(rules)
    assert dir_is_pruned('src/tests', rules, prefixes) is False
    assert dir_is_pruned('src/tests/unit', rules, prefixes) is True


def test_no_negations_yields_no_prefixes() -> None:
    assert negation_descend_prefixes(_rules('build/', '*.tmp')) == ()


def test_single_star_never_crosses_a_directory_separator() -> None:
    rules = _rules('docs/*.md')
    assert _is_ignored('docs/guide.md', rules) is True
    assert _is_ignored('docs/archive/guide.md', rules) is False


def test_double_star_crosses_zero_or_more_directories() -> None:
    rules = _rules('docs/**/*.md')
    assert _is_ignored('docs/guide.md', rules) is True
    assert _is_ignored('docs/archive/guide.md', rules) is True


def test_directory_suffix_does_not_match_a_regular_file_with_same_name() -> None:
    rules = _rules('cache/')
    assert _is_ignored('cache', rules, is_dir=False) is False
    assert _is_ignored('cache', rules, is_dir=True) is True
    assert _is_ignored('cache/nested/item.md', rules) is True


def test_literal_policy_avoids_the_recursive_glob_matcher(monkeypatch) -> None:
    rules = _rules('node_modules/', '!node_modules/keep/')

    def unexpected_recursive_match(*_args):
        raise AssertionError('literal ignore rules used the recursive matcher')

    monkeypatch.setattr(
        ignore_policy, '_glob_matches', unexpected_recursive_match,
    )

    assert _is_ignored('src/node_modules/pkg/index.js', rules) is True
    assert _is_ignored('node_modules/keep/index.js', rules) is False
    assert _is_ignored('src/node_modules', rules, is_dir=True) is True
    assert _is_ignored('src/app.py', rules) is False


def test_indexed_evaluator_matches_the_ordered_rule_contract() -> None:
    rules = _rules(
        'node_modules/',
        '!src/node_modules/keep/',
        '*.tmp',
        '!keep.tmp',
        '/root.md',
        'docs/**/*.md',
        'cache',
        '!cache/keep.txt',
        '[ab].md',
    )
    paths = (
        'node_modules',
        'node_modules/pkg/index.js',
        'src/node_modules',
        'src/node_modules/pkg/index.js',
        'src/node_modules/keep/guide.md',
        'scratch.tmp',
        'nested/scratch.tmp',
        'keep.tmp',
        'root.md',
        'nested/root.md',
        'docs/guide.md',
        'docs/archive/guide.md',
        'cache',
        'cache/drop.txt',
        'cache/keep.txt',
        'a.md',
        'nested/b.md',
        'src/app.py',
    )

    def ordered_reference(path: str, *, is_dir: bool) -> bool:
        ignored = False
        for negated, glob in rules:
            directory_only = glob.endswith('/')
            if directory_only and not is_dir:
                continue
            effective = glob[:-1] if directory_only else glob
            if ignore_policy._glob_matches(path, effective):
                ignored = not negated
        return ignored

    for path in paths:
        for is_dir in (False, True):
            assert _is_ignored(path, rules, is_dir=is_dir) is ordered_reference(
                path, is_dir=is_dir,
            )


def test_excluded_directory_siblings_stay_excluded_when_child_is_reallowed() -> None:
    rules = _rules('docs', '!docs/keep.md')
    prefixes = negation_descend_prefixes(rules)
    assert dir_is_pruned('docs', rules, prefixes) is False
    assert _is_ignored('docs/keep.md', rules) is False
    assert _is_ignored('docs/drop.md', rules) is True
