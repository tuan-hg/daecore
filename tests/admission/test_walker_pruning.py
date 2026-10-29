"""Discovery-walker pruning under configurable ignore policy.

Configurable noise (dependencies, build output, tests, IDE caches) lives in
ignore patterns — editable and negatable — while intrinsic safety boundaries
(VCS metadata, Daecore's own state) stay hardcoded and non-negatable. As in
git, the walk never enters an excluded directory, so a path inside one comes
back only after the directory itself is brought back, and the incremental
single-file path agrees with the full walk.
"""
from __future__ import annotations

from pathlib import Path

from daecore.admission.discovery import (
    DEFAULT_NOISE_IGNORE_PATTERNS,
    INTRINSIC_SKIP_DIRS,
    consider_discovery_file,
    discover_candidates_with_report,
)
from daecore.ignore_policy import IgnoreRules, compile_pattern_layers

# Bring the root tests folder back, exclude its contents again, then bring
# back the one folder wanted inside it.
_KEEP_FIXTURES = ['!/tests/', '/tests/*', '!/tests/knowledge-fixtures/']


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / 'repo'
    for rel in (
        'docs/readme.md',
        'tests/knowledge-fixtures/keep.md',
        'tests/unit/skip.md',
        'node_modules/pkg/readme.md',
        '.git/notes.md',
        '.daecore/state.md',
    ):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('content\n', encoding='utf-8')
    return root


def _rel_paths(candidates) -> set[str]:
    return {c.rel_path for c in candidates}


def test_intrinsic_set_is_vcs_and_daecore_state_only() -> None:
    assert INTRINSIC_SKIP_DIRS == frozenset(
        {'.git', '.svn', '.hg', '.bzr', '.jj', '.daecore'}
    )
    assert 'node_modules/' in DEFAULT_NOISE_IGNORE_PATTERNS
    assert 'tests/' in DEFAULT_NOISE_IGNORE_PATTERNS


def test_reincluded_folder_comes_back_while_its_siblings_stay_pruned(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rules = compile_pattern_layers(DEFAULT_NOISE_IGNORE_PATTERNS, _KEEP_FIXTURES)
    candidates, excluded, report = discover_candidates_with_report(
        root, ignore_rules=rules
    )
    rels = _rel_paths(candidates)
    assert 'docs/readme.md' in rels
    assert 'tests/knowledge-fixtures/keep.md' in rels
    assert 'tests/unit/skip.md' not in rels
    assert 'node_modules/pkg/readme.md' not in rels
    assert report.complete
    pruned = {e.rel_path for e in excluded if 'ignore policy' in e.reason}
    assert 'tests/unit' in pruned
    assert 'node_modules' in pruned


def test_nothing_inside_an_excluded_folder_comes_back(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rules = compile_pattern_layers(
        DEFAULT_NOISE_IGNORE_PATTERNS, ['!tests/knowledge-fixtures/']
    )
    candidates, excluded, _report = discover_candidates_with_report(
        root, ignore_rules=rules
    )
    assert 'tests/knowledge-fixtures/keep.md' not in _rel_paths(candidates)
    assert 'tests' in {e.rel_path for e in excluded if 'ignore policy' in e.reason}


def test_intrinsic_dirs_resist_negation(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rules = compile_pattern_layers(['!.git/', '!.daecore/'])
    candidates, _excluded, _report = discover_candidates_with_report(
        root, ignore_rules=rules
    )
    rels = _rel_paths(candidates)
    assert '.git/notes.md' not in rels
    assert '.daecore/state.md' not in rels


def test_empty_rules_walk_everything_but_intrinsic(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    candidates, _excluded, _report = discover_candidates_with_report(
        root, ignore_rules=IgnoreRules()
    )
    rels = _rel_paths(candidates)
    # Noise exclusion is configuration now, not code: no rules, no pruning.
    assert 'node_modules/pkg/readme.md' in rels
    assert 'tests/unit/skip.md' in rels
    assert '.git/notes.md' not in rels


def test_fallback_rules_preserve_noise_defaults(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    candidates, _excluded, _report = discover_candidates_with_report(root)
    rels = _rel_paths(candidates)
    assert 'node_modules/pkg/readme.md' not in rels
    assert 'tests/unit/skip.md' not in rels
    assert 'docs/readme.md' in rels


def test_single_file_path_agrees_with_the_walk(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rules = compile_pattern_layers(DEFAULT_NOISE_IGNORE_PATTERNS, _KEEP_FIXTURES)
    walked = _rel_paths(
        discover_candidates_with_report(root, ignore_rules=rules)[0]
    )
    for rel in (
        'docs/readme.md',
        'tests/knowledge-fixtures/keep.md',
        'tests/unit/skip.md',
        'node_modules/pkg/readme.md',
        '.daecore/state.md',
    ):
        candidate, _excl = consider_discovery_file(
            root, root / rel, ignore_rules=rules
        )
        assert (candidate is not None) == (rel in walked), rel
