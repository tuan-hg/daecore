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

from daecore.config import packaged_default_ignore_patterns
from daecore.eligibility.discovery import DiscoveredFile, consider_discovered
from daecore.eligibility.listings import walk_discovered
from daecore.filesystem_walk import INTRINSIC_SKIP_DIRS
from daecore.ignore_policy import WorkspaceIgnore

# Bring the root vendor folder back, exclude its contents again, then bring
# back the one folder wanted inside it.
_KEEP_OUR_DOCS = ['!/vendor/', '/vendor/*', '!/vendor/our-docs/']


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / 'repo'
    for rel in (
        'docs/readme.md',
        'vendor/our-docs/keep.md',
        'vendor/pkg/skip.md',
        'tests/unit/case.md',
        'test/notes.md',
        'fixtures/sample.md',
        'templates/page.md',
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
    assert 'node_modules/' in packaged_default_ignore_patterns()


def test_reincluded_folder_comes_back_while_its_siblings_stay_pruned(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rules = WorkspaceIgnore(root, (*packaged_default_ignore_patterns(), *_KEEP_OUR_DOCS))
    candidates, excluded, report = walk_discovered(
        root, ignore_rules=rules
    )
    rels = _rel_paths(candidates)
    assert 'docs/readme.md' in rels
    assert 'vendor/our-docs/keep.md' in rels
    assert 'vendor/pkg/skip.md' not in rels
    assert 'node_modules/pkg/readme.md' not in rels
    assert report.complete
    pruned = {e.rel_path for e in excluded if 'ignore policy' in e.reason}
    assert 'vendor/pkg' in pruned
    assert 'node_modules' in pruned


def test_nothing_inside_an_excluded_folder_comes_back(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rules = WorkspaceIgnore(root, (*packaged_default_ignore_patterns(), '!vendor/our-docs/'))
    candidates, excluded, _report = walk_discovered(
        root, ignore_rules=rules
    )
    assert 'vendor/our-docs/keep.md' not in _rel_paths(candidates)
    assert 'vendor' in {e.rel_path for e in excluded if 'ignore policy' in e.reason}


def test_intrinsic_dirs_resist_negation(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rules = WorkspaceIgnore(root, ['!.git/', '!.daecore/'])
    candidates, _excluded, _report = walk_discovered(
        root, ignore_rules=rules
    )
    rels = _rel_paths(candidates)
    assert '.git/notes.md' not in rels
    assert '.daecore/state.md' not in rels


def test_empty_rules_walk_everything_but_intrinsic(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    candidates, _excluded, _report = walk_discovered(
        root, ignore_rules=WorkspaceIgnore(root)
    )
    rels = _rel_paths(candidates)
    # Noise exclusion is configuration now, not code: no rules, no pruning.
    assert 'node_modules/pkg/readme.md' in rels
    assert 'vendor/pkg/skip.md' in rels
    assert '.git/notes.md' not in rels


def test_fallback_rules_preserve_noise_defaults(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    candidates, _excluded, _report = walk_discovered(root, ignore_rules=WorkspaceIgnore(root, packaged_default_ignore_patterns()))
    rels = _rel_paths(candidates)
    assert 'node_modules/pkg/readme.md' not in rels
    assert 'vendor/pkg/skip.md' not in rels
    # Test, fixture and template folders hold the project's own files: search and the name check read them.
    assert {'tests/unit/case.md', 'test/notes.md', 'fixtures/sample.md', 'templates/page.md'} <= rels
    assert 'docs/readme.md' in rels


def test_single_file_path_agrees_with_the_walk(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rules = WorkspaceIgnore(root, (*packaged_default_ignore_patterns(), *_KEEP_OUR_DOCS))
    walked = _rel_paths(
        walk_discovered(root, ignore_rules=rules)[0]
    )
    for rel in (
        'docs/readme.md',
        'vendor/our-docs/keep.md',
        'vendor/pkg/skip.md',
        'tests/unit/case.md',
        'node_modules/pkg/readme.md',
        '.daecore/state.md',
    ):
        candidate = consider_discovered(
            root, root / rel, ignore_rules=rules
        )
        assert isinstance(candidate, DiscoveredFile) == (rel in walked), rel
