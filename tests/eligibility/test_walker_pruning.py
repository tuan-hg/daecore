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
from daecore.filesystem_walk import INTRINSIC_SKIP_DIRS
from daecore.ignore_policy import WorkspaceIgnore
from tests._helpers.lanes import discovered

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


def test_intrinsic_set_is_vcs_and_daecore_state_only() -> None:
    assert INTRINSIC_SKIP_DIRS == frozenset(
        {'.git', '.svn', '.hg', '.bzr', '.jj', '.daecore'}
    )
    assert 'node_modules/' in packaged_default_ignore_patterns()


def test_reincluded_folder_comes_back_while_its_siblings_stay_pruned(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    survey = discovered(root, (*packaged_default_ignore_patterns(), *_KEEP_OUR_DOCS))
    rels = set(survey.files)
    assert 'docs/readme.md' in rels
    assert 'vendor/our-docs/keep.md' in rels
    assert 'vendor/pkg/skip.md' not in rels
    assert 'node_modules/pkg/readme.md' not in rels
    assert survey.complete and {'vendor/pkg', 'node_modules'} <= set(survey.pruned)


def test_nothing_inside_an_excluded_folder_comes_back(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    survey = discovered(root, (*packaged_default_ignore_patterns(), '!vendor/our-docs/'))
    assert 'vendor/our-docs/keep.md' not in survey.files and 'vendor' in survey.pruned


def test_intrinsic_dirs_resist_negation(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rels = set(discovered(root, ['!.git/', '!.daecore/']).files)
    assert '.git/notes.md' not in rels
    assert '.daecore/state.md' not in rels


def test_empty_rules_walk_everything_but_intrinsic(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rels = set(discovered(root).files)
    # Noise exclusion is configuration now, not code: no rules, no pruning.
    assert 'node_modules/pkg/readme.md' in rels
    assert 'vendor/pkg/skip.md' in rels
    assert '.git/notes.md' not in rels


def test_fallback_rules_preserve_noise_defaults(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rels = set(discovered(root, packaged_default_ignore_patterns()).files)
    assert 'node_modules/pkg/readme.md' not in rels
    assert 'vendor/pkg/skip.md' not in rels
    # Test, fixture and template folders hold the project's own files: search and the name check read them.
    assert {'tests/unit/case.md', 'test/notes.md', 'fixtures/sample.md', 'templates/page.md'} <= rels
    assert 'docs/readme.md' in rels


def test_single_file_path_agrees_with_the_walk(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    patterns = (*packaged_default_ignore_patterns(), *_KEEP_OUR_DOCS)
    walked, rules = set(discovered(root, patterns).files), WorkspaceIgnore(root, patterns)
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
