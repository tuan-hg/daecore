"""The path gate closes what a content gate structurally cannot.

Stage-2 is a content classifier. A mutation sandbox, an editor's local-history
copy, or a vendored package's README are all *real prose* — admitting them is
the correct answer to the question Stage-2 is asked. The defect would be that
the question reaches it at all, so these are excluded BY PATH during discovery.

These are discovery-walk defaults only: a declared `[[sources]]` entry bypasses
the walker entirely, so an operator who genuinely wants one of these indexed
declares it (or uses `extra_skip_dirs` for the reverse).
"""
from __future__ import annotations

import pytest

from daecore.auto_init.walker import DEFAULT_SKIP_DIRS, discover_candidates


@pytest.mark.parametrize('name', [
    # Whole-tree copies — the class that content gates cannot decide.
    '.stryker-tmp', '.history', '.ipynb_checkpoints', 'htmlcov', '.nyc_output',
    # Vendored third-party payloads that ship their own documentation.
    'node_modules', 'bower_components', '.yarn', '.terraform',
    # Build/cache outputs, including generated documentation.
    'dist', 'build', '.docusaurus', '.svelte-kit', 'storybook-static',
    # VCS metadata.
    '.git', '.svn', '.hg',
])
def test_known_noise_directories_are_skipped(name):
    assert name in DEFAULT_SKIP_DIRS


@pytest.mark.parametrize('name', [
    'docs', 'notes', 'wiki', 'journal', 'adr', 'decisions', 'runbooks',
    'lessons', 'architecture', 'guides', 'reference', 'handoffs',
    # Substring-adjacent names must NOT be caught: matching is exact basename.
    'node-modules-tutorial', 'coverage-policy', 'test-strategy',
    'building-a-parser', 'output-formats',
])
def test_knowledge_directory_names_are_not_skipped(name):
    assert name not in DEFAULT_SKIP_DIRS


@pytest.mark.parametrize('name', ['coverage', '_build', 'Pods', 'lcov-report'])
def test_ambiguous_directory_name_is_not_assumed_to_be_generated_output(name):
    """A generic basename cannot prove that a directory is generated."""
    assert name not in DEFAULT_SKIP_DIRS


def test_a_repo_copy_inside_a_sandbox_never_reaches_admission(tmp_path):
    """The end-to-end property: the duplicate is gone before any content gate.

    Byte-identical content in both places, so only the PATH can separate them.
    """
    body = '# Audit\n\nDecisions about the audit trail.\n' * 5
    real = tmp_path / 'docs'
    real.mkdir()
    (real / 'audit.md').write_text(body, encoding='utf-8')

    sandbox = tmp_path / '.stryker-tmp' / 'sandbox-AbCdEf' / 'docs'
    sandbox.mkdir(parents=True)
    (sandbox / 'audit.md').write_text(body, encoding='utf-8')

    candidates, _ = discover_candidates(tmp_path)
    paths = [c.rel_path.replace('\\', '/') for c in candidates]

    assert any(p.endswith('docs/audit.md') for p in paths)
    assert not any('stryker' in p for p in paths), (
        f'sandbox copy reached admission: {paths}'
    )


def test_local_history_copies_do_not_multiply_a_document(tmp_path):
    """Editor local history keeps one copy per save; each would recall."""
    real = tmp_path / 'docs'
    real.mkdir()
    (real / 'lessons.md').write_text('# Lessons\n\nReal content.\n' * 5,
                                     encoding='utf-8')
    history = tmp_path / '.history' / 'docs'
    history.mkdir(parents=True)
    for stamp in ('20260101120000', '20260102120000', '20260103120000'):
        (history / f'lessons_{stamp}.md').write_text(
            '# Lessons\n\nReal content.\n' * 5, encoding='utf-8',
        )

    candidates, _ = discover_candidates(tmp_path)
    paths = [c.rel_path.replace('\\', '/') for c in candidates]

    assert sum('lessons' in p for p in paths) == 1, paths
