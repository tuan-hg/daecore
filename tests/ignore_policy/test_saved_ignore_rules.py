"""Saved coverage uses the discovery matcher's rules and coordinate systems."""
import pytest

from daecore.ignore_policy import IgnoreRules, PatternList, WorkspaceIgnore, coverage_excludes


@pytest.mark.parametrize('fold', (False, True))
@pytest.mark.parametrize(('patterns', 'path', 'directory', 'expected'), [
    ('*.py\n!keep.py', 'keep.py', False, False),
    ('*.py\n!keep.py', 'other.py', False, True),
    ('hidden/\n!hidden/keep.py', 'hidden/keep.py', False, True),
    ('cache.html/', 'cache.html', False, False),
    ('cache.html/', 'cache.html', True, True),
    ('\\!literal\n\\#literal', '!literal', False, True),
    ('\\!literal\n\\#literal', '#literal', False, True),
    ('/one.py', 'nested/one.py', False, False),
    ('**/one.py', 'nested/one.py', False, True),
])
def test_saved_pattern_decisions_match_discovery(patterns, path, directory, expected, fold):
    rules = IgnoreRules((PatternList(patterns, ignore_case=fold),))
    assert rules.is_ignored(path, is_dir=directory) is expected
    assert coverage_excludes((('', rules.coverage_rules()),), path, is_dir=directory) is expected


@pytest.mark.parametrize('nested', (False, True), ids=('workspace-below-repo', 'repo-below-workspace'))
def test_saved_workspace_scopes_keep_repository_path_transforms(tmp_path, nested):
    repo = tmp_path / 'vendor' if nested else tmp_path
    repo.mkdir(exist_ok=True)
    (repo / '.git').mkdir()
    (repo / '.git/HEAD').write_text('ref: refs/heads/main\n')
    (repo / '.git/config').write_text('[core]\nignorecase = false\n')
    (repo / 'package').mkdir()
    (repo / '.gitignore').write_text('/package/*.py\n')
    (repo / 'package/.gitignore').write_text('!keep.py\n')
    root = tmp_path if nested else repo / 'package'
    prefix = 'vendor/package/' if nested else ''
    rules = WorkspaceIgnore(root)
    paths = {prefix + 'gone.py': True, prefix + 'keep.py': False}
    for path, expected in paths.items():
        assert rules.is_ignored(path) is expected
    for path, expected in paths.items():
        assert coverage_excludes(rules.coverage_rules(), path, is_dir=False) is expected


def test_case_only_scope_change_does_not_erase_a_previous_negation():
    root = IgnoreRules((PatternList('*.py'),)).coverage_rules()
    nested = root + IgnoreRules((PatternList('!keep.py', base='Package', ignore_case=True),)).coverage_rules()
    scopes = (('', root), ('Package', nested))
    assert coverage_excludes(scopes, 'Package/keep.py', is_dir=False) is False
    assert coverage_excludes(scopes, 'package/keep.py', is_dir=False) is None
