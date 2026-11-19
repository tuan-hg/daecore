"""Ignored entries are described without reading or entering them."""
import subprocess
from pathlib import Path

import pytest

from daecore.config import SourceConfig
from daecore.named_references import NamedReference
from daecore.retrieval import name_scan
from tests.retrieval.test_name_scan import files, observe, write

pytest_plugins = ('tests.retrieval.test_name_scan',)


def test_scan_records_files_and_pruned_directories_and_respects_declared_files(workspace, monkeypatch):
    root, _ = workspace
    write(root, 'file.html')
    write(root, 'directory.json/hidden.py')
    write(root, 'declared.json')
    opened = []
    real_read = name_scan.read_regular_observation

    def read(path, **options):
        opened.append(path.relative_to(root).as_posix())
        return real_read(path, **options)

    monkeypatch.setattr(name_scan, 'read_regular_observation', read)
    scan = observe(workspace, ignore_patterns=('*.html', '*.json'),
                   declared_sources=(SourceConfig(name='explicit', path='declared.json'),))
    assert scan.complete
    assert scan.coverage.hidden == (('directory.json', 'directory.json', 'directory'),
                                    ('file.html', 'file.html', 'file'))
    assert set(files(workspace, scan)) == {'declared.json'}
    assert opened == []


@pytest.mark.parametrize('change', ('type', 'alias'))
def test_hidden_entry_type_and_target_are_rechecked(workspace, monkeypatch, change):
    root, _ = workspace
    if change == 'type':
        hidden = write(root, 'a.html')
    else:
        target = write(root, 'target.html')
        hidden = root / 'a.html'
        try:
            hidden.symlink_to(target)
        except OSError as exc:
            pytest.skip(f'symbolic links unavailable: {exc}')
    write(root, 'z.py')
    real_read = name_scan.read_regular_observation

    def read(path, **options):
        hidden.unlink()
        if change == 'type':
            hidden.mkdir()
        else:
            hidden.symlink_to(root / 'z.py')
        return real_read(path, **options)

    monkeypatch.setattr(name_scan, 'read_regular_observation', read)
    scan = observe(workspace, ignore_patterns=('*.html',))
    assert not scan.complete and scan.coverage is None
    assert scan.error == 'FileChangedError'


def test_alias_cannot_read_ignore_files_inside_an_excluded_physical_ancestor(workspace, monkeypatch):
    from tests.core.test_rooted_file_read import _alias

    root, _ = workspace
    (root / '.git').mkdir()
    (root / '.git/HEAD').write_text('ref: refs/heads/main\n')
    (root / '.git/config').write_text('[core]\nignorecase = false\n')
    (root / '.gitignore').write_text('hidden/\n')
    write(root, 'hidden/deep/code.py')
    write(root, 'hidden/.gitignore', b'!deep/\n')
    _alias(root / 'alias', root / 'hidden/deep')
    read = Path.read_bytes

    def guarded(path):
        assert not path.resolve().is_relative_to(root / 'hidden'), 'read bytes inside an ignored directory'
        return read(path)

    monkeypatch.setattr(Path, 'read_bytes', guarded)
    scan = observe(workspace)
    assert scan.complete
    assert not files(workspace, scan).keys() & {'alias/code.py', 'hidden/deep/code.py'}
    assert ('alias', 'hidden/deep', 'directory') in scan.coverage.hidden


def test_an_alias_into_a_linked_worktree_keeps_the_name_check_running(workspace):
    from tests.core.test_rooted_file_read import _alias

    root, _ = workspace
    write(root, 'src/main.py')

    def git(*args):
        subprocess.run(['git', '-c', 'user.name=probe', '-c', 'user.email=probe@example.invalid', *args],
                       cwd=root, check=True, capture_output=True)

    git('init', '-q', '-b', 'main')
    git('add', '-A')
    git('commit', '-q', '-m', 'init')
    git('worktree', 'add', '-q', '-b', 'side', 'side')
    before = observe(workspace)
    _alias(root / 'alias', root / 'side' / 'src')

    scan = observe(workspace)
    assert scan.complete and set(files(workspace, scan)) == {'src/main.py'}
    assert scan.coverage.hidden == () and scan.coverage.comparable(
        before.coverage, NamedReference('old_name', frozenset({'identifier'})))
