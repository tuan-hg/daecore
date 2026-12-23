"""Opening a project's file for a reply: what is never opened, and a drive that does not answer."""
from __future__ import annotations

import itertools
import os
import threading
import time

import pytest

from daecore.paths import home
from daecore.workspace import files
from daecore.workspace.files import FILE_BYTES_MAX, FileText, FileUnread, ProjectFiles
from tests._authority_fixtures import write_authority

pytestmark = pytest.mark.usefixtures('configuration_authority')


@pytest.fixture(autouse=True)
def _projects(tmp_path, monkeypatch):
    """Two registered projects without patterns of their own, on a drive given all the time it needs."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    (tmp_path / 'home').mkdir()
    write_authority(home(), workspace_ids=('ws-app', 'ws-other'))
    monkeypatch.setattr(files, 'ANSWER_SECONDS', 60)


def _project(tmp_path, name='app'):
    root = tmp_path / name
    root.mkdir()
    return root


def _write(root, path, data):
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_bytes(data if isinstance(data, bytes) else data.encode('utf-8'))


def _opens(monkeypatch):
    """The name of each file opened from here on, in order."""
    opened, read = [], files.read_regular_observation
    monkeypatch.setattr(files, 'read_regular_observation',
                        lambda path, **options: opened.append(path.name) or read(path, **options))
    return opened


def _reason(opened, path):
    with pytest.raises(FileUnread) as unread:
        opened.read('ws-app', path)
    return unread.value.reason


def test_a_file_reads_as_it_is_now_with_its_line_ends_evened(tmp_path) -> None:
    root = _project(tmp_path)
    _write(root, 'src/client.py', b'\xef\xbb\xbfMAX_RETRIES = 3\r\n')
    opened = ProjectFiles({'ws-app': str(root)})
    assert opened.read('ws-app', 'src/client.py') == FileText('src/client.py', 'MAX_RETRIES = 3\n')
    assert opened.read('ws-app', 'src/other.py') is None
    _write(root, 'src/client.py', 'MAX_RETRIES = 30\n')
    # One reply sees one state of a file; the next opens it again.
    assert opened.read('ws-app', 'src/client.py').text == 'MAX_RETRIES = 3\n'
    assert ProjectFiles({'ws-app': str(root)}).read('ws-app', 'src/client.py').text == 'MAX_RETRIES = 30\n'


@pytest.mark.parametrize(('path', 'data', 'reason'), [
    ('.env', 'TOKEN = 1\n', 'private'),
    ('deploy/.env.production', 'TOKEN = 1\n', 'private'),
    ('.git/config', '[core]\n', 'private'),
    ('secrets/keys.py', 'KEY = 1\n', 'ignored'),
    ('big.py', b'x' * (FILE_BYTES_MAX + 1), 'too_large'),
    ('tool.exe', b'MZ\x00\x01', 'not_text'),
])
def test_a_file_daecore_may_not_or_cannot_read_is_never_shown(tmp_path, path, data, reason) -> None:
    root = _project(tmp_path)
    _write(root, '.gitignore', 'secrets/\n')
    _write(root, '.git/HEAD', 'ref: refs/heads/main\n')
    _write(root, path, data)
    assert _reason(ProjectFiles({'ws-app': str(root)}), path) == reason


def test_a_path_in_another_case_is_the_file_its_folders_name(tmp_path) -> None:
    """A rule that closes a folder must close it under every spelling the disk accepts. A disk that tells the spellings
    apart has no such file."""
    root = _project(tmp_path)
    _write(root, '.gitignore', 'private/\n')
    _write(root, '.git/HEAD', 'ref: refs/heads/main\n')
    _write(root, 'Src/Client.py', 'MAX_RETRIES = 3\n')
    _write(root, 'private/keys.py', 'KEY = 1\n')
    opened = ProjectFiles({'ws-app': str(root)})
    if not (root / 'PRIVATE').exists():
        assert opened.read('ws-app', 'SRC/client.PY') is None and opened.read('ws-app', 'PRIVATE/keys.py') is None
        return
    assert opened.read('ws-app', 'SRC/client.PY').path == 'Src/Client.py'
    assert _reason(opened, 'PRIVATE/keys.py') == 'ignored'


def test_only_a_file_inside_the_project_is_opened(tmp_path) -> None:
    root = _project(tmp_path)
    (root / 'src').mkdir()
    _write(tmp_path, 'outside.py', 'SECRET = 1\n')
    opened = ProjectFiles({'ws-app': str(root)})
    assert _reason(opened, '../outside.py') == 'private'
    assert opened.read('ws-app', 'src') is None


def test_a_projects_own_patterns_keep_a_file_closed(tmp_path) -> None:
    root = _project(tmp_path)
    _write(root, 'src/client.py', 'MAX_RETRIES = 3\n')
    _write(root, 'drafts/client.py', 'MAX_RETRIES = 9\n')
    write_authority(home(), workspace_ids=('ws-app',),
                    stanza_bodies={'ws-app': '[workspace."ws-app".ignore]\npatterns = ["drafts/"]'})
    opened = ProjectFiles({'ws-app': str(root)})
    assert opened.read('ws-app', 'src/client.py') is not None
    assert _reason(opened, 'drafts/client.py') == 'ignored'


@pytest.mark.parametrize(('path', 'words'), [
    ('src/build/made.py', 'the pattern "build/" in .gitignore leaves out src/build'),
    ('src/old.py', 'the pattern "old.py" in src/.gitignore leaves out src/old.py'),
    ('local/a.py', 'the pattern "/local" in .git/info/exclude leaves out local'),
    ('drafts/a.py', 'the pattern "drafts/" in daecore.toml leaves out drafts'),
    ('mine/a.py', 'the pattern "mine/" in your Git ignore settings leaves out mine'),
])
def test_an_ignored_file_names_the_rule_that_leaves_it_out(tmp_path, path, words) -> None:
    root = _project(tmp_path)
    _write(tmp_path, 'my-ignores', 'mine/\n')
    for name, data in (('.git/HEAD', 'ref: refs/heads/main\n'), ('.gitignore', '# Output\nbuild/\n'), ('src/.gitignore', 'old.py\n'),
                       ('.git/info/exclude', '/local\n'), (path, 'x = 1\n'),
                       ('.git/config', f'[core]\n\texcludesFile = {(tmp_path / "my-ignores").as_posix()}\n')):
        _write(root, name, data)
    write_authority(home(), workspace_ids=('ws-app',),
                    stanza_bodies={'ws-app': '[workspace."ws-app".ignore]\npatterns = ["drafts/"]'})
    opened = ProjectFiles({'ws-app': str(root)})
    for _asked in range(2):
        with pytest.raises(FileUnread) as unread:
            opened.read('ws-app', path)
        assert unread.value.closed and unread.value.detail == words


def test_a_settings_mistake_is_named_and_keeps_every_file_closed(tmp_path) -> None:
    """The invalid file may add a rule, so the last accepted copy cannot say which files stay closed."""
    root = _project(tmp_path)
    _write(root, 'src/client.py', 'MAX_RETRIES = 3\n')
    settings = home() / 'daecore.toml'
    accepted = settings.read_bytes()
    (home() / 'daecore.toml.last-valid').write_bytes(accepted)
    settings.write_bytes(accepted + b'\n[daemon]\nkeep_runing = true\n')
    opened = ProjectFiles({'ws-app': str(root)})
    for _asked in range(2):
        with pytest.raises(FileUnread) as unread:
            opened.read('ws-app', 'src/client.py')
        assert not unread.value.closed and (unread.value.reason, unread.value.detail) == (
            'settings_invalid', 'daecore.toml: daemon.keep_runing is not a known setting; did you mean daemon.keep_running?')
    settings.write_bytes(accepted)
    assert ProjectFiles({'ws-app': str(root)}).read('ws-app', 'src/client.py').text == 'MAX_RETRIES = 3\n'


def test_a_reader_of_a_whole_store_keeps_few_files(tmp_path, monkeypatch) -> None:
    root = _project(tmp_path)
    for name in ('a.py', 'b.py', 'c.py'):
        _write(root, name, name)
    opened = _opens(monkeypatch)
    monkeypatch.setattr(files, 'FILES_KEPT', 2)
    project = ProjectFiles({'ws-app': str(root)})
    for name in ('a.py', 'b.py', 'a.py', 'c.py', 'a.py', 'b.py'):
        assert project.read('ws-app', name).text == name
    assert opened == ['a.py', 'b.py', 'c.py', 'b.py']


def test_an_unchanged_file_is_opened_once_for_many_replies(tmp_path, monkeypatch) -> None:
    root = _project(tmp_path)
    _write(root, 'client.py', 'MAX_RETRIES = 3\n')
    hour_ago = time.time() - 3600
    os.utime(root / 'client.py', (hour_ago, hour_ago))
    opened = _opens(monkeypatch)
    read = lambda: ProjectFiles({'ws-app': str(root)}).read('ws-app', 'client.py').text  # noqa: E731
    assert [read(), read(), read()] == ['MAX_RETRIES = 3\n'] * 3 and opened == ['client.py']
    # An edit of the same size is seen. A file changed just now is opened each time, since a second edit within one tick
    # of the clock would leave its time as it is.
    _write(root, 'client.py', 'MAX_RETRIES = 4\n')
    assert [read(), read()] == ['MAX_RETRIES = 4\n'] * 2 and opened == ['client.py'] * 3
    # The rules decide first, so a kept file that the project ignores now is not shown.
    os.utime(root / 'client.py', (hour_ago + 60, hour_ago + 60))
    assert read() == 'MAX_RETRIES = 4\n'
    _write(root, '.git/HEAD', 'ref: refs/heads/main\n')
    _write(root, '.gitignore', 'client.py\n')
    assert _reason(ProjectFiles({'ws-app': str(root)}), 'client.py') == 'ignored'


def test_the_texts_a_process_keeps_have_a_limit(tmp_path, monkeypatch) -> None:
    root = _project(tmp_path)
    hour_ago = time.time() - 3600
    for name in ('a.py', 'b.py', 'c.py'):
        _write(root, name, 'x' * 10)
        os.utime(root / name, (hour_ago, hour_ago))
    monkeypatch.setattr(files, 'KEPT_BYTES_MAX', 25)
    opened = _opens(monkeypatch)
    for name in ('a.py', 'b.py', 'c.py', 'b.py', 'a.py'):
        ProjectFiles({'ws-app': str(root)}).read('ws-app', name)
    assert opened == ['a.py', 'b.py', 'c.py', 'a.py']


def test_a_folder_that_is_missing_never_reads_as_a_missing_file(tmp_path) -> None:
    assert _reason(ProjectFiles({'ws-app': str(tmp_path / 'unplugged')}), 'src/client.py') == 'unreadable'
    assert _reason(ProjectFiles({}), 'src/client.py') == 'unreadable'


def test_a_drive_that_does_not_answer_is_asked_once_and_holds_no_other_project(tmp_path, monkeypatch) -> None:
    dead, healthy = _project(tmp_path, 'dead'), _project(tmp_path, 'healthy')
    for root in (dead, healthy):
        _write(root, 'src/client.py', 'MAX_RETRIES = 3\n')
        _write(root, 'src/server.py', 'PORT = 80\n')
    answers, asked = threading.Event(), []
    read = files.read_regular_observation

    def hanging(path, **options):
        asked.append(path.name)
        if path.is_relative_to(dead.resolve()):
            answers.wait()
        return read(path, **options)

    monkeypatch.setattr(files, 'read_regular_observation', hanging)
    roots = {'ws-app': str(dead), 'ws-other': str(healthy)}
    try:
        monkeypatch.setattr(files, 'ANSWER_SECONDS', .05)
        assert _reason(ProjectFiles(roots), 'src/client.py') == 'not_answering'
        monkeypatch.setattr(files, 'ANSWER_SECONDS', 60)
        # Neither another file nor a later reply waits for that drive, and another project still answers.
        assert _reason(ProjectFiles(roots), 'src/client.py') == 'not_answering'
        assert _reason(ProjectFiles(roots), 'src/server.py') == 'not_answering'
        assert ProjectFiles(roots).read('ws-other', 'src/client.py').text == 'MAX_RETRIES = 3\n'
        assert asked == ['client.py', 'client.py']
    finally:
        answers.set()
    for thread in threading.enumerate():
        if thread.name == 'daecore-project-file':
            thread.join()
    assert ProjectFiles(roots).read('ws-app', 'src/server.py').text == 'PORT = 80\n'


def test_a_slow_drive_answers_for_the_first_files_of_a_reply_only(tmp_path) -> None:
    root = _project(tmp_path)
    names = [f'{number}.py' for number in range(8)]
    for name in names:
        _write(root, name, 'x = 1\n')

    def answered(seconds):
        """The files that one reply reads when each takes this long."""
        looks = itertools.count()
        project, found = ProjectFiles({'ws-app': str(root)}, clock=lambda: next(looks) * seconds), []
        for name in names:
            try:
                project.read('ws-app', name)
            except FileUnread as unread:
                assert unread.reason == 'not_answering'
            else:
                found.append(name)
        return found

    assert answered(.3) == names[:4]
    # A file read for the first time takes about ten milliseconds while a virus scanner looks at it.
    assert answered(.01) == names
