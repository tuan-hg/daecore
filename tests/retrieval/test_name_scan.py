"""Real workspace observations and their encrypted derived cache."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from daecore.config import SourceConfig, packaged_default_ignore_patterns
from daecore.name_presence import NameMatcher
from daecore.named_references import NamedReference, extract_names
from daecore.retrieval import name_scan
from daecore.storage.index.chunk_projection import init_schema
from daecore.storage.index.connections import open_db
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.name_inventory import (
    inventory_files,
    name_inventory_faults,
    read_scan,
)
from daecore.storage.index.profiles import (
    EmbeddingCompatibilityEvidence,
    check_version_drift,
    verify_schema,
)


@pytest.fixture
def workspace(tmp_path, generation_publication_authority):
    root = tmp_path / 'workspace'
    root.mkdir()
    conn = open_db(tmp_path / 'index.db', encryption_key=b'n' * 32)
    init_schema(conn, embed_dim=4)
    try:
        yield root, conn
    finally:
        conn.close()


def observe(workspace, **options):
    root, conn = workspace
    return name_scan.scan_workspace(conn, root=root, workspace_id='ws-example',
                                    policy_hash='policy', boot_id='boot', **options)


def files(workspace, scan):
    _, conn = workspace
    conn.execute('BEGIN')
    try:
        return {item.path: item for item in inventory_files(conn, scan)}
    finally:
        conn.rollback()


def write(root, name, data=b'content'):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def while_visited(monkeypatch, action):
    """Run ``action`` with each path just before the scan looks at it. From a folder's fourth file on, Windows takes
    paths from the folder's listing instead."""
    resolve = name_scan.resolved_logical_path

    def visited(path):
        action(Path(path))
        return resolve(path)

    monkeypatch.setattr(name_scan, 'resolved_logical_path', visited)


def test_a_scan_lists_files_without_opening_them_and_checks_each_spelling_once(workspace, monkeypatch):
    import builtins
    import os

    root, _ = workspace
    for name in ('file.py', 'guide.md', 'config.toml'):
        write(root, name, b'words inside the file')
    opened, taken, checks = [], [], []

    def watched(real):
        def call(path, *args, **options):
            opened.append(str(path))
            return real(path, *args, **options)
        return call

    def reading(*args, real=os.read):
        taken.append(real(*args))
        return taken[-1]

    for module, name in ((os, 'open'), (builtins, 'open')):
        monkeypatch.setattr(module, name, watched(getattr(module, name)))
    # Windows opens a checked file through a handle, which only its reads show.
    monkeypatch.setattr(os, 'read', reading)
    ignored = name_scan.WorkspaceIgnore.is_ignored

    def policy_read(policy, path, *, is_dir):
        checks.append(path)
        return ignored(policy, path, is_dir=is_dir)

    monkeypatch.setattr(name_scan.WorkspaceIgnore, 'is_ignored', policy_read)
    scan = observe(workspace)
    assert scan.complete and scan.files_seen == 3
    assert not [path for path in opened if path.endswith(('.py', '.md', '.toml'))]
    assert b'words inside the file' not in b''.join(taken)
    assert sorted(checks) == ['config.toml', 'file.py', 'guide.md']


def test_every_kind_of_file_witnesses_its_own_name_and_no_other(workspace):
    root, _ = workspace
    for path in ('src/main.py', 'data.json', 'binary.py', 'guide.md'):
        write(root, path, b'\0 other.py')
    scan = observe(workspace)
    assert scan.complete and scan.files_seen == 4
    matcher = NameMatcher(extract_names('`main.py` `src/main.py` `data.json` `binary.py` `lib/main.py` `Main.py` `other.py`'))
    matched = {reference.value for path in files(workspace, scan)
               for reference in matcher.matching_references((root / path).as_posix())}
    assert matched == {'main.py', 'src/main.py', 'data.json', 'binary.py'}


def test_deletion_and_new_content_keep_coverage(workspace):
    root, _ = workspace
    gone = write(root, 'gone.py')
    write(root, 'kept.py')
    first = observe(workspace)
    gone.unlink()
    second = observe(workspace)
    assert first.coverage_hash == second.coverage_hash
    assert 'gone.py' not in files(workspace, second)
    write(root, 'kept.py', b'\0new_binary')
    third = observe(workspace)
    assert third.complete and third.coverage_hash == second.coverage_hash and 'kept.py' in files(workspace, third)


def test_the_shipped_ignore_lines_leave_test_fixture_and_template_folders_in_view(workspace):
    """A name moved into a test, fixture or template folder still exists; the name check must see it there."""
    root, _ = workspace
    for rel in ('tests/test_worker.py', 'test/helper.py', 'fixtures/sample.py', 'templates/page.py',
                'node_modules/pkg/index.py'):
        write(root, rel)
    scan = observe(workspace, ignore_patterns=packaged_default_ignore_patterns())
    assert scan.complete
    assert set(files(workspace, scan)) == {
        'tests/test_worker.py', 'test/helper.py', 'fixtures/sample.py', 'templates/page.py',
    }


def test_ignore_rules_and_declared_overrides_share_membership(workspace):
    root, _ = workspace
    (root / '.git').mkdir()
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    write(root, '.gitignore', b'generated/\n')
    write(root, 'generated/keep.py')
    write(root, 'generated/ignored.py')
    write(root, 'src/main.py')
    source = SourceConfig(name='explicit', path='generated', files=('/keep.py',))
    first = observe(workspace, declared_sources=(source,))
    assert first.complete
    assert set(files(workspace, first)) == {'.gitignore', 'src/main.py', 'generated/keep.py'}
    declared = observe(workspace, declared_sources=(source,), discovery_enabled=False)
    assert declared.complete and set(files(workspace, declared)) == {'generated/keep.py'}


@pytest.mark.parametrize('failure', ['cancelled', 'unreadable', 'authority'])
def test_incomplete_scan_cannot_expose_an_absence_inventory(workspace, monkeypatch, failure):
    root, conn = workspace
    write(root, 'known.py')
    assert observe(workspace).complete
    options = {}
    if failure == 'unreadable':
        from daecore import filesystem_walk

        def denied(path):
            raise PermissionError(str(path))

        monkeypatch.setattr(filesystem_walk.os, 'scandir', denied)
    elif failure == 'authority':
        options['verify_current'] = lambda: False
    if failure == 'cancelled':
        # A cancelled scan ends its round instead of returning, and still records itself as incomplete.
        with pytest.raises(InterruptedError):
            observe(workspace, cancelled=lambda: True)
        scan = read_scan(conn, 'ws-example')
    else:
        scan = observe(workspace, **options)
    assert not scan.complete and scan.error and scan.finished_at is not None
    assert read_scan(conn, 'ws-example') == scan
    with pytest.raises(ValueError, match='incomplete'):
        files(workspace, scan)


def test_missing_workspace_and_replaced_root_are_unknown(workspace):
    root, _ = workspace
    root.rmdir()
    missing = observe(workspace)
    assert not missing.complete
    root.mkdir()
    replaced = observe(workspace, expected_root_identity='another root')
    assert not replaced.complete


def test_a_file_that_turns_into_a_folder_while_listed_proves_nothing(workspace, monkeypatch):
    root, _ = workspace
    write(root, 'changing.py')

    def becomes_a_folder(path):
        if path.name == 'changing.py' and path.is_file():
            path.unlink()
            path.mkdir()

    while_visited(monkeypatch, becomes_a_folder)
    scan = observe(workspace)
    assert scan.complete and 'changing.py' not in files(workspace, scan)
    assert ('changing.py', 'unstable') in scan.coverage.excluded


def test_ordinary_work_during_a_scan_does_not_fail_it(workspace, monkeypatch):
    """Files edited, removed or cleaned up while a scan runs are listed as they are now."""
    import shutil

    root, _ = workspace
    (root / '.git').mkdir()
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    write(root, '.gitignore', b'build/\n')
    write(root, 'build/output.py')
    for name in ('edited', 'kept', 'removed'):
        write(root, f'src/{name}.py')
    quiet = observe(workspace)
    assert quiet.complete and ('build', 'build', 'directory') in quiet.coverage.hidden

    def work_happens(path):
        if path.name == 'edited.py':
            path.write_bytes(b'saved_again')
        elif path.name == 'removed.py':
            path.unlink(missing_ok=True)
        elif path.name == 'kept.py':
            shutil.rmtree(root / 'build', ignore_errors=True)  # an ignored folder is cleaned up

    while_visited(monkeypatch, work_happens)
    busy = observe(workspace)

    assert busy.complete and busy.error is None
    seen = files(workspace, busy)
    assert set(seen) == {'.gitignore', 'src/edited.py', 'src/kept.py'}
    # Nothing was left out and the removed folder hides nothing, so absence stays comparable.
    assert busy.coverage.excluded == quiet.coverage.excluded and busy.coverage.hidden == ()


def test_a_folder_removed_after_it_was_listed_does_not_fail_the_scan(workspace, monkeypatch):
    from daecore import filesystem_walk

    root, _ = workspace
    write(root, 'kept.py')
    scratch = write(root, 'temporary/scratch.py')
    scandir = filesystem_walk.os.scandir

    def removed_before_opening(path):
        if str(path).endswith('temporary'):
            scratch.unlink()
            scratch.parent.rmdir()
        return scandir(path)

    monkeypatch.setattr(filesystem_walk.os, 'scandir', removed_before_opening)
    scan = observe(workspace)
    assert scan.complete and set(files(workspace, scan)) == {'kept.py'}


def test_a_folder_that_cannot_be_examined_is_not_taken_for_removed(workspace, monkeypatch):
    """Denied access hides what a folder holds, so the scan cannot judge any name as gone."""
    import os

    from daecore import filesystem_walk

    root, _ = workspace
    write(root, 'kept.py')
    write(root, 'locked/inside.py')

    def refused(real):
        def call(path, *args, **kwargs):
            if str(path).rstrip('\\/').endswith('locked'):
                raise PermissionError(str(path))
            return real(path, *args, **kwargs)
        return call

    for name in ('scandir', 'lstat', 'stat'):
        monkeypatch.setattr(filesystem_walk.os, name, refused(getattr(os, name)))
    # The operating system's own existence test reports a denied path as absent.
    exists = os.path.exists
    monkeypatch.setattr(os.path, 'exists', lambda path: not str(path).rstrip('\\/').endswith('locked') and exists(path))
    assert not observe(workspace).complete


def test_index_layout_requires_the_inventory_tables_without_repairing_them(workspace):
    _, conn = workspace
    assert name_inventory_faults(conn) == []
    conn.execute('DROP TABLE name_files')
    conn.commit()
    assert name_inventory_faults(conn) == ['name_files']
    with pytest.raises(SchemaMismatchError):
        init_schema(conn, embed_dim=4)
    with pytest.raises(SchemaMismatchError, match='name_files'):
        verify_schema(conn, embed_dim=4)
    compatibility = EmbeddingCompatibilityEvidence('test', None, None, None, {})
    drift = check_version_drift(conn, embed_dim=4, compatibility=compatibility)
    assert 'name_files' in drift.message
    assert name_inventory_faults(conn) == ['name_files']


def test_clock_regression_never_completes_a_scan(workspace):
    times = iter([20.0, 10.0])
    scan = observe(workspace, clock=lambda: next(times))
    assert not scan.complete and scan.error == 'clock moved backwards'


def test_file_names_are_stored_only_inside_the_encrypted_index(workspace):
    root, conn = workspace
    write(root, 'private_unique_name.py')
    assert 'private_unique_name.py' in files(workspace, observe(workspace))
    path = Path(conn.execute('PRAGMA database_list').fetchone()[2])
    conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    assert b'private_unique_name' not in path.read_bytes()


def test_aliases_keep_each_lexical_path_but_cycles_do_not_expand(workspace):
    from tests.core.test_rooted_file_read import _alias

    root, _ = workspace
    write(root, 'real/module.py')
    _alias(root / 'alias', root / 'real')
    _alias(root / 'real' / 'cycle', root)
    scan = observe(workspace)
    assert scan.complete
    assert set(files(workspace, scan)) == {'alias/module.py', 'real/module.py'}


def test_an_outside_alias_is_excluded(workspace):
    from tests.core.test_rooted_file_read import _alias

    root, _ = workspace
    outside = root.parent / 'outside'
    write(outside, 'secret.py', b'never_read_this_name')
    _alias(root / 'escape', outside)
    scan = observe(workspace)
    assert scan.complete and not files(workspace, scan) and ('escape', 'outside') in {
        (path, reason.replace('resolves outside workspace', 'outside')) for path, reason in scan.coverage.excluded}


def test_a_scan_cancelled_partway_is_incomplete_and_the_next_one_lists_every_file(workspace, monkeypatch):
    root, _ = workspace
    for name in ('a.py', 'b.py', 'c.py'):
        write(root, name)
    seen = []
    while_visited(monkeypatch, lambda path: seen.append(path.name) if path.suffix else None)
    # A cancelled scan ends its round, and records that it stopped.
    with pytest.raises(InterruptedError):
        observe(workspace, cancelled=lambda: bool(seen))
    partial = read_scan(workspace[1], 'ws-example')
    assert not partial.complete and seen == ['a.py']
    complete = observe(workspace)
    assert complete.complete and complete.files_seen == 3


def test_a_declared_folder_walk_cancelled_once_still_ends_its_round(workspace):
    root, conn = workspace
    write(root, 'generated/keep.py')
    source = SourceConfig(name='explicit', path='generated', files=('/keep.py',))
    # The walk sees the cancellation and returns a cancelled receipt; the signal clears before anything
    # else asks, as a finished maintenance pause does. The receipt alone must end the round.
    signals = iter([True])
    with pytest.raises(InterruptedError):
        observe(workspace, declared_sources=(source,), discovery_enabled=False,
                cancelled=lambda: next(signals, False))
    scan = read_scan(conn, 'ws-example')
    assert not scan.complete and scan.error == 'InterruptedError'


def test_a_declared_folder_walk_cancelled_after_an_outside_link_still_ends_its_round(workspace, monkeypatch):
    import os

    from tests.eligibility.test_walker_traversal import _directory_symlink_or_skip

    root, conn = workspace
    outside = root.parent / 'outside'
    write(outside, 'elsewhere.py')
    write(root, 'generated/b-later/keep.py')
    _directory_symlink_or_skip(outside, root / 'generated' / 'a-away')
    # The walk takes folders in name order: it meets the link to a folder outside the project first, and is
    # cancelled while it reads the next folder.
    reading_later, scandir = [], os.scandir

    def listing(path):
        reading_later.append(os.path.basename(os.fspath(path)) == 'b-later')
        return scandir(path)

    monkeypatch.setattr(os, 'scandir', listing)
    source = SourceConfig(name='explicit', path='generated', files=('*.py',))
    with pytest.raises(InterruptedError):
        observe(workspace, declared_sources=(source,), discovery_enabled=False, cancelled=lambda: any(reading_later))
    assert any(reading_later)
    scan = read_scan(conn, 'ws-example')
    assert not scan.complete and scan.error == 'InterruptedError'


def test_a_cancellation_one_walk_sees_stops_the_scans_other_walks(workspace, monkeypatch):
    import os

    root, conn = workspace
    write(root, 'src/main.py')
    write(root, 'generated/keep.py')
    listed, scandir = [], os.scandir

    def listing(path):
        listed.append(os.path.basename(os.fspath(path)))
        return scandir(path)

    monkeypatch.setattr(os, 'scandir', listing)
    source = SourceConfig(name='explicit', path='generated', files=('/keep.py',))
    # Discovery's walk sees the cancellation first, and it clears before anything else asks; the declared
    # folder's walk still stops instead of listing its folder.
    signals = iter([True])
    with pytest.raises(InterruptedError):
        observe(workspace, declared_sources=(source,), cancelled=lambda: next(signals, False))
    assert 'generated' not in listed
    scan = read_scan(conn, 'ws-example')
    assert not scan.complete and scan.error == 'InterruptedError'


def test_ignore_policy_narrowing_changes_coverage_without_claiming_deletion(workspace):
    root, _ = workspace
    write(root, 'src/old.py')
    before = observe(workspace)
    after = observe(workspace, ignore_patterns=('src/',))
    assert before.complete and after.complete and not files(workspace, after)
    assert before.coverage_hash != after.coverage_hash


def test_ignore_comments_do_not_change_name_coverage(workspace):
    root, conn = workspace
    git_case(root, 'false')
    write(root, 'src/old.py')
    write(root, '.gitignore', b'# Old explanation\ngenerated/\n')
    before = observe(workspace)
    write(root, '.gitignore', b'# New explanation\r\n\r\ngenerated/  \r\n')
    after = name_scan.scan_workspace(conn, root=root, workspace_id='ws-example',
                                    policy_hash='new-policy-publication', boot_id='boot')
    assert before.complete and after.complete
    assert before.coverage_hash == after.coverage_hash
    assert before.policy_hash != after.policy_hash
    write(root, '.gitignore', b'src/\n')
    narrowed = observe(workspace)
    assert narrowed.complete and narrowed.coverage_hash != after.coverage_hash
    assert 'src/old.py' not in files(workspace, narrowed)


def test_empty_ignore_file_does_not_invalidate_existing_name_coverage(workspace):
    root, _ = workspace
    git_case(root, 'false')
    write(root, 'src/old.py')
    before = observe(workspace)
    write(root, '.gitignore', b'# No matching rules\n')
    assert observe(workspace).coverage_hash == before.coverage_hash


def test_nonmatching_declared_rules_preserve_coverage_with_shared_directories(workspace):
    root, _ = workspace
    write(root, 'src/old.py')
    # Like Git, the pattern owner treats an unterminated bracket as no match.
    empty = SourceConfig(name='empty', path='src', files=('[',))
    source = SourceConfig(name='selected', path='src', files=('/old.py',))
    before = observe(workspace, declared_sources=(empty, source), discovery_enabled=False)
    unchanged = SourceConfig(name='selected', path='src', files=('[', '/old.py'))
    after = observe(workspace, declared_sources=(empty, unchanged), discovery_enabled=False)
    assert before.complete and after.complete
    assert before.coverage_hash == after.coverage_hash
    assert set(files(workspace, after)) == {'src/old.py'}


def test_declared_file_becoming_an_unselected_folder_changes_coverage(workspace):
    root, _ = workspace
    anchor = write(root, 'anchor.py')
    before = observe(workspace, declared_sources=(SourceConfig(name='explicit', path='anchor.py'),),
                     discovery_enabled=False)
    assert before.complete and set(files(workspace, before)) == {'anchor.py'}
    anchor.unlink()
    anchor.mkdir()
    write(root, 'anchor.py/other.py')
    after = observe(workspace, declared_sources=(SourceConfig(name='explicit', path='anchor.py', files=('[',)),),
                    discovery_enabled=False)
    assert after.complete and not files(workspace, after)
    assert before.coverage_hash != after.coverage_hash


def git_case(root, value):
    (root / '.git').mkdir(exist_ok=True)
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (root / '.git' / 'config').write_text(f'[core]\nignorecase = {value}\n', encoding='utf-8')


def test_a_file_reached_through_an_alias_holds_back_both_spellings_while_it_changes(workspace, monkeypatch):
    """A file being written is left out under the path the scan listed and the one it resolves to."""
    from daecore.file_read import FileChangedError
    from daecore.memory.code_references.rows import UNSTABLE, NameObservation, decide_name
    from tests.core.test_rooted_file_read import _alias

    root, _ = workspace
    write(root, 'real/worker.py')
    _alias(root / 'alias', root / 'real')
    source = SourceConfig(name='code', path='alias', files=('*.py',))
    before = observe(workspace, declared_sources=(source,), discovery_enabled=False)
    assert {'alias/worker.py', 'real/worker.py'} <= set(files(workspace, before))

    def still_writing(*_args, **_kwargs):
        raise FileChangedError('the file changed while it was read')

    monkeypatch.setattr(name_scan, 'regular_file_stamp', still_writing)
    during = observe(workspace, declared_sources=(source,), discovery_enabled=False)
    assert during.complete and {('alias/worker.py', 'unstable'), ('real/worker.py', 'unstable')} <= set(
        during.coverage.excluded)

    def seen(scan, present):
        return NameObservation('ws-example', scan.scan_id, 'boot', scan.started_at, scan.finished_at,
                               scan.coverage_hash, present, coverage=scan.coverage)

    physical = NamedReference('real/worker.py', frozenset({'path'}))
    row = decide_name(None, seen(before, True), asserted_at=0, reference=physical).row
    assert decide_name(row, seen(during, False), asserted_at=0, reference=physical).outcome == UNSTABLE


def test_declared_case_narrowing_after_restart_changes_coverage(workspace):
    from daecore.ignore_policy import workspace_ignore_case

    root, _ = workspace
    git_case(root, 'true')
    write(root, 'code/LIVE.PY')
    source = SourceConfig(name='code', path='code', files=('*.py',))
    first = observe(workspace, declared_sources=(source,), discovery_enabled=False)
    assert first.complete and set(files(workspace, first)) == {'code/LIVE.PY'}
    git_case(root, 'false')
    workspace_ignore_case.cache_clear()  # The case policy is refreshed at process restart.
    second = observe(workspace, declared_sources=(source,), discovery_enabled=False)
    assert second.complete and files(workspace, second) == {}
    assert first.coverage_hash != second.coverage_hash


def test_a_linked_worktree_inside_the_workspace_is_not_scanned(workspace):
    root, _ = workspace
    write(root, 'src/main.py')

    def git(*args):
        subprocess.run(['git', '-c', 'user.name=probe', '-c', 'user.email=probe@example.invalid', *args],
                       cwd=root, check=True, capture_output=True)

    git('init', '-q', '-b', 'main')
    git('add', '-A')
    git('commit', '-q', '-m', 'init')
    before = observe(workspace)
    git('worktree', 'add', '-q', '-b', 'side', '.claude/worktrees/side')

    scan = observe(workspace)
    assert scan.complete and set(files(workspace, scan)) == {'src/main.py'}
    # Nothing in it was ever this workspace's, so skipping it hides nothing: the
    # check for names that have gone keeps working, this scan and the next.
    assert scan.coverage.hidden == ()
    gone = NamedReference('gone.py', frozenset({'filename'}))
    assert scan.coverage.hidden_by(before.coverage, gone) is None
    assert observe(workspace).coverage.hidden_by(scan.coverage, gone) is None


def test_nested_repository_case_narrowing_changes_coverage(workspace):
    root, _ = workspace
    write(root, 'nested/code.py')
    git_case(root / 'nested', 'false')
    write(root, 'nested/.gitignore', b'*.PY\n')
    first = observe(workspace)
    assert first.complete and 'nested/code.py' in files(workspace, first)
    git_case(root / 'nested', 'true')
    second = observe(workspace)
    assert second.complete and 'nested/code.py' not in files(workspace, second)
    assert first.coverage_hash != second.coverage_hash


def test_git_comparison_settings_changed_during_a_scan_make_it_incomplete(workspace, monkeypatch):
    root, _ = workspace
    write(root, 'nested/code.py')
    git_case(root / 'nested', 'false')
    # The scan reads the settings before it looks at a file, then again when it finishes.
    stamp = name_scan.regular_file_stamp

    def change_policy(info):
        git_case(root / 'nested', 'true')
        return stamp(info)

    monkeypatch.setattr(name_scan, 'regular_file_stamp', change_policy)
    scan = observe(workspace)
    assert not scan.complete and scan.error == 'FileChangedError'


def test_declared_alias_anchor_keeps_both_names_and_parser_resolution(workspace):
    from daecore.eligibility.listings import expand_paths
    from tests.core.test_rooted_file_read import _alias

    root, _ = workspace
    actual = write(root, 'real/module.py')
    _alias(root / 'alias', root / 'real')
    source = SourceConfig(name='code', path='alias', files=('*.py',))
    scan = observe(workspace, declared_sources=(source,), discovery_enabled=False)
    assert scan.complete and set(files(workspace, scan)) == {'alias/module.py', 'real/module.py'}
    assert expand_paths('alias', ('*.py',), root) == [actual]
