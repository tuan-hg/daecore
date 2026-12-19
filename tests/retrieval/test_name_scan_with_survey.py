"""A name scan and a survey of one workspace share one walk of its folders, and each keeps its own result."""
from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager

import pytest

from daecore import filesystem_walk
from daecore.eligibility.survey_walk import SurveyWalk, survey_workspace
from daecore.filesystem_walk import TraversalLimits
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval import name_scan
from daecore.storage.index.chunk_projection import init_schema
from daecore.storage.index.connections import open_db
from daecore.storage.index.name_inventory import inventory_files
from tests.retrieval.test_name_scan import write

_IGNORED = ('build/',)
_SCAN = dict(workspace_id='ws-example', policy_hash='policy', boot_id='boot', ignore_patterns=_IGNORED)


@pytest.fixture
def root(tmp_path, generation_publication_authority):
    from tests.core.test_rooted_file_read import _alias

    root = tmp_path / 'workspace'
    for key in ('src/main.py', 'src/util/helpers.py', 'config.toml', 'docs/guide.md', 'notes/a.md', 'notes/b.txt',
                'build/output.py', 'build/report.md'):
        write(root, key)
    write(tmp_path / 'outside', 'secret.py', b'never_read_this_name')
    # A link that sorts before the folder it leads to, a link back to the root, and one leading outside.
    _alias(root / '0-docs', root / 'docs')
    _alias(root / 'src' / 'up', root)
    _alias(root / 'escape', tmp_path / 'outside')
    return root


@contextmanager
def _index(path):
    conn = open_db(path, encryption_key=b'n' * 32)
    init_schema(conn, embed_dim=4)
    with closing(conn):
        yield conn


@contextmanager
def _listings():
    """Count the listings of each folder, by the path it was listed through."""
    real, listed = filesystem_walk.os.scandir, Counter()

    def scandir(path):
        listed[filesystem_walk.logical_path(path)] += 1
        return real(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(filesystem_walk.os, 'scandir', scandir)
        yield listed


def _rows(conn, scan) -> dict:
    conn.execute('BEGIN')
    try:
        return {item.path: item for item in inventory_files(conn, scan)} if scan.complete else {}
    finally:
        conn.rollback()


def _same_scan(scan) -> tuple:
    """What a scan found, without the identity and times each run gives it."""
    return (scan.complete, scan.error, scan.files_seen, scan.files_read, scan.coverage_hash, scan.coverage)


def _survey(root, **options) -> SurveyWalk:
    return SurveyWalk(root, discovers=True, ignore_rules=WorkspaceIgnore(root, _IGNORED), **options)


def _alone(root, tmp_path, *, declared=(), **survey_options):
    with _index(tmp_path / 'alone.db') as conn:
        scan = name_scan.scan_workspace(conn, root=root, declared_sources=declared, **_SCAN)
        rows = _rows(conn, scan)
    survey = survey_workspace(root, declarations=declared, discovers=True, ignore_rules=WorkspaceIgnore(root, _IGNORED),
                              **survey_options)
    return scan, rows, survey


def test_one_walk_gives_each_what_it_gets_alone_and_lists_each_folder_once(root, tmp_path):
    scan_alone, rows_alone, survey_alone = _alone(root, tmp_path)
    with _listings() as separately:
        _alone(root, tmp_path / 'again')

    with _index(tmp_path / 'joint.db') as conn, _listings() as together:
        scan, survey = name_scan.scan_with_survey(name_scan.NameScanWalk(conn, root=root, **_SCAN), _survey(root))
        rows = _rows(conn, scan)

    assert scan.complete and survey.complete
    assert (_same_scan(scan), rows, survey) == (_same_scan(scan_alone), rows_alone, survey_alone)
    assert {'0-docs/guide.md', 'src/up/src/main.py'} - set(rows) == {'src/up/src/main.py'}
    assert set(survey.files) == {'docs/guide.md', 'notes/a.md'}
    # Each folder either walk lists is listed once, where separately both walks list the root and the link to the
    # documents. The survey reaches the documents through that link, which sorts first, and skips the folder's own
    # spelling, which only the name scan lists. The link back to the root is a cycle and is never listed.
    assert set(together) == set(separately) and set(together.values()) == {1}
    shared = [filesystem_walk.logical_path(filesystem_walk.physical_path(root / key)) for key in ('', '0-docs', 'docs')]
    assert [separately[folder] for folder in shared] == [2, 2, 1]


def test_declared_folders_join_the_one_walk_and_each_keeps_what_it_gets_alone(root, tmp_path):
    from daecore.config import SourceConfig

    # Two declarations on one folder, one inside a folder discovery leaves out, and one through a link.
    declared = (SourceConfig(name='docs', path='docs', files=('*',)),
                SourceConfig(name='guide', path='docs', files=('guide.md',)),
                SourceConfig(name='built', path='build', files=('*.py',)),
                SourceConfig(name='linked', path='0-docs', files=('*.md',)))
    scan_alone, rows_alone, survey_alone = _alone(root, tmp_path, declared=declared)
    with _listings() as separately:
        _alone(root, tmp_path / 'again', declared=declared)

    with _index(tmp_path / 'joint.db') as conn, _listings() as together:
        scan, survey = name_scan.scan_with_survey(
            name_scan.NameScanWalk(conn, root=root, declared_sources=declared, **_SCAN),
            _survey(root, declarations=declared))
        rows = _rows(conn, scan)

    assert scan.complete and survey.complete
    assert (_same_scan(scan), rows, survey) == (_same_scan(scan_alone), rows_alone, survey_alone)
    assert {'build/output.py', '0-docs/guide.md', 'docs/guide.md'} <= set(rows)
    assert (survey.files['build/output.py'].source_name, survey.declared_matches) == (
        'built', {'docs': 1, 'guide': 1, 'built': 1, 'linked': 1})
    # Each folder is listed once, a folder only declarations walk included, where separately each run lists it.
    assert set(together) == set(separately) and set(together.values()) == {1}
    build = filesystem_walk.logical_path(filesystem_walk.physical_path(root / 'build'))
    assert separately[build] == 2


def test_a_name_scan_that_fails_leaves_the_survey_its_result(root, tmp_path, monkeypatch):
    _, _, survey_alone = _alone(root, tmp_path)
    read = name_scan.read_regular_observation

    def refuse(path, **options):
        if path.name == 'main.py':
            raise PermissionError(13, 'denied', str(path))
        return read(path, **options)

    monkeypatch.setattr(name_scan, 'read_regular_observation', refuse)
    with _index(tmp_path / 'joint.db') as conn:
        scan, survey = name_scan.scan_with_survey(name_scan.NameScanWalk(conn, root=root, **_SCAN), _survey(root))

    assert (scan.complete, scan.error) == (False, 'PermissionError') and survey == survey_alone


def test_a_survey_that_fails_still_lets_the_name_scan_record_its_result(root, tmp_path):
    from daecore.storage.index.name_inventory import read_scan

    scan_alone, _, _ = _alone(root, tmp_path)

    class Failing(WorkspaceIgnore):
        def excludes(self, rel_path: str, *, is_dir: bool) -> bool:
            if rel_path == 'notes':
                raise PermissionError(13, 'denied', rel_path)
            return super().excludes(rel_path, is_dir=is_dir)

    survey = SurveyWalk(root, discovers=True, ignore_rules=Failing(root, _IGNORED))
    with _index(tmp_path / 'joint.db') as conn:
        with pytest.raises(PermissionError):
            name_scan.scan_with_survey(name_scan.NameScanWalk(conn, root=root, **_SCAN), survey)
        recorded = read_scan(conn, 'ws-example')
    assert _same_scan(recorded) == _same_scan(scan_alone)


def test_a_limit_ends_only_its_own_walk(root, tmp_path, monkeypatch):
    scan_alone, rows_alone, _ = _alone(root, tmp_path)
    limited = TraversalLimits(files=1, directories=100)
    survey_limited = survey_workspace(root, discovers=True, ignore_rules=WorkspaceIgnore(root, _IGNORED),
                                      limits=limited)
    with _index(tmp_path / 'joint.db') as conn:
        scan, survey = name_scan.scan_with_survey(name_scan.NameScanWalk(conn, root=root, **_SCAN),
                                                  _survey(root, limits=limited))
        rows = _rows(conn, scan)
    assert (survey, survey.error) == (survey_limited, 'TraversalFileLimitExceeded')
    assert (_same_scan(scan), rows) == (_same_scan(scan_alone), rows_alone)

    # The name scan walks under the production limits, which a test can only lower for every walk at once.
    generous = TraversalLimits(files=100, directories=100)
    _, _, survey_alone = _alone(root, tmp_path / 'generous', limits=generous)
    monkeypatch.setattr(TraversalLimits, 'production', classmethod(lambda cls: cls(files=2, directories=100)))
    with _index(tmp_path / 'small.db') as conn:
        scan, survey = name_scan.scan_with_survey(name_scan.NameScanWalk(conn, root=root, **_SCAN),
                                                  _survey(root, limits=generous))
    assert (scan.complete, scan.error) == (False, 'TraversalIncompleteError') and survey == survey_alone


def test_a_cancelled_name_scan_is_recorded_unfinished_and_ends_the_call(root, tmp_path):
    from daecore.storage.index.name_inventory import read_scan

    with _index(tmp_path / 'joint.db') as conn:
        with pytest.raises(InterruptedError):
            name_scan.scan_with_survey(
                name_scan.NameScanWalk(conn, root=root, cancelled=lambda: True, **_SCAN), _survey(root))
        recorded = read_scan(conn, 'ws-example')
    assert (recorded.complete, recorded.error) == (False, 'InterruptedError')


def test_a_name_scan_and_a_survey_of_other_roots_do_not_share_a_walk(root, tmp_path):
    other = tmp_path / 'other'
    other.mkdir()
    with _index(tmp_path / 'joint.db') as conn, pytest.raises(ValueError, match='same workspace root'):
        name_scan.scan_with_survey(name_scan.NameScanWalk(conn, root=root, **_SCAN), _survey(other))
