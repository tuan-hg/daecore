"""The survey a sweep starts from: every eligible file with its metadata, and what could not be seen."""
from __future__ import annotations

import os
import pathlib
import shutil
from collections import Counter
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore import filesystem_walk
from daecore.config import load_authority_document, resolve_workspace_policy
from daecore.eligibility.declared import selected_by
from daecore.eligibility.listings import expand_paths, walk_discovered
from daecore.eligibility.path_verdict import decide_path
from daecore.eligibility.survey_walk import SurveyWalk, survey_workspace
from daecore.filesystem_walk import (
    TraversalLimits,
    logical_path,
    logical_relative_path,
    physical_path,
)
from daecore.ignore_policy import WorkspaceIgnore
from daecore.storage.index import connections, file_ledger

_NOTE = '# Note\n\nA decision and the reason for it, written for a person to read.\n'


def _declared(name: str, path: str, files=()) -> SimpleNamespace:
    return SimpleNamespace(name=name, path=path, files=tuple(files))


def _survey(root, declarations=(), **kwargs):
    return survey_workspace(root, declarations=declarations, discovers=True, ignore_rules=WorkspaceIgnore(root, ()),
                            **kwargs)


def _notes(root, *names: str) -> None:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(_NOTE, encoding='utf-8')


@pytest.mark.parametrize('lane', ['discovery', 'overlapping-folders', 'explicit-files'])
def test_survey_resolves_each_candidate_once(tmp_path, monkeypatch, lane):
    keys = {f'docs/note-{i}.md' for i in range(32)}
    _notes(tmp_path, *keys)
    declarations = []
    if lane == 'overlapping-folders':
        declarations = [_declared(owner, 'docs', ['*']) for owner in ('first', 'second')]
    elif lane == 'explicit-files':
        declarations = [_declared(key, key) for key in sorted(keys)]
    calls = Counter()
    realpath = os.path.realpath

    def counted(path, *args, **kwargs):
        calls[logical_path(path)] += 1
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, 'realpath', counted)
    survey = _survey(tmp_path, declarations)
    assert set(survey.files) == keys and survey.complete
    if lane == 'overlapping-folders':
        assert all(row.source_name == 'first' for row in survey.files.values())
        assert all(survey.selectors[key] == ('first', 'second') for key in keys)
    elif lane == 'explicit-files':
        assert all(survey.files[key].source_name == key for key in keys)
    else:
        assert all(row.source_name is None for row in survey.files.values())
    assert max(calls[tmp_path / key] for key in keys) <= 1
    # Root and declaration-anchor checks are bounded independently of the number of files.
    assert calls[tmp_path] <= 8


@pytest.mark.parametrize('declared', [False, True], ids=['discovery', 'declaration'])
@pytest.mark.parametrize('destination', ['within', 'outside'])
@pytest.mark.parametrize('swap_at_stat', [False, True], ids=['after-listing', 'during-stat'])
def test_survey_uses_the_target_at_observation_after_listing(tmp_path, monkeypatch, declared, destination, swap_at_stat):
    root = tmp_path / 'workspace'
    key = 'docs/note.md'
    _notes(root, key)
    target = (root if destination == 'within' else tmp_path) / 'moved.md'
    options = dict(declarations=[_declared('docs', 'docs', ['*'])] if declared else (),
                   discovers=not declared, ignore_rules=WorkspaceIgnore(root))
    assert set(survey_workspace(root, **options).files) == {key}
    walk = SurveyWalk(root, **options)
    outcomes = filesystem_walk.walk_shared(root, walk.rules, containment_root=root)
    (root / key).rename(target)
    target.write_bytes(b'current target with a different size')
    # Model the two OS observations of a retargeted link on hosts that cannot create one.
    realpath, stat = os.path.realpath, os.stat
    moved = not swap_at_stat

    def retargeted(path, *args, **kwargs):
        return str(target) if moved and logical_path(path) == root / key else realpath(path, *args, **kwargs)

    def metadata(path, *args, **kwargs):
        nonlocal moved
        if logical_path(path) == root / key:
            moved = True
            path = target
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os.path, 'realpath', retargeted)
    monkeypatch.setattr(os, 'stat', metadata)
    survey = walk.finish(outcomes)
    assert set(survey.files) == ({'moved.md'} if destination == 'within' else set())
    if destination == 'within':
        assert survey.files['moved.md'].size == target.stat().st_size
    elif declared:
        assert not survey.complete and 'docs' in survey.unlisted


def test_declared_file_link_observes_edits_to_its_target(tmp_path):
    _notes(tmp_path, 'data/target.md')
    target = tmp_path / 'data/target.md'
    docs = tmp_path / 'docs'
    docs.mkdir()
    try:
        (docs / 'link.md').symlink_to(target)
    except OSError as exc:
        pytest.skip(f'file symlink unavailable: {exc}')
    declaration = _declared('docs', 'docs', ['*'])
    for content in (b'first revision', b'a longer second revision'):
        target.write_bytes(content)
        seen = survey_workspace(tmp_path, declarations=[declaration], discovers=False, ignore_rules=None)
        assert seen.complete and set(seen.files) == {'data/target.md'}
        row = seen.files['data/target.md']
        assert (row.source_name, row.spelling) == ('docs', 'link.md')
        assert (row.size, row.mtime_ns) == (len(content), target.stat().st_mtime_ns)


def test_declared_folder_excludes_members_reached_inside_git_through_a_link(tmp_path):
    _notes(tmp_path, 'docs/visible.md', '.git/inside/private.md')
    _link(tmp_path / 'docs/reference', tmp_path / '.git/inside')
    declaration = _declared('docs', 'docs', ['*'])
    seen = survey_workspace(tmp_path, declarations=[declaration], discovers=False, ignore_rules=None)
    assert seen.complete and set(seen.files) == {'docs/visible.md'}
    assert seen.declared_matches == {'docs': 1}


def test_a_retargeted_workspace_root_cannot_supply_a_complete_survey(tmp_path, monkeypatch):
    root = tmp_path / 'work'
    _notes(root, 'note.md')
    walk = SurveyWalk(root, discovers=True, ignore_rules=WorkspaceIgnore(root))
    outcomes = filesystem_walk.walk_shared(root, walk.rules, containment_root=root)
    realpath = os.path.realpath

    def retargeted(path, *args, **kwargs):
        logical = logical_path(path)
        if logical.is_relative_to(root):
            return str(tmp_path / 'other' / logical.relative_to(root))
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, 'realpath', retargeted)
    survey = walk.finish(outcomes)
    assert not survey.complete and set(survey.unlisted) == {'.'} and not survey.files


def _link(path: pathlib.Path, target: pathlib.Path) -> None:
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


@contextmanager
def _listings(unlistable: pathlib.Path | None = None):
    """Count the listings of each folder, by the path it was listed through; ``unlistable`` cannot be listed."""
    real, listed = filesystem_walk.os.scandir, Counter()

    def scandir(path):
        if unlistable is not None and logical_path(path) == logical_path(physical_path(unlistable)):
            raise PermissionError(13, 'denied', str(path))
        listed[logical_path(path)] += 1
        return real(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(filesystem_walk.os, 'scandir', scandir)
        yield listed


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_the_survey_finds_each_file_a_build_keeps_a_row_for_with_its_owner(tmp_path):
    from tests._authority_fixtures import sync_authority_with_registry
    from tests.indexing.test_ledger_candidate import _Workspaces

    spaces = _Workspaces(tmp_path, {'ws-a': {}})
    root = spaces.roots['ws-a']
    _notes(root, 'docs/guide.md', 'notes/plan.md', 'notes/build/output.md')
    (root / 'docs' / 'data.txt').write_text('a declared file of any suffix\n', encoding='utf-8')
    (root / 'docs' / 'empty.md').write_bytes(b'')
    (root / 'notes' / 'empty.md').write_bytes(b'')
    (root / '.git').mkdir()
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (root / '.gitignore').write_text('build/\n', encoding='utf-8')
    sync_authority_with_registry({'ws-a': '[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n'
                                          '[[workspace."ws-a".sources]]\nname = "again"\npath = "docs"\n'
                                          'files = ["guide.md"]\n[workspace."ws-a".discovery]\nenabled = true\n'})
    candidate, _ = spaces.candidate('ws-a')
    with closing(connections.open_db(candidate)) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')

    policy = resolve_workspace_policy(load_authority_document(), 'ws-a')
    survey = survey_workspace(root, declarations=policy.sources, discovers=policy.discovery.enabled,
                              ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns))

    # The same keys, lanes and owners as the rows a build wrote, and each file's metadata as it is now.
    assert {key: (seen.lane, seen.source_name) for key, seen in survey.files.items()} == {
        key: (row.lane, row.source_name) for key, row in rows.items()}
    assert set(survey.files) == {'docs/data.txt', 'docs/guide.md', 'notes/plan.md'}
    assert survey.selectors['docs/empty.md'] == ('docs',)
    info = (root / 'notes' / 'plan.md').stat()
    assert (survey.files['notes/plan.md'].size, survey.files['notes/plan.md'].mtime_ns) == (
        info.st_size, info.st_mtime_ns)
    assert (survey.pruned, survey.unexamined, survey.unlisted, survey.complete) == (('.git', 'notes/build'), {}, {}, True)


def test_a_file_whose_details_cannot_be_read_is_unexamined_and_leaves_the_survey_incomplete(tmp_path, monkeypatch):
    _notes(tmp_path, 'notes/plan.md', 'notes/locked.md')
    real_stat = pathlib.Path.stat

    def stat(self, *args, **kwargs):
        if self.name == 'locked.md':
            raise PermissionError(13, 'denied', str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, 'stat', stat)
    _found, excluded, report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, ()))
    survey = _survey(tmp_path)

    # Existing routes still read the walk as complete and the file as left out; the survey never takes the
    # unexamined file for one that is gone.
    assert report.complete and [(item.rel_path, item.examined) for item in excluded] == [('notes/locked.md', False)]
    assert set(survey.files) == {'notes/plan.md'} and set(survey.unexamined) == {'notes/locked.md'}
    assert not survey.complete


def test_a_folder_that_cannot_be_listed_proves_nothing_while_its_siblings_are_seen(tmp_path, monkeypatch):
    _notes(tmp_path, 'notes/private/secret.md', 'notes/plan.md')
    real_scandir = filesystem_walk.os.scandir

    def scandir(path):
        if logical_path(path) == (tmp_path / 'notes' / 'private').resolve():
            raise PermissionError(13, 'denied', str(path))
        return real_scandir(path)

    monkeypatch.setattr(filesystem_walk.os, 'scandir', scandir)
    survey = _survey(tmp_path)

    assert set(survey.files) == {'notes/plan.md'} and list(survey.unlisted) == ['notes/private']
    assert (survey.complete, survey.error) == (False, 'PermissionError')


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_a_sweep_keeps_the_unseen_declared_child_and_indexes_its_readable_sibling(tmp_path):
    from daecore.retrieval import file_ingest
    from tests.indexing.test_sweep import _DECLARED, _DISCOVERY, _embed, _Workspace

    secret, sibling, new, other = 'docs/private/secret.md', 'docs/guide.md', 'docs/new.md', 'notes/other.md'
    removed = 'docs/removed.md'
    workspace = _Workspace(tmp_path, {key: (_NOTE + key).encode() for key in (secret, sibling, other, removed)},
                           stanza=''.join(_DECLARED.format(name=name) for name in ('docs', 'notes')) + _DISCOVERY)
    recorded = workspace.row(secret)

    def passages():
        with workspace.connect() as conn:
            return [tuple(row) for row in conn.execute(
                'SELECT * FROM chunks WHERE workspace_id=? AND source_path=? ORDER BY id', ('ws-a', secret))]

    before = passages()
    assert recorded.verdict == 'indexed' and before
    workspace.write(new, _NOTE.encode())
    (workspace.root / removed).unlink()
    now = datetime.now(UTC)
    # A previous incomplete declaration could leave a readable file indexed under discovery.
    with workspace.connect() as conn:
        old = file_ingest.ingest_file(workspace.config, workspace.sources()[None], workspace.root / other,
                                      conn=conn, embed=_embed, now=now)
        assert (old.row.verdict, old.row.lane) == ('indexed', 'discovered')
    with _listings(unlistable=workspace.root / 'docs/private'):
        seen = workspace.survey()
        assert {key: (file.lane, file.source_name) for key, file in seen.files.items()} == {
            sibling: ('declared', 'docs'), new: ('declared', 'docs'), other: ('declared', 'notes')}
        assert workspace.settle(now) == {new: 'indexed', other: 'indexed', removed: 'withdrawn'}
        again = workspace.sweep(now + timedelta(hours=1))
        assert secret in again.unexamined and not again.due and not again.complete
        failed = workspace.workspace().listing.since
        assert {folder: datetime.fromisoformat(at) for folder, at in failed.items()} == {'docs/private': now}
        policy = workspace.policy()

        def verdict(key):
            return decide_path(workspace.root, workspace.root / key, declarations=policy.sources,
                               discovers=True, ignore_rules=WorkspaceIgnore(workspace.root, ()))

        assert verdict(new).owner == 'docs'
        hidden = verdict(secret)
        assert hidden.lane is None and hidden.reason

    assert workspace.row(secret) == recorded and passages() == before
    assert (workspace.row(new).lane, workspace.row(new).source_name) == ('declared', 'docs')


@contextmanager
def _unexamined_entry(path):
    """Its parent lists this spelling, but examining this one entry fails."""
    real_scandir = os.scandir

    def denied(**kwargs):
        raise PermissionError(13, 'denied')

    @contextmanager
    def listing(folder):
        with real_scandir(folder) as entries:
            if logical_path(folder) == path.parent:
                yield (SimpleNamespace(name=entry.name, is_dir=denied) if entry.name == path.name else entry
                       for entry in entries)
            else:
                yield entries

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, 'scandir', listing)
        yield


def test_a_declared_entry_that_cannot_be_examined_keeps_its_name_and_visible_siblings(tmp_path):
    _notes(tmp_path, 'docs/keep.md', 'docs/unknown.md')
    with _unexamined_entry(tmp_path / 'docs/unknown.md'):
        survey = survey_workspace(tmp_path, declarations=[_declared('docs', 'docs', ['*'])],
                                  discovers=False, ignore_rules=None)
    assert {key: seen.source_name for key, seen in survey.files.items()} == {'docs/keep.md': 'docs'}
    assert set(survey.unexamined) == {'docs/unknown.md'} and not survey.unlisted and not survey.complete


def test_an_unexamined_entry_and_a_later_positive_claim_both_survive(tmp_path):
    key = 'docs/unknown.md'
    _notes(tmp_path, 'docs/keep.md', key)
    folder = _declared('docs', 'docs', ['*'])
    direct = _declared('one', key)
    with _unexamined_entry(tmp_path / key):
        alone = survey_workspace(tmp_path, declarations=[direct], discovers=False, ignore_rules=None)
        together = survey_workspace(tmp_path, declarations=[folder, direct], discovers=False, ignore_rules=None)
        answer = decide_path(tmp_path, tmp_path / key, declarations=[folder, direct], discovers=False, ignore_rules=None)

    assert alone.files[key].source_name == 'one'
    assert together.files['docs/keep.md'].source_name == 'docs'
    assert together.selectors[key] == ('one',)
    assert key in together.unexamined
    assert [(seen.source_name, seen.spelling) for seen in together.observations[key]] == [('one', '')]
    assert together.ownership(key).undecided and key not in together.files
    assert answer.lane is None and answer.reason and not answer.ignored


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
@pytest.mark.parametrize('enrolled', [True, False])
def test_a_later_observation_neither_changes_nor_enrolls_an_undecided_file(tmp_path, enrolled):
    from daecore.server.lifecycle import ServingContext
    from tests.indexing.test_sweep import _DECLARED, _DISCOVERY, _T0, _embed, _locked, _Workspace

    key = 'docs/unknown.md'
    data = _NOTE.encode()
    work = _Workspace(tmp_path, {'seed.md': data, **({key: data} if enrolled else {})}, stanza=_DISCOVERY)
    work.write(key, data + b'changed')
    if enrolled:
        work.sweep(_T0)
        with _locked('unknown.md'):
            work.drain(_T0)
        assert work.row(key).next_attempt_at and work.row(key).pending
    before = work.row(key)

    def passages():
        with work.connect() as conn:
            return [tuple(row) for row in conn.execute('SELECT * FROM chunks WHERE source_path = ? ORDER BY id', (key,))]

    kept = passages()
    assert bool(kept) == enrolled
    direct = '[[workspace."ws-a".sources]]\nname = "named"\npath = "docs/unknown.md"\n'
    work.declare(_DECLARED.format(name='docs') + direct + _DISCOVERY)
    with _unexamined_entry(work.root / key):
        assert work.apply_policy(_T0).applied
        assert key not in work.sweep(_T0, fingerprint_all=True, release_held=True).due
        with ServingContext(work.config) as reopened:
            assert reopened.file_turns.observe(work.config, key, embed=_embed, now=_T0) == 'survey'
        assert work.row(key) == before and passages() == kept
    work.settle(_T0)
    assert work.row(key).source_name == 'docs' and work.row(key).verdict == 'indexed'


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_a_held_row_keeps_its_last_observed_spelling_when_its_declaration_moves(tmp_path):
    from tests._authority_fixtures import docs_source_stanza
    from tests.indexing.test_sweep import _T0, _Workspace

    key = 'docs/guide.md'
    work = _Workspace(tmp_path, {key: _NOTE.encode(), 'docs/keep.md': _NOTE.encode()})
    before = work.row(key)
    assert before.source_name == 'docs' and before.selected_as == 'guide.md'
    (work.root / 'locked').mkdir()
    work.declare('\n'.join((docs_source_stanza('ws-a', name='first', path='docs', files=('*',)),
                            docs_source_stanza('ws-a', name='docs', path='locked', files=('*',)),
                            '[[workspace."ws-a".sources]]\nname = "guide"\npath = "docs/guide.md"\n')))
    with _unexamined_entry(work.root / key):
        assert work.apply_policy(_T0).applied
        work.sweep(_T0)
        stored = work.workspace()
        assert stored.anchors['docs'][0] == 'locked' and stored.selection_path(before) == key
        assert work.row(key) == before
    work.settle(_T0)
    assert work.row(key).source_name == 'first' and not work.workspace().listing.selected_paths


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_a_later_failed_examination_cannot_keep_a_withdrawal_for_a_file_its_owner_saw(tmp_path):
    from tests.indexing.test_sweep import _DECLARED, _T0, _Workspace

    key = 'docs/guide.md'
    direct = '[[workspace."ws-a".sources]]\nname = "guide"\npath = "docs/guide.md"\n'
    work = _Workspace(tmp_path, {key: _NOTE.encode(), 'docs/other.md': _NOTE.encode()},
                      stanza=direct + _DECLARED.format(name='docs'))
    (work.root / key).unlink()
    work.sweep(_T0)
    assert work.row(key).pending == 'withdraw'
    work.write(key, (_NOTE + 'Returned with an edit.').encode())
    with _unexamined_entry(work.root / key):
        survey = work.survey()
        assert key in survey.unexamined and survey.files[key].source_name == 'guide'
        result = work.sweep(_T0)
        assert key in result.due and key not in result.unexamined
        assert work.row(key).pending == 'read' and work.drain(_T0)[key] == 'indexed'


@pytest.mark.parametrize('later', ['declared', 'discovered'])
@pytest.mark.parametrize('earlier', ['observed', 'entry', 'subtree', 'whole', 'nonmatch'])
def test_ownership_of_a_path_each_lane_observed(tmp_path, earlier, later):
    from contextlib import nullcontext

    key = 'docs/private/note.md'
    _notes(tmp_path, key, 'docs/keep.md')
    declarations = [_declared('first', 'docs', ['*.txt'] if earlier == 'nonmatch' else ['*'])]
    if later == 'declared':
        declarations.append(_declared('second', key))
    walk = SurveyWalk(tmp_path, declarations=declarations, discovers=True, ignore_rules=WorkspaceIgnore(tmp_path))
    # Discovery saw the path. The first declaration then gets its own real listing or entry refusal.
    discovery, *declared = walk.rules
    found = filesystem_walk.walk_shared(tmp_path, [discovery])
    failure = {'entry': _unexamined_entry(tmp_path / key), 'subtree': _listings(unlistable=tmp_path / 'docs/private'),
               'whole': _listings(unlistable=tmp_path / 'docs')}
    with failure.get(earlier, nullcontext()):
        survey = walk.finish((*found, *filesystem_walk.walk_shared(tmp_path, declared)))
    observed = [fact.source_name for fact in survey.observations[key]]
    assert observed == (['first'] if earlier == 'observed' else []) + (['second'] if later == 'declared' else []) + [None]
    decision = survey.ownership(key)
    if earlier in {'entry', 'subtree', 'whole'}:
        kind = 'declaration' if earlier == 'whole' else earlier
        assert any(claim.kind == kind for claim in survey.unresolved_claims['first'])
        assert decision.undecided and decision.file is None and key not in survey.files
    else:
        assert not decision.undecided
        assert decision.file == survey.files[key]
        assert decision.file.source_name == ('first' if earlier == 'observed' else 'second' if later == 'declared' else None)


@pytest.mark.parametrize('lane', ['declared', 'discovered'])
def test_a_later_spelling_can_identify_the_target_of_an_earlier_unexamined_link(lane):
    from daecore.eligibility.survey import Observed, Survey, UnresolvedClaim

    key = 'real/notes.md'
    # The earlier examination failed before it could resolve the link. The later observation did resolve it.
    declared = lane == 'declared'
    seen = Observed(lane, 'second' if declared else None, 50, 100, None, 'local',
                    'linked/notes.md' if declared else 'docs/linked/notes.md')
    claim = UnresolvedClaim('entry', 'docs/linked', None, 'permission denied')
    facts = Survey({key: [seen]}, {'docs/linked': claim.reason}, {}, (), False, 'PermissionError',
                   declarations=('first', 'second'), anchors={'first': ('docs', 'folder'), 'second': ('docs', 'folder')},
                   selectors={key: ('second',)} if declared else {}, unresolved_claims={'first': [claim]})
    assert facts.ownership(key).undecided == claim.reason
    assert key not in facts.files and facts.observations[key] == [seen]


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_a_folders_first_failure_survives_an_unexamined_entry_above_it(tmp_path):
    from tests.indexing.test_sweep import _DISCOVERY, _T0, _Workspace

    key = 'docs/private/a.md'
    work = _Workspace(tmp_path, {key: _NOTE.encode()}, stanza=_DISCOVERY)
    with _listings(unlistable=work.root / 'docs/private'):
        assert not work.sweep(_T0).complete
    with _unexamined_entry(work.root / 'docs'):
        survey = work.survey()
        assert set(survey.unexamined) == {'docs'} and not survey.unlisted
        assert not work.sweep(_T0 + timedelta(hours=23)).complete
    with _listings(unlistable=work.root / 'docs/private'):
        assert not work.sweep(_T0 + timedelta(hours=25)).complete
    history = work.workspace().listing.since
    assert {path: datetime.fromisoformat(at) for path, at in history.items()} == {'docs/private': _T0}
    assert work.row(key).verdict == 'indexed'
    assert work.sweep(_T0 + timedelta(hours=26)).complete
    assert work.workspace().listing.since == {}


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_discovery_cannot_claim_files_behind_an_unlisted_declared_link(tmp_path):
    from tests.indexing.test_sweep import _DECLARED, _DISCOVERY, _T0, _Workspace

    key = 'real/secret.md'
    root = tmp_path / 'ws-a'
    link = root / 'docs/linked'
    link.parent.mkdir(parents=True)
    (root / 'real').mkdir()
    _link(link, root / 'real')
    workspace = _Workspace(tmp_path, {name: _NOTE.encode() for name in ('docs/keep.md', key, 'notes/other.md')},
                           stanza=_DECLARED.format(name='docs') + _DISCOVERY)
    before = workspace.row(key)
    assert (before.verdict, before.source_name, before.selected_as) == ('indexed', 'docs', 'linked/secret.md')

    with _unexamined_entry(link):
        # Discovery alone can still list the target and find this exact file.
        assert _survey(workspace.root).files[key].lane == 'discovered'
        survey = workspace.survey()
        assert survey.files['docs/keep.md'].source_name == 'docs'
        assert survey.files['notes/other.md'].lane == 'discovered'
        assert survey.observations[key][0].lane == 'discovered'
        assert key not in survey.files and survey.ownership(key).undecided == survey.unexamined['docs/linked']
        result = workspace.sweep(_T0)
        assert key in result.unexamined and not result.due
    assert workspace.row(key) == before


def test_discovery_listing_a_file_cannot_fill_a_gap_in_its_declarations_listing(tmp_path):
    key = 'docs/private/only.md'
    _notes(tmp_path, key, 'docs/keep.md', 'other.md')
    listed = []
    walk = SurveyWalk(tmp_path, declarations=[_declared('docs', 'docs', ['*'])], discovers=True,
                      ignore_rules=WorkspaceIgnore(tmp_path, ()), found=listed.append)
    # Give the survey two real listings: discovery saw the file, then the declared folder became unreadable.
    discovery, declaration = walk.rules
    found = filesystem_walk.walk_shared(tmp_path, [discovery])
    assert (tmp_path / key).as_posix() in listed
    with _listings(unlistable=tmp_path / 'docs/private'):
        partial = filesystem_walk.walk_shared(tmp_path, [declaration])
    survey = walk.finish((*found, *partial))
    assert survey.observations[key][0].lane == 'discovered'
    assert key not in survey.files and survey.ownership(key).undecided
    assert 'docs/private' in survey.unlisted
    assert survey.files['other.md'].lane == 'discovered' and survey.files['docs/keep.md'].source_name == 'docs'


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
@pytest.mark.parametrize('previously_proven', [False, True])
def test_a_missing_file_under_an_unexamined_entry_waits_for_a_readable_sweep(tmp_path, previously_proven):
    from tests.indexing.test_sweep import _DISCOVERY, _T0, _Workspace

    key = 'notes/private/old.md'
    workspace = _Workspace(tmp_path, {key: _NOTE.encode(), 'notes/keep.md': _NOTE.encode()}, stanza=_DISCOVERY)
    before = workspace.row(key)
    assert (before.verdict, before.lane) == ('indexed', 'discovered')
    (workspace.root / key).unlink()
    if previously_proven:
        workspace.sweep(_T0)
        before = workspace.row(key)
        assert before.pending == 'withdraw'
    with _unexamined_entry(workspace.root / 'notes/private'):
        result = workspace.sweep(_T0)
        assert key in result.unexamined and not result.due and not result.held
        assert workspace.drain(_T0) == ({key: 'unexamined'} if previously_proven else {})
        assert workspace.row(key) == before
    assert workspace.settle(_T0) == {key: 'withdrawn'}


def _make_unencodable_name(folder):
    try:
        if os.name == 'nt':
            (folder / 'bad-\ud800.md').write_text(_NOTE, encoding='utf-8')
        else:
            os.close(os.open(os.fsencode(folder) + b'/bad-\xff.md', os.O_CREAT | os.O_WRONLY, 0o600))
    except OSError:
        pytest.skip('this file system refuses a name that cannot be encoded')


def test_a_name_that_cannot_be_encoded_leaves_a_hole_and_the_walk_goes_on(tmp_path):
    _notes(tmp_path, 'notes/plan.md', 'zeta/after.md')
    _make_unencodable_name(tmp_path / 'notes')
    survey = _survey(tmp_path)

    # The folder's other names and the folders after it are still listed.
    assert set(survey.files) == {'notes/plan.md', 'zeta/after.md'}
    assert survey.unlisted == {'notes': 'a name that cannot be encoded'}
    assert (survey.complete, survey.error) == (False, 'TraversalNameEncodingError')


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
@pytest.mark.parametrize('folder', ['.', 'docs'])
def test_a_watched_sibling_of_an_unencodable_name_can_change_after_reopen(tmp_path, folder):
    import hashlib

    from daecore.server.lifecycle import ServingContext
    from tests.indexing.test_sweep import _DECLARED, _DISCOVERY, _T0, _embed, _Workspace

    key, gone = 'docs/plan.md', 'docs/gone.md'
    work = _Workspace(tmp_path, {key: _NOTE.encode(), gone: _NOTE.encode()},
                      stanza=_DISCOVERY + _DECLARED.format(name='docs'))
    _make_unencodable_name(work.root / folder)
    (work.root / gone).unlink()
    assert work.apply_policy(_T0).applied
    assert work.row(gone) is None
    with work.connect() as conn:
        problem, = file_ledger.folder_decisions(conn, ('ws-a',), overdue_before=(_T0 + timedelta(days=2)).isoformat())
        assert (problem['source_path'], datetime.fromisoformat(problem['since']), problem['needs_attention']) == (folder, _T0, True)

    changed = (_NOTE + 'A visible change.').encode()
    work.write(key, changed)
    with ServingContext(work.config) as reopened:
        assert reopened.file_turns.observe(work.config, key, embed=_embed, now=_T0) == 'indexed'
    assert work.row(key).stored_fingerprint == hashlib.sha256(changed).hexdigest()


def test_a_declaration_that_cannot_be_listed_is_reported_and_the_others_are_kept(tmp_path, monkeypatch):
    _notes(tmp_path, 'docs/guide.md', 'records/one.md', 'records/two.md')
    survey = _survey(tmp_path, [_declared('docs', 'docs', ['*']), _declared('records', 'records', ['*'])],
                     limits=TraversalLimits(files=10, directories=10))
    assert set(survey.files) == {'docs/guide.md', 'records/one.md', 'records/two.md'}

    monkeypatch.setattr(filesystem_walk, 'MAX_TRAVERSAL_FILES', 1)
    survey = _survey(tmp_path, [_declared('docs', 'docs', ['*']), _declared('records', 'records', ['*'])])

    # Two files exceed the limit in records/: that declaration is reported, the others' files are kept.
    assert 'docs/guide.md' in survey.files and 'records' in survey.unlisted
    assert not any(key.startswith('records/') and seen.lane == 'declared' for key, seen in survey.files.items())
    assert not survey.complete


def test_each_declaration_takes_in_the_shared_walk_what_its_own_expansion_takes(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'docs/sub/deep.md', 'docs/sub/skip.md', 'real/docs/linked.md', 'build/out.md',
           'notes/café.md', 'notes/plan.md', 'elsewhere/x.md', 'top.md')
    (root / 'docs' / 'table.csv').write_text('a,b\n', encoding='utf-8')
    (root / '.gitignore').write_text('build/\n', encoding='utf-8')
    _link(root / 'docs-link', root / 'real' / 'docs')
    _link(root / 'docs' / 'alias', root / 'elsewhere')
    # Overlapping and nested declarations, one whose path is a link, one inside a folder discovery leaves out, one
    # naming a file that is not ASCII, and one naming a file itself.
    declarations = [
        _declared('all-docs', 'docs', ['*']),
        _declared('guide', 'docs', ['guide.md']),
        _declared('nested', 'docs/sub', ['*.md', '!skip.md']),
        _declared('linked', 'docs-link', ['*']),
        _declared('built', 'build', ['out.md']),
        _declared('notes', 'notes', ['café.md']),
        _declared('one', 'top.md'),
    ]

    survey = _survey(root, declarations)

    expanded = {item.name: [logical_relative_path(path, root) for path in expand_paths(item.path, item.files, root)]
                for item in declarations}
    owners: dict[str, str] = {}
    for item in declarations:
        for key in expanded[item.name]:
            owners.setdefault(key, item.name)
    assert {key: seen.source_name for key, seen in survey.files.items() if seen.lane == 'declared'} == owners
    assert survey.declared_matches == {name: len(keys) for name, keys in expanded.items()}
    assert owners == {'docs/guide.md': 'all-docs', 'docs/sub/deep.md': 'all-docs', 'docs/sub/skip.md': 'all-docs',
                      'docs/table.csv': 'all-docs', 'elsewhere/x.md': 'all-docs', 'real/docs/linked.md': 'linked',
                      'build/out.md': 'built', 'notes/café.md': 'notes', 'top.md': 'one'}
    assert survey.files['notes/plan.md'].lane == 'discovered' and survey.complete
    # Each declared file keeps the path below its owner's folder that the owner's walk reached it by, through a link
    # where one led there; a declaration naming the file itself leaves it empty, and discovery keeps none.
    assert {key: seen.spelling for key, seen in survey.files.items()} == {
        'docs/guide.md': 'guide.md', 'docs/sub/deep.md': 'sub/deep.md', 'docs/sub/skip.md': 'sub/skip.md',
        'docs/table.csv': 'table.csv', 'elsewhere/x.md': 'alias/x.md', 'real/docs/linked.md': 'linked.md',
        'build/out.md': 'out.md', 'notes/café.md': 'café.md', 'top.md': '', 'notes/plan.md': None}
    assert survey.declarations == ('all-docs', 'guide', 'nested', 'linked', 'built', 'notes', 'one')


def test_a_declaration_selects_a_file_by_the_path_its_walk_reached_it_by_and_by_no_other(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'docs/sub/deep.md', 'docs/sub/skip.md', 'elsewhere/x.md', 'top.md',
           '.git/notes/kept.md')
    _link(root / 'docs' / 'alias', root / 'elsewhere')
    declarations = [_declared('all-docs', 'docs', ['*']), _declared('one', 'top.md'),
                    _declared('nested', 'docs/sub', ['*.md', '!skip.md'])]
    by_name = {item.name: item for item in declarations}
    survey = _survey(root, declarations)

    def selects(name: str, spelling: str, key: str) -> bool:
        return selected_by(by_name[name].path, by_name[name].files, root, spelling, root / key)

    # Each declared file, by the path its owner's walk reached it by, through a link where one led there.
    assert {key: selects(seen.source_name, seen.spelling, key) for key, seen in survey.files.items()
            if seen.lane == 'declared'} == dict.fromkeys(
        ['docs/guide.md', 'docs/sub/deep.md', 'docs/sub/skip.md', 'elsewhere/x.md', 'top.md'], True)
    assert selects('nested', 'deep.md', 'docs/sub/deep.md')
    # Not by a path its lines leave out, one that leads to another file or nowhere, or one into a folder no walk enters.
    _link(root / 'docs' / 'meta', root / '.git' / 'notes')
    assert not selects('nested', 'skip.md', 'docs/sub/skip.md')
    assert not selects('all-docs', 'guide.md', 'docs/sub/deep.md')
    assert not selects('all-docs', 'gone/x.md', 'elsewhere/x.md')
    assert not selects('all-docs', 'meta/kept.md', '.git/notes/kept.md')


def test_a_folder_discovery_and_declarations_walk_is_listed_once(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'docs/sub/deep.md', 'other/plan.md')
    (root / 'docs' / 'sub' / 'table.csv').write_text('a,b\n', encoding='utf-8')

    with _listings() as listed:
        survey = _survey(root, [_declared('tables', 'docs', ['*.csv']), _declared('all', 'docs', ['*']),
                                _declared('missing', 'docs/absent/file.md'), _declared('other', 'docs/no.md')])

    assert set(listed.values()) == {1} and logical_path(physical_path(root / 'docs' / 'sub')) in listed
    assert survey.declared_matches == {'tables': 1, 'all': 3, 'missing': 0, 'other': 0}
    assert survey.anchors['missing'] == ('docs/absent/file.md', 'missing')


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
@pytest.mark.parametrize('declared', [False, True], ids=['discovery-only', 'with-declaration'])
def test_sources_path_lists_only_declared_folders(tmp_path, declared):
    from daecore.status.sources import build_sources_snapshot
    from tests.indexing.test_sweep import _DECLARED, _DISCOVERY, _Workspace

    files = dict.fromkeys(('docs/guide.md', 'notes/memo.md', 'unrelated/deep/file.md'), _NOTE.encode())
    workspace = _Workspace(tmp_path, files, stanza=(_DECLARED.format(name='docs') if declared else '') + _DISCOVERY)
    expected = {workspace.root / 'docs'} if declared else set()
    for path, lane in [('docs/guide.md', 'declared' if declared else 'discovered'), ('notes/memo.md', 'discovered')]:
        with _listings() as listed:
            report = build_sources_snapshot(workspace='ws-a', source_path=path)
        assert report['complete'] and report['sources'][0]['eligibility']['lane'] == lane
        assert {folder for folder in listed if folder.is_relative_to(workspace.root)} == expected


def test_a_survey_of_declarations_alone_never_lists_the_workspace_root(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'private/secret.md')

    with _listings(unlistable=root):
        survey = survey_workspace(root, declarations=[_declared('docs', 'docs', ['*'])], discovers=False,
                                  ignore_rules=None)

    assert (set(survey.files), survey.unlisted, survey.complete) == ({'docs/guide.md'}, {}, True)


def test_a_declared_path_that_is_gone_matches_nothing_and_one_that_leads_nowhere_is_unlisted(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'real/kept.md')
    _link(root / 'linked', root / 'real')
    shutil.rmtree(root / 'real')

    survey = _survey(root, [_declared('gone', 'gone', ['*']), _declared('linked', 'linked', ['*'])])

    # A path that is not there proves its files gone; a link to a folder that is unavailable proves nothing.
    assert survey.declared_matches == {'gone': 0}
    assert (survey.unlisted_declarations, list(survey.unlisted), survey.error) == (
        frozenset({'linked'}), ['linked'], 'DeclarationUnlistable')


def test_a_declaration_that_fails_takes_nothing_and_a_later_one_owns_its_files(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md')
    _notes(tmp_path / 'outside', 'x.md')
    _link(root / 'docs' / 'external', tmp_path / 'outside')

    survey = _survey(root, [_declared('all', 'docs', ['*']), _declared('guide', 'docs', ['/guide.md'])])

    # The first reaches a folder that leads out of the workspace; the second never enters it.
    assert (survey.files['docs/guide.md'].lane, survey.files['docs/guide.md'].source_name) == ('declared', 'guide')
    assert (survey.unlisted_declarations, survey.declared_matches, survey.error) == (
        frozenset({'all'}), {'guide': 1}, 'ValueError')


def test_the_survey_keeps_every_declaration_that_selects_a_file_beside_its_first_owner(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'docs/sub/deep.md', 'other/plan.md')
    (root / 'docs' / 'sub' / 'table.csv').write_text('a,b\n', encoding='utf-8')

    survey = _survey(root, [_declared('tables', 'docs', ['*.csv']), _declared('all', 'docs', ['*'])])

    # The first declaration owns a file both select; discovery's files have no declaration.
    assert survey.files['docs/sub/table.csv'].source_name == 'tables'
    assert survey.selectors == {'docs/sub/table.csv': ('tables', 'all'), 'docs/guide.md': ('all',),
                                'docs/sub/deep.md': ('all',)}
