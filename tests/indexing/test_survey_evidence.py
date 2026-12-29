"""What a survey may conclude about a file it did not fully see, and what it must leave undecided."""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from daecore._walk_scratch import spill_surveys_with
from daecore.eligibility import examination, survey_store
from daecore.eligibility.survey import Observed, Survey, UnresolvedClaim
from daecore.eligibility.survey_walk import SurveyWalk, survey_workspace
from daecore.filesystem_walk import TraversalLimits, logical_path, walk_shared
from daecore.ignore_policy import WorkspaceIgnore

_NOTE = '# Note\n\nA decision and the reason for it, written for a person to read.\n'


def _declared(name: str, path: str, *files: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, path=path, files=files)


def _notes(root, *names: str) -> None:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(_NOTE, encoding='utf-8')


def _link(path, target) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def _survey(root, *declarations, discovers=True, **options) -> Survey:
    return survey_workspace(root, declarations=declarations, discovers=discovers,
                            ignore_rules=WorkspaceIgnore(root, ()), **options)


@contextmanager
def _denied(function: str, path):
    """``os``'s ``function`` refuses this one path. `os.path.realpath` is named by its last part."""
    owner = os.path if function == 'realpath' else os
    real = getattr(owner, function)

    def refusing(target, *args, **kwargs):
        if not isinstance(target, int) and logical_path(target) == path:
            raise PermissionError(13, 'denied', str(target))
        return real(target, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(owner, function, refusing)
        yield


def _finish_denied(root, path, function: str, *declarations, discovers=False, strict=False, ignored=()) -> Survey:
    """Survey ``root`` when ``path`` is listed normally and then refuses to be looked at."""
    walk = SurveyWalk(root, declarations=declarations, discovers=discovers,
                      ignore_rules=WorkspaceIgnore(root, ignored), strict=strict)
    outcomes = walk_shared(walk.root, walk.rules, containment_root=walk.root)
    with _denied(function, path):
        return walk.finish(outcomes)


def test_a_declared_file_whose_details_cannot_be_read_keeps_its_claim(tmp_path):
    _notes(tmp_path, 'docs/locked.md', 'docs/open.md')

    survey = _finish_denied(tmp_path, tmp_path / 'docs/locked.md', 'stat', _declared('docs', 'docs', '*'))

    assert survey.unexamined == {'docs/locked.md': 'stat failed: permission denied'}
    assert survey.unresolved_claims == {
        'docs': [UnresolvedClaim('entry', 'docs/locked.md', 'docs/locked.md', 'stat failed: permission denied')]}
    assert set(survey.files) == {'docs/open.md'} and not survey.complete
    assert survey.ownership('docs/locked.md').undecided == 'stat failed: permission denied'


def test_a_declaration_whose_file_cannot_be_located_takes_nothing(tmp_path):
    """Where a listed name leads decides whether it may be taken at all, so one that cannot be resolved stops the rest."""
    _notes(tmp_path, 'docs/first.md', 'docs/lost.md', 'docs/plan.md', 'notes/plan.md')
    declarations = _declared('docs', 'docs', '*'), _declared('notes', 'notes', '*')

    survey = _finish_denied(tmp_path, tmp_path / 'docs/lost.md', 'realpath', *declarations)

    assert set(survey.files) == {'notes/plan.md'} and survey.declared_matches == {'notes': 1}
    assert survey.unlisted == {'docs': "declaration 'docs': permission denied"}
    assert survey.unlisted_declarations == {'docs'} and survey.error == 'PermissionError'
    assert survey.ownership('docs/plan.md').undecided == "declaration 'docs': permission denied"


def test_a_discovered_file_that_cannot_be_located_stops_the_survey(tmp_path):
    _notes(tmp_path, 'docs/lost.md', 'docs/plan.md')
    with pytest.raises(PermissionError):
        _finish_denied(tmp_path, tmp_path / 'docs/lost.md', 'realpath', discovers=True)


def test_a_strict_survey_raises_for_a_bad_declaration_and_reports_an_unreadable_one(tmp_path):
    _notes(tmp_path, 'docs/plan.md')
    with pytest.raises(ValueError, match='outside repo_root'):
        _survey(tmp_path, _declared('outside', '..', '*'), strict=True)
    refused = _survey(tmp_path, _declared('outside', '..', '*'))
    assert refused.anchors == {'outside': ('..', 'unlistable')} and refused.unlisted_declarations == {'outside'}
    with pytest.raises(ValueError, match='is a file; `files` selects'):
        _survey(tmp_path, _declared('plan', 'docs/plan.md', '*'), strict=True)

    survey = _finish_denied(tmp_path, tmp_path / 'docs/plan.md', 'realpath', _declared('docs', 'docs', '*'), strict=True)
    assert survey.unlisted_declarations == {'docs'} and not survey.files


@pytest.mark.parametrize(('declaration', 'moved', 'target'), [
    (_declared('docs', 'docs', '*'), 'docs/moved.md', 'outside/moved.md'),
    (_declared('docs', 'docs/moved.md'), 'docs/moved.md', 'ws/.git/moved.md'),
], ids=['outside-the-workspace', 'into-a-private-folder'])
def test_a_file_that_moves_out_of_bounds_after_it_was_listed_rejects_its_declaration(tmp_path, monkeypatch, declaration,
                                                                                     moved, target):
    """Nothing the declaration selected is taken, including the files examined before the one that moved."""
    root = tmp_path / 'ws'
    _notes(root, 'docs/first.md', 'docs/moved.md', 'docs/open.md')
    walk = SurveyWalk(root, declarations=[declaration], discovers=False, ignore_rules=None)
    outcomes = walk_shared(walk.root, walk.rules, containment_root=walk.root) if walk.rules else ()
    real = os.path.realpath
    monkeypatch.setattr(os.path, 'realpath', lambda path, *args, **kwargs: (
        str(tmp_path / target) if logical_path(path) == root / moved else real(path, *args, **kwargs)))

    survey = walk.finish(outcomes)

    assert not survey.observations and not survey.selectors and not survey.declared_matches
    assert survey.unlisted_declarations == {'docs'} and not survey.complete
    # What it names is against the rules, so it has no claim that could hold a file back.
    assert not survey.unresolved_claims


def test_a_listed_file_that_became_a_folder_is_selected_but_not_taken(tmp_path):
    _notes(tmp_path, 'docs/plan.md', 'docs/open.md')
    walk = SurveyWalk(tmp_path, declarations=[_declared('docs', 'docs', '*')], discovers=False, ignore_rules=None)
    outcomes = walk_shared(walk.root, walk.rules, containment_root=walk.root)
    (tmp_path / 'docs/plan.md').unlink()
    (tmp_path / 'docs/plan.md').mkdir()

    survey = walk.finish(outcomes)

    assert survey.complete and set(survey.files) == {'docs/open.md'}
    assert survey.ownership('docs/plan.md').excluded == 'not a regular file'


def test_a_declared_folder_with_an_unlistable_child_is_not_fully_listed(tmp_path):
    _notes(tmp_path, 'docs/open.md', 'docs/private/plan.md')
    with _denied('scandir', tmp_path / 'docs/private'):
        survey = _survey(tmp_path, _declared('docs', 'docs', '*'), discovers=False)

    assert set(survey.files) == {'docs/open.md'} and survey.declared_matches == {'docs': 1}
    assert survey.unlisted_declarations == {'docs'} and set(survey.inaccessible) == {'docs/private'}
    assert survey.ownership('docs/private/plan.md').undecided == 'a folder above it could not be listed'


@pytest.mark.parametrize('trouble', ['its-name-is-listed', 'its-folder-is-not'])
def test_a_declared_path_is_missing_only_when_a_listing_proves_it(tmp_path, trouble):
    """Windows can call a path missing that is only out of reach, and that must never withdraw its files."""
    _notes(tmp_path, 'docs/sub/plan.md', 'docs/open.md')
    real = os.stat

    def stat(path, *args, **kwargs):
        if not isinstance(path, int) and logical_path(path) == tmp_path / 'docs/sub':
            raise FileNotFoundError(2, 'missing', str(path))
        return real(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch, (
            _denied('scandir', tmp_path / 'docs') if trouble == 'its-folder-is-not' else nullcontext()):
        patch.setattr(os, 'stat', stat)
        survey = _survey(tmp_path, _declared('sub', 'docs/sub', '*'), discovers=False)

    assert survey.anchors == {'sub': ('docs/sub', 'unlistable')} and not survey.declared_matches
    assert survey.unlisted == survey.inaccessible == {'docs/sub': "declaration 'sub': its path leads to no file or folder"}
    assert survey.error == 'DeclarationUnlistable' and survey.ownership('docs/sub/plan.md').undecided


def test_discovery_judges_a_linked_file_by_where_it_leads(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'open.md', 'real/plan.md', 'build/out.md', 'real/.git/kept.md')
    for name in ('real', 'build', 'real/.git'):
        _link(root / 'docs' / f'to-{name.replace("/", "-")}', root / name)

    survey = survey_workspace(root, discovers=True, ignore_rules=WorkspaceIgnore(root, ('/build/',)))

    assert set(survey.files) == {'open.md', 'real/plan.md'} and survey.complete
    # The path each file was reached by stays with what was seen, and a file reached by its own name needs none.
    assert {key: [seen.spelling for seen in facts] for key, facts in survey.observations.items()} == {
        'open.md': [None], 'real/plan.md': ['docs/to-real/plan.md']}


@pytest.mark.parametrize(('declarations', 'start'), [((), '.'), ((_declared('docs', 'docs', '*'),), 'docs')],
                         ids=['discovery', 'declaration'])
def test_a_walk_that_stops_early_leaves_the_rest_of_its_folder_undecided(tmp_path, monkeypatch, declarations, start):
    """A file it had not reached yet is not evidence that the file is gone."""
    _notes(tmp_path, *(f'docs/note-{number}.md' for number in range(5)))
    if declarations:
        monkeypatch.setattr('daecore.filesystem_walk.MAX_TRAVERSAL_FILES', 2)

    survey = _survey(tmp_path, *declarations, discovers=not declarations,
                     limits=None if declarations else TraversalLimits(files=2, directories=10))

    assert survey.unexamined == {start: 'the walk stopped before it finished'} and not survey.complete
    assert survey.ownership('docs/gone.md').undecided


def _seen(source: str | None, spelling: str | None = None, *, size: int = 50) -> Observed:
    return Observed('declared' if source else 'discovered', source, size, 100, None, 'local', spelling)


def _facts(observations=None, *, complete=False, **facts) -> Survey:
    return Survey(observations or {}, facts.pop('unexamined', {}), {}, (), complete, **facts)


def _earlier(path: str | None = None, *selected_by: str) -> SimpleNamespace:
    """What an earlier index recorded for a file: the path it was taken by, and the declarations that selected it."""
    return SimpleNamespace(selected_path=lambda _key: path, selected_by=lambda _key, name: name in selected_by)


def test_a_file_taken_through_a_folder_that_now_fails_to_list_stays_undecided():
    survey = _facts(inaccessible={'docs/linked': 'denied'})
    assert survey.ownership('real/a.md', _earlier('docs/linked/a.md')).undecided == 'a folder above it could not be listed'
    # Without that earlier path nothing ties the file to the folder, and a complete survey needs no earlier answer.
    assert survey.ownership('real/a.md').undecided is None
    assert _facts(complete=True, inaccessible={'docs/linked': 'denied'}).ownership(
        'real/a.md', _earlier('docs/linked/a.md')).undecided is None


def test_a_file_seen_now_is_not_held_by_the_folder_it_was_once_taken_through():
    survey = _facts({'real/a.md': [_seen(None)]}, inaccessible={'docs/linked': 'denied'})
    assert survey.ownership('real/a.md', _earlier('docs/linked/a.md')).file == _seen(None)


def test_a_file_is_held_by_the_folder_its_declaration_reaches_it_through():
    survey = _facts({'real/a.md': [_seen('docs', 'linked/a.md')]}, selectors={'real/a.md': ('docs',)},
                    declarations=('docs',), anchors={'docs': ('docs', 'folder')}, inaccessible={'docs/linked': 'denied'})
    assert survey.ownership('real/a.md').undecided == 'a folder above it could not be listed'


def test_an_unexamined_entry_on_a_files_earlier_path_leaves_it_undecided():
    survey = _facts(unexamined={'docs/linked': 'stat failed: permission denied'})
    assert survey.ownership('real/a.md', _earlier('docs/linked/a.md')).undecided == 'stat failed: permission denied'
    assert survey.ownership('real/a.md') == survey.ownership('real/a.md', _earlier())


def test_a_declaration_that_selected_a_file_before_holds_it_while_it_cannot_be_checked():
    claim = UnresolvedClaim('declaration', 'docs', 'docs', 'denied')
    survey = _facts({'real/a.md': [_seen('later', 'a.md')]}, selectors={'real/a.md': ('later',)},
                    declarations=('first', 'later'), anchors={'first': ('docs', 'folder'), 'later': ('real', 'folder')},
                    unresolved_claims={'first': [claim]})
    assert survey.ownership('real/a.md', _earlier(None, 'first')).undecided == (
        "the earlier declaration 'first' could not be checked")
    assert survey.ownership('real/a.md', _earlier(None, 'later')).file.source_name == 'later'


@pytest.mark.parametrize('claimed_by', ['first', 'second', 'third'])
def test_only_declarations_before_the_owner_can_hold_a_file_it_read(claimed_by):
    key, names = 'real/a.md', ('first', 'second', 'third')
    claim = UnresolvedClaim('entry', key, key, 'denied')
    options = dict(selectors={key: ('second',)}, declarations=names, anchors=dict.fromkeys(names, ('real', 'folder')),
                   unresolved_claims={claimed_by: [claim]})
    read = _facts({key: [_seen('second', 'a.md')]}, **options)
    assert (read.ownership(key).undecided == 'denied') == (claimed_by == 'first')
    # The owner's own claim matters only while its file was not read.
    unread = _facts(**options)
    assert (unread.ownership(key).undecided == 'denied') == (claimed_by != 'third')


def test_a_file_belongs_to_its_first_selector_wherever_that_fact_was_recorded():
    key, options = 'a.md', dict(selectors={'a.md': ('first', 'second')}, declarations=('first', 'second'), complete=True)
    for facts in ([_seen('first', 'a.md'), _seen('second', 'a.md')], [_seen('second', 'a.md'), _seen('first', 'a.md')]):
        assert _facts({key: facts}, **options).ownership(key).file.source_name == 'first'


def test_only_a_declared_empty_file_counts_as_one_a_person_chose():
    survey = _facts({'declared.md': [_seen('docs', 'declared.md', size=0)], 'full.md': [_seen('docs', 'full.md')],
                     'found.md': [_seen(None, size=0)]},
                    selectors={'declared.md': ('docs',), 'full.md': ('docs',), 'folder.md': ('docs',)},
                    declarations=('docs',), complete=True)
    assert survey.empty_declared == {'declared.md'} and set(survey.files) == {'full.md'}
    assert survey.ownership('folder.md').excluded == 'not a regular file'


def test_an_anchor_keeps_its_last_known_kind_only_for_the_same_path():
    previous = {'file': ('a.md', 'file'), 'moved': ('old.md', 'file'), 'folder': ('docs', 'file')}
    survey = _facts(anchors={'file': ('a.md', 'missing'), 'moved': ('new.md', 'missing'), 'folder': ('docs', 'folder'),
                             'added': ('b.md', 'unlistable')})
    assert survey.anchor_evidence(previous) == {
        'file': ('a.md', 'file'), 'moved': ('new.md', 'missing'), 'folder': ('docs', 'folder'),
        'added': ('b.md', 'unlistable')}
    assert _facts(anchors=survey.anchors, inaccessible={'.': 'denied'}).anchor_evidence(previous) is previous


@pytest.mark.parametrize(('now', 'before', 'lost'), [
    (('a.md', 'missing'), ['a.md', 'file'], True),
    (('a.md', 'unlistable'), ['a.md', 'file'], False),
    (('a.md', 'missing'), ['a.md', 'folder'], False),
    (('a.md', 'missing'), ['b.md', 'file'], False),
    (('a.md', 'missing'), None, False),
    (None, ['a.md', 'file'], False),
])
def test_a_declared_file_is_missing_only_after_it_was_known_as_a_file(now, before, lost):
    survey = _facts(anchors={'plan': now} if now else {})
    assert survey.missing_file_anchor('plan', {'plan': before} if before else {}) is lost


@pytest.mark.parametrize('declared', [False, True], ids=['discovery', 'with-declarations'])
def test_a_survey_that_outgrows_memory_holds_the_same_facts(tmp_path, monkeypatch, declared):
    root = tmp_path / 'ws'
    _notes(root, *(f'{folder}/note-{number}.md' for folder in ('docs', 'notes', 'notes/deep') for number in range(5)))
    declarations = [_declared('docs', 'docs', '*'), _declared('both', 'docs', 'note-1.md'),
                    _declared('lost', 'notes/deep', '*')] if declared else []
    opened = []

    def scratch(scope):
        opened.append(sqlite3.connect(tmp_path / f'scratch-{len(opened)}.db', check_same_thread=False))
        scope.callback(opened[-1].close)
        return opened[-1]

    def look() -> Survey:
        # One file in the last folder cannot be located, so that declaration's earlier files are taken back.
        return _finish_denied(root, root / 'notes/deep/note-4.md', 'realpath', *declarations,
                              discovers=not declared, ignored=('/notes/note-3.md',))

    if not declared:
        (root / 'notes/deep/note-4.md').unlink()
    small = look()
    # On Windows a folder that fits in one window takes a shortcut, which must apply the same ignore lines.
    for module in (survey_store, examination):
        monkeypatch.setattr(module, 'WINDOW', 2 if declared else 6)
    with spill_surveys_with(scratch):
        large = look()

    assert len(opened) == 1 and not isinstance(large.observations, dict)
    assert list(large.entries()) == list(small.entries()) and large.files == small.files
    assert dict(large.observations) == small.observations and dict(large.selectors) == small.selectors
    assert len(large.observations) == len(small.observations) and len(small.files) == (5 if declared else 13)
    assert large.declared_matches == small.declared_matches == ({'docs': 5, 'both': 1} if declared else {})
    assert 'docs/gone.md' not in large.observations and ('docs/note-1.md' in large.selectors) == declared
