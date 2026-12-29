"""What a look tells about the parts of a workspace it could not read, and when it says nothing at all."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from daecore.eligibility.survey import Unread
from daecore.eligibility.survey_walk import survey_workspace
from daecore.filesystem_walk import TraversalLimits
from daecore.ignore_policy import WorkspaceIgnore
from tests._helpers.locked_folder import deny_listing


def _survey(root, *declarations, **options):
    return survey_workspace(root, declarations=declarations, discovers=True, ignore_rules=WorkspaceIgnore(root, ()), **options)


@pytest.fixture
def root(tmp_path):
    root = tmp_path / 'atlas'
    for name in ('guide.md', 'docs/setup.md', 'private/plan.md'):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text('# Page\n\nWritten for a person to read.\n', encoding='utf-8')
    return root


def _gaps(survey) -> list[tuple[str, str]]:
    return [(gap.kind, gap.path) for gap in survey.unread]


def test_a_locked_folder_is_one_gap_in_a_usable_look(root):
    with deny_listing(root / 'private'):
        survey = _survey(root)
    assert _gaps(survey) == [('folder', 'private')] and survey.unusable is None
    assert set(survey.files) == {'guide.md', 'docs/setup.md'}


@pytest.mark.skipif(sys.platform == 'darwin', reason='macOS refuses to create such a name')
def test_a_name_that_cannot_be_encoded_is_told_under_its_folder(root):
    (root / 'docs' / ('odd\ud800.md' if os.name == 'nt' else os.fsdecode(b'odd\xff.md'))).write_text('Odd.', encoding='utf-8')
    survey = _survey(root)
    assert _gaps(survey) == [('name', 'docs')] and survey.unusable is None


def test_a_declaration_that_leads_outside_is_not_told_as_an_odd_name(root):
    survey = _survey(root, SimpleNamespace(name='notes', path='../elsewhere', files=('*',)))
    (gap,) = survey.unread
    assert (gap.kind, gap.path) == ('folder', '../elsewhere') and "'notes'" in gap.reason


@pytest.mark.parametrize('why', ['its own folder', 'too many files', 'missing'])
def test_a_look_that_may_have_missed_most_of_the_workspace_is_unusable(root, why):
    if why == 'too many files':
        survey = _survey(root, limits=TraversalLimits(files=1, directories=1))
    elif why == 'missing':
        survey = _survey(root / 'nowhere')
    else:
        from tests.indexing.test_ledger_candidate import _unlistable

        with _unlistable(root):
            survey = _survey(root)
    assert survey.unusable and not survey.complete


def test_a_whole_look_has_no_gap(root):
    survey = _survey(root)
    assert survey.complete and not survey.unread and survey.unusable is None


def test_a_gap_of_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match='invalid gap'):
        Unread('something', 'docs', 'reason')
