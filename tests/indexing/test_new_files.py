"""A reported new file is placed from its path alone, where a walk would place it, and asks for a walk only when it must."""
from __future__ import annotations

import json

import pytest

from daecore.eligibility.declared import own_spelling
from daecore.retrieval import observed_edits
from tests.indexing.test_sweep import (
    _DISCOVERY,
    _NOTE,
    _T0,
    _link,
    _unlistable,
    _Workspace,
    _written_before,
)

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_SOURCE = '[[workspace."ws-a".sources]]\nname = "{}"\npath = "{}"\n'
_FOLDER = _SOURCE + 'files = {}\n'


def _walked(tmp_path, stanza: str, files: dict[str, bytes]) -> _Workspace:
    """A workspace whose files a walk has just compared under these declarations."""
    workspace = _Workspace(tmp_path, files, stanza=stanza)
    assert workspace.apply_policy(_T0).applied
    return workspace


def _report(workspace: _Workspace, key: str) -> str | None:
    with workspace.connect() as conn:
        return observed_edits.mark_observed(conn, workspace.config, key, workspace.policy(), _T0)


def test_a_new_file_gets_the_row_a_walk_would_give_it(tmp_path):
    stanza = (_FOLDER.format('records', 'data', '["*.json", "!private/", "private/open.*"]')
              + _FOLDER.format('reports', './data/reports', '["*"]') + _SOURCE.format('page', 'site/page.json') + _DISCOVERY)
    workspace = _walked(tmp_path, stanza, {'data/a.json': b'{"a": 1}', 'data/reports/a.csv': b'name\nA\n', 'notes/a.md': _NOTE,
                                           'data/private/a.md': _NOTE, 'site/page.json': b'{"page": 1}'})
    requested = workspace.workspace().sweep_requested
    placed = {
        'data/new.json': ('declared', 'records', 'new.json', ['records']),
        'data/reports/new.json': ('declared', 'records', 'reports/new.json', ['records', 'reports']),
        'data/reports/new.csv': ('declared', 'reports', 'new.csv', ['reports']),
        'data/private/open.json': ('declared', 'records', 'private/open.json', ['records']),
        'data/new.md': ('discovered', None, None, []),
        'notes/new.md': ('discovered', None, None, []),
    }
    left_out = ('data/new.txt', 'notes/new.json', 'site/new.json')
    for key in (*placed, *left_out):
        workspace.write(key, b'{"new": 1}' if key.endswith('.json') else _NOTE)
    workspace.write('data/empty.json', b'')

    assert {key: _report(workspace, key) for key in placed} == dict.fromkeys(placed)
    assert {_report(workspace, key) for key in (*left_out, 'data/empty.json')} == {'ignored'}

    def selection(row):
        return row.lane, row.source_name, row.selected_as, json.loads(row.selectors)

    assert {key: selection(workspace.row(key)) for key in placed} == placed
    assert [key for key in (*left_out, 'data/empty.json') if workspace.row(key) is not None] == []
    # Nothing asked for a walk, and the next one agrees with every row.
    assert workspace.workspace().sweep_requested == requested
    assert set(workspace.drain(_T0)) == set(placed)
    found = workspace.sweep(_T0)
    assert (found.due, found.complete) == ({}, True)
    assert {key: selection(workspace.row(key)) for key in placed} == placed


def test_a_file_that_is_gone_again_asks_for_nothing(tmp_path):
    workspace = _walked(tmp_path, _FOLDER.format('docs', 'docs', '["*"]') + _DISCOVERY, {'docs/a.md': _NOTE})
    requested = workspace.workspace().sweep_requested

    assert _report(workspace, 'docs/draft.md') == _report(workspace, 'draft.md') == 'ignored'

    assert workspace.workspace().sweep_requested == requested


def test_a_new_file_beside_one_reached_through_a_link_asks_for_a_walk(tmp_path):
    root = tmp_path / 'ws-a'
    _written_before(root, {'real/a.json': b'{"a": 1}', 'docs/a.md': _NOTE, 'other/a.md': _NOTE})
    _link(root / 'docs' / 'linked', root / 'real')
    workspace = _walked(tmp_path, _FOLDER.format('docs', 'docs', '["*"]') + _DISCOVERY, {})
    assert workspace.row('real/a.json').selected_as == 'linked/a.json'
    for key in ('real/new.json', 'other/new.json'):
        workspace.write(key, b'{"new": 1}')

    assert (_report(workspace, 'real/new.json'), _report(workspace, 'other/new.json')) == ('survey', 'ignored')

    assert workspace.sweep(_T0).due == {'real/new.json': 'new'}
    assert workspace.row('real/new.json').selected_as == 'linked/new.json'


@pytest.mark.parametrize('later', [_FOLDER.format('docs', 'other', '["*"]'), ''], ids=['moved', 'removed'])
def test_files_a_declaration_left_behind_say_nothing_about_a_new_one(tmp_path, later):
    workspace = _walked(tmp_path, _FOLDER.format('docs', 'docs', '["*"]'), {'docs/a.json': b'{"a": 1}'})
    workspace.declare(later + _FOLDER.format('more', 'more', '["*"]') + _DISCOVERY)
    assert workspace.apply_policy(_T0).applied
    assert (workspace.row('docs/a.json').source_name, workspace.row('docs/a.json').pending) == ('docs', 'held')
    workspace.write('docs/new.json', b'{"new": 1}')
    workspace.write('docs/new.md', _NOTE)

    assert (_report(workspace, 'docs/new.json'), _report(workspace, 'docs/new.md')) == ('ignored', None)


def test_a_folder_that_cannot_be_listed_keeps_its_old_declaration_to_itself(tmp_path):
    workspace = _walked(tmp_path, _FOLDER.format('docs', 'docs', '["*"]'), {'docs/a.json': b'{"a": 1}', 'docs/private/b.json': b'{"b": 1}'})
    with _unlistable(workspace, 'docs/private'):
        workspace.declare(_FOLDER.format('more', 'more', '["*"]') + _DISCOVERY)
        assert workspace.apply_policy(_T0).applied
        kept = workspace.row('docs/private/b.json')
        assert (kept.source_name, kept.pending) == ('docs', None)
        workspace.write('docs/new.json', b'{"new": 1}')

        assert _report(workspace, 'docs/new.json') == 'ignored'


@pytest.mark.parametrize('stanza', [
    pytest.param(_SOURCE.format('later', 'later/new.json'), id='the-file-itself'),
    pytest.param(_FOLDER.format('later', 'later', '["*"]'), id='a-folder-no-walk-has-listed'),
])
def test_a_declared_path_that_was_missing_waits_for_the_walk_that_finds_it(tmp_path, stanza):
    """Until a walk has seen what the path names, the absence of its files proves nothing."""
    workspace = _walked(tmp_path, stanza + _DISCOVERY, {'docs/a.md': _NOTE})
    assert workspace.workspace().anchors['later'][1] == 'missing'
    workspace.write('later/new.json', b'{"new": 1}')

    assert _report(workspace, 'later/new.json') == 'survey'

    assert workspace.sweep(_T0).due == {'later/new.json': 'new'}


@pytest.mark.parametrize(('anchor', 'key', 'spelling'), [
    ('.', 'docs/a.md', 'docs/a.md'), ('docs', 'docs/sub/a.md', 'sub/a.md'), ('docs/a.md', 'docs/a.md', ''),
    ('docs', 'docs2/a.md', None), ('docs/a.md', 'docs/a.md.bak', None), ('docs/sub', 'docs/a.md', None),
])
def test_a_file_is_spelled_below_the_folder_that_holds_it(anchor, key, spelling):
    assert own_spelling(anchor, key) == spelling


@pytest.mark.parametrize('key', ['docs/a.md', 'DOCS'])
def test_letter_case_alone_decides_nothing(key):
    with pytest.raises(ValueError, match='letter case'):
        own_spelling('Docs', key)
