"""Only explicitly approved callers may cross a package's private names."""
from __future__ import annotations

import pytest

from tests.architecture import _census
from tests.architecture._boundary_contracts import approved_boundaries


def _crossings(current):
    return {
        (owner, name, consumer)
        for owner, names in current.items()
        for name, consumers in names.items()
        for consumer in consumers
    }


def _crossing_differences(current, approved):
    live = _crossings(current)
    allowed = _crossings({owner: entry['names'] for owner, entry in approved.items()})
    return [
        *(f'unapproved private-name crossing {owner}.{name} <- {consumer}'
          for owner, name, consumer in sorted(live - allowed)),
        *(f'remove obsolete private-name exception {owner}.{name} <- {consumer}'
          for owner, name, consumer in sorted(allowed - live)),
    ]


def test_private_names_have_only_their_approved_callers():
    problems = _crossing_differences(_census.private_crossings_by_owner(), approved_boundaries('private_names'))
    assert not problems, '\n'.join(problems)


@pytest.mark.parametrize(('files', 'expected'), [
    (
        {'store/__init__.py': '', 'store/core.py': 'def _hidden():\n    pass\n',
         'user/__init__.py': '', 'user/reader.py': 'from ..store.core import _hidden\n'},
        {'daecore.store.core': {'_hidden': ['daecore.user.reader']}},
    ),
    (
        {'store/__init__.py': '', 'store/core.py': '_LIMIT = 3\n',
         'user/__init__.py': '', 'user/reader.py': 'from daecore.store import core\nx = core._LIMIT\n'},
        {'daecore.store.core': {'_LIMIT': ['daecore.user.reader']}},
    ),
    (
        {'store/__init__.py': '', 'store/core.py': 'def _hidden():\n    pass\n',
         'store/peer.py': 'from .core import _hidden\n'},
        {},
    ),
    (
        {'_leaf.py': '', 'user/__init__.py': '', 'user/reader.py': 'from daecore import _leaf\n'},
        {},
    ),
])
def test_crossings_resolve_relative_imports_and_skip_modules(tmp_path, monkeypatch, files, expected):
    src = tmp_path / 'daecore'
    paths = []
    for relative, body in {'__init__.py': '', **files}.items():
        path = src / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding='utf-8')
        paths.append(path)
    monkeypatch.setattr(_census, 'SRC', src)
    monkeypatch.setattr(_census, 'source_python_files', lambda: sorted(paths))
    assert _census.private_crossings_by_owner() == expected


def test_an_existing_private_name_does_not_authorize_an_extra_caller():
    approved = {'daecore.store': {'names': {'_hidden': ['daecore.reader']}}}
    assert not _crossing_differences({'daecore.store': {'_hidden': ['daecore.reader']}}, approved)
    problems = _crossing_differences(
        {'daecore.store': {'_hidden': ['daecore.reader', 'daecore.writer']}}, approved,
    )
    assert problems == ['unapproved private-name crossing daecore.store._hidden <- daecore.writer']
    assert _crossing_differences({}, approved) == [
        'remove obsolete private-name exception daecore.store._hidden <- daecore.reader',
    ]
