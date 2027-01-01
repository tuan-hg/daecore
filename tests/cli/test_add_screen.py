"""What `daecore add` shows on a terminal while it builds the index."""
from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.commands.add import cmd_add
from daecore.retrieval import embedders
from daecore.retrieval.build import state
from daecore.storage.index import connections
from daecore.storage.index.generations import publication
from tests._helpers.model_stubs import model_free_release_stack
from tests._helpers.watching import wait_for
from tests.term.shape import redrawn
from tests.term.streams import ColorTTY, one_terminal

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')


@pytest.fixture
def terminal(monkeypatch) -> ColorTTY:
    return one_terminal(monkeypatch)


def _folder(root: Path, *names: str) -> Path:
    root.mkdir()
    for name in names:
        (root / name).write_text(f'# {name}\n\n' + f'The {root.name} project explains {name} here. ' * 12, encoding='utf-8')
    return root


def _add(root: Path, **options) -> int:
    with model_free_release_stack():
        return cmd_add(SimpleNamespace(path=str(root), yes=True, **options))


# Each long step of a build, and what the terminal says while it runs.
_STEPS = ((connections, 'snapshot_index_copy', 'Copying the index...'), (embedders, 'embed_passages', 'Indexing files...'),
          (state, 'complete_stage', 'Saving the index...'), (publication, 'commit_generation', 'Checking the index...'))


def _during_each_step(monkeypatch, meanwhile) -> list[str]:
    """Run ``meanwhile`` with a step's words before that step does its work. Returns the words, in order, as they pass."""
    # A module first loaded during the test would keep the wrapped steps it imports by name, for every later test.
    importlib.import_module('daecore.retrieval.build.ledger_candidate')
    passed = []

    def before(step, words):
        def run(*args, **kwargs):
            meanwhile(words)
            passed.append(words)
            return step(*args, **kwargs)
        return run

    for owner, name, words in _STEPS:
        monkeypatch.setattr(owner, name, before(getattr(owner, name), words))
    return passed


@pytest.fixture
def steps_shown(monkeypatch, terminal) -> list[str]:
    """Hold each long step until the terminal names it."""
    return _during_each_step(
        monkeypatch, lambda words: wait_for(lambda: words in '\n'.join(redrawn(terminal)), timeout=8))


# Each test asks for the terminal once it runs: pytest puts its own streams back between the setup and the test.
def test_every_long_step_of_a_first_folder_is_named_while_it_runs(tmp_path, request):
    terminal, shown = map(request.getfixturevalue, ('terminal', 'steps_shown'))
    assert _add(_folder(tmp_path / 'first', 'README.md', 'guide.md')) == exit_codes.OK
    assert list(dict.fromkeys(shown)) == ['Indexing files...', 'Saving the index...', 'Checking the index...']
    assert not any('...' in row for row in redrawn(terminal))


def test_a_folder_added_to_an_index_only_has_its_own_files_to_read(tmp_path, request):
    assert _add(_folder(tmp_path / 'first', 'README.md')) == exit_codes.OK
    terminal, shown = map(request.getfixturevalue, ('terminal', 'steps_shown'))
    assert _add(_folder(tmp_path / 'second', 'README.md', 'guide.md')) == exit_codes.OK
    assert set(shown) == {'Indexing files...'}
    assert not any('...' in row for row in redrawn(terminal))


def test_a_moved_folder_shows_the_same_steps(tmp_path, request):
    root = _folder(tmp_path / 'first', 'README.md')
    assert _add(root) == exit_codes.OK
    moved = root.rename(tmp_path / 'renamed')
    if not getattr(moved.stat(), 'st_birthtime_ns', 0):
        pytest.skip('this filesystem cannot prove that a folder moved')
    shown = request.getfixturevalue('steps_shown')
    assert _add(moved) == exit_codes.OK
    # The files moved with their text, so nothing is embedded again.
    assert {'Copying the index...', 'Saving the index...', 'Checking the index...'} <= set(shown)


def test_json_output_shows_no_steps_on_the_terminal(tmp_path, monkeypatch, request):
    terminal = request.getfixturevalue('terminal')
    monkeypatch.setattr('daecore.term.live_row.appear_at', lambda since: since)  # Even quick work would show.
    passed = _during_each_step(monkeypatch, lambda _words: redrawn(terminal))
    assert _add(_folder(tmp_path / 'first', 'README.md', 'guide.md'), json=True) == exit_codes.OK
    assert 'Checking the index...' in passed
    assert 'the index...' not in terminal.getvalue()
