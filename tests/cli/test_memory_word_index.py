"""`daecore memory rebuild-word-index`: what it reports and how it exits for each state of the index."""
from __future__ import annotations

import types

import pytest

from daecore import exit_codes
from daecore.cli.commands.memory import word_index
from daecore.cli.parser.builder import build_parser

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_the_parser_routes_the_command_and_its_check_mode() -> None:
    args = build_parser().parse_args(['memory', 'rebuild-word-index', '--check'])
    assert args.check is True
    assert build_parser().parse_args(['memory', 'rebuild-word-index']).check is False


def test_a_sound_index_reports_a_match_through_the_real_store(capsys) -> None:
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore

    store = MemoryStore(load_config())
    store.remember('The harbour ferry leaves at dawn.')
    store.close()

    assert word_index.cmd_rebuild_word_index(types.SimpleNamespace(check=False)) == exit_codes.OK
    assert 'matches the stored memories' in capsys.readouterr().out


@pytest.mark.parametrize(('check', 'found', 'code', 'said'), [
    # A check that finds a difference changes nothing and exits as drift, so a script can tell.
    (True, {'entry_faults': 2, 'text_error': 'malformed', 'rebuilt': False}, exit_codes.DRIFT,
     '2 memories missing from or left over in the index'),
    (True, {'entry_faults': 0, 'text_error': 'malformed', 'rebuilt': False}, exit_codes.DRIFT,
     'indexed words differ from the stored text'),
    (False, {'entry_faults': 1, 'text_error': 'malformed', 'rebuilt': True}, exit_codes.OK,
     'Word index rebuilt from the stored memories'),
])
def test_each_outcome_has_its_words_and_exit_code(monkeypatch, capsys, check, found, code, said) -> None:
    from daecore.memory.store import MemoryStore

    asked = []
    monkeypatch.setattr(MemoryStore, 'repair_word_index', lambda self, *, rebuild: asked.append(rebuild) or found)

    assert word_index.cmd_rebuild_word_index(types.SimpleNamespace(check=check)) == code
    assert asked == [not check]
    shown = ' '.join(capsys.readouterr().out.split())
    assert said in shown
    # SQLite's own reason is not shown: it names internals, not what to do.
    assert 'malformed' not in shown


def test_a_rebuild_that_cannot_be_proven_fails_without_claiming_a_repair(monkeypatch, capsys) -> None:
    from daecore.memory.store import MemoryStore

    def unproven(self, *, rebuild):
        raise RuntimeError('the rebuilt word index still differs from the records: 1 entries')

    monkeypatch.setattr(MemoryStore, 'repair_word_index', unproven)

    assert word_index.cmd_rebuild_word_index(types.SimpleNamespace(check=False)) == exit_codes.FAILED
    shown = capsys.readouterr().out
    assert 'could not be proven' in shown and 'rebuilt from' not in shown
