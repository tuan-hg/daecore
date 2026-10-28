"""`daecore memory correct`: the operator's correction, applied as the agents' tool applies it."""
from __future__ import annotations

import json
import types

import pytest

from daecore import exit_codes
from daecore.cli.commands.memory import verbs
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _args(*ids, replace=None, retire=False, merge=None, reason='the record changed', yes=True, json_mode=True):
    return types.SimpleNamespace(ids=list(ids), replace=replace, retire=retire, merge=merge, reason=reason,
                                 yes=yes, json=json_mode)


@pytest.fixture
def store(tmp_path, monkeypatch):
    from daecore.memory.store import MemoryStore

    store = MemoryStore(store_config(tmp_path))
    monkeypatch.setattr(verbs, '_memory_store', lambda: store)
    yield store
    store.close()


def _run(capsys, args):
    code = verbs.cmd_memory_correct(args)
    captured = capsys.readouterr()
    return code, captured.out


def test_replace_applies_once_and_the_identical_command_reports_its_first_result(store, capsys):
    target = store.remember('The cache holds 256 entries.').record

    code, out = _run(capsys, _args(target.id[:12], replace='The cache holds 512 entries.'))

    payload = json.loads(out)
    assert code == exit_codes.OK and (payload['schema_version'], payload['ok']) == (1, True)
    assert (payload['outcome'], payload['retired'], payload['replayed']) == ('replaced', [target.id], False)
    winner = store.get(payload['id'])
    assert winner.is_current and winner.content == 'The cache holds 512 entries.'
    assert not store.get(target.id).is_current
    events = len(store.list_events())
    # Rerunning the command, say after an interruption, reports the committed
    # result whatever form of the id it names, and writes nothing.
    code, out = _run(capsys, _args(target.id, replace='The cache holds 512 entries.'))
    again = json.loads(out)
    assert code == exit_codes.OK and again['replayed'] is True
    assert (again['correction_id'], again['id']) == (payload['correction_id'], payload['id'])
    assert len(store.list_events()) == events


def test_retire_and_merge_each_apply_one_correction(store, capsys):
    from daecore.memory.records.contracts import memory_id

    wrong = store.remember('The deploy runs on Fridays.').record
    first = store.remember('Retries stop after five attempts.').record
    second = store.remember('A retry gives up after five tries.').record

    code, out = _run(capsys, _args(wrong.id, retire=True))
    retired = json.loads(out)
    assert code == exit_codes.OK and retired['outcome'] == 'retired' and 'id' not in retired
    assert not store.get(wrong.id).is_current

    merged_text = 'Retries stop after five attempts.' + ' Each waits twice as long as the last.'
    code, out = _run(capsys, _args(first.id, second.id, merge=merged_text, reason='they state one rule'))
    merged = json.loads(out)
    assert code == exit_codes.OK and merged['outcome'] == 'merged'
    assert sorted(merged['retired']) == sorted([first.id, second.id]) and merged['id'] == memory_id(merged_text)
    assert not store.get(first.id).is_current and not store.get(second.id).is_current
    assert merged['correction_id'] != retired['correction_id']


@pytest.mark.parametrize(('args', 'message'), [
    (_args('mem_a', merge='One fact.'), '--merge takes two or more memory IDs'),
    (_args('mem_a', 'mem_b', replace='One fact.'), '--replace takes exactly one memory ID'),
    (_args('mem_a', 'mem_a', merge='One fact.'), 'mem_a is named twice'),
    (_args('mem_a', replace='   '), '--replace needs the corrected text'),
    (_args('mem_a', retire=True, yes=False), 'also requires --yes'),
])
def test_a_mistaken_command_refuses_before_reading_memory(monkeypatch, capsys, args, message):
    monkeypatch.setattr(verbs, '_memory_store', lambda: pytest.fail('a refused command opened the store'))

    code, out = _run(capsys, args)

    error = json.loads(out)
    assert code == exit_codes.USAGE and error['ok'] is False and message in error['error']


def test_a_non_interactive_run_without_yes_refuses_and_changes_nothing(store, capsys):
    target = store.remember('The service listens on port 3001.').record
    revision = store.observe(target.id).memory_revision

    code, out = _run(capsys, _args(target.id, retire=True, yes=False, json_mode=False))

    assert code == exit_codes.USAGE and 'pass --yes' in out
    assert store.observe(target.id).memory_revision == revision


def test_the_review_shows_the_current_text_and_a_declined_prompt_changes_nothing(store, capsys, monkeypatch):
    target = store.remember('The service listens on port 3001.').record
    monkeypatch.setattr('daecore.term.prompts.confirm', lambda *_args, **_kwargs: False)

    code, out = _run(capsys, _args(target.id, replace='The service listens on port 3002.', yes=False,
                                   json_mode=False))

    assert code == exit_codes.OK and 'The service listens on port 3001.' in out and 'Nothing corrected' in out
    assert store.get(target.id).is_current


def test_an_applied_correction_names_its_undo(store, capsys):
    target = store.remember('The service listens on port 3001.').record

    code, out = _run(capsys, _args(target.id, replace='The service listens on port 3002.', json_mode=False))

    assert code == exit_codes.OK and 'daecore memory revert corr_' in out and 'Correction applied' in out


def test_a_retired_target_is_refused_by_the_shared_checks(store, capsys):
    target = store.remember('The service listens on port 3001.').record
    assert _run(capsys, _args(target.id, retire=True))[0] == exit_codes.OK

    code, out = _run(capsys, _args(target.id, replace='The service listens on port 3002.'))

    error = json.loads(out)
    assert code == exit_codes.FAILED and error['code'].startswith('correct.action_preflight')
