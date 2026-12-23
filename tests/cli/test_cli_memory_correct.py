"""`daecore memory correct`: the operator's correction, applied as the agents' tool applies it."""
from __future__ import annotations

import json
import types

import pytest

from daecore import exit_codes
from daecore.cli.commands.memory import verbs
from tests._helpers.evidence_ids import MEMORIES_WITH_SHARED_PREFIX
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
    assert code == exit_codes.OK and 'schema_version' not in payload and payload['ok'] is True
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


def test_text_a_stored_memory_already_holds_makes_that_memory_the_replacement(store, capsys):
    target = store.remember('The cache holds 256 entries.').record
    existing = store.remember('The cache holds 512 entries.').record

    code, out = _run(capsys, _args(target.id, replace=existing.content))

    payload = json.loads(out)
    assert code == exit_codes.OK and (payload['outcome'], payload['id']) == ('replaced', existing.id), payload
    assert store.get(target.id).superseded_by == existing.id and store.get(existing.id).is_current
    assert len(store.list_records(include_inactive=True)) == 2


def test_text_an_unfinished_correction_holds_is_worth_another_try(store, capsys):
    """The other correction finishes on its own, so the command advises what the agents' tool advises."""
    owner = store.remember('The proxy listens on port 8080.').record
    target = store.remember('The cache holds 256 entries.').record
    held = store.remember('The cache holds 512 entries.', _pending_winner_for=owner.id).record

    code, out = _run(capsys, _args(target.id, replace=held.content, json_mode=False))

    assert code != exit_codes.OK and 'finish that correction' in out
    assert 'retry the identical command' in out
    assert store.get(target.id).is_current


def test_the_notes_a_replaced_memory_keeps_are_read_again_on_every_run(store, capsys):
    from daecore.memory.annotation_writes import annotate_record, withdraw_annotation
    from tests._helpers.memory_revisions import reviewed_revisions

    target = store.remember('The cache holds 256 entries.').record
    note = annotate_record(store, target.id, content='Measured on the staging host.',
                           expected_revisions=reviewed_revisions(store, target.id))

    first = json.loads(_run(capsys, _args(target.id, replace='The cache holds 512 entries.'))[1])
    block = first['notes_left'][target.id]
    assert block['total'] == 1 and [item['content'] for item in block['items']] == ['Measured on the staging host.']

    withdraw_annotation(store, target.id, note_id=note['note_id'], expected_revisions=reviewed_revisions(store, target.id))
    again = json.loads(_run(capsys, _args(target.id, replace='The cache holds 512 entries.'))[1])
    # The rerun reports the first result but reads the notes now: none was stored with it.
    assert again['replayed'] is True and 'notes_left' not in again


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

    # Without a terminal the question is refused on its row, as every reviewed plan is.
    assert code == exit_codes.FAILED and '✗ Not approved' in out and 'pass --yes' in out
    assert 'Correction did not finish' in out
    assert store.observe(target.id).memory_revision == revision


def test_the_review_shows_the_current_text_and_a_declined_prompt_changes_nothing(store, capsys, monkeypatch):
    from daecore import approval
    from daecore.evidence_identity import abbreviate

    target = store.remember('The service listens on port 3001.').record
    questions = []

    def decline(**kwargs):
        questions.append(kwargs['prompt'])
        return approval.ApprovalDecision(approval.ApprovalStatus.DECLINED, 'operator declined the plan')

    monkeypatch.setattr(approval, 'approve_binary', decline)

    code, out = _run(capsys, _args(target.id, replace='The service listens on port 3002.', yes=False,
                                   json_mode=False))

    # A no cancels the correction, as it cancels every reviewed plan; the question names what it changes.
    assert code == exit_codes.FAILED and 'The service listens on port 3001.' in out
    assert questions == [f'Replace {abbreviate(target.id)} with the new text?']
    assert 'Cancelled' in out and 'Nothing was corrected' in out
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
    assert code == exit_codes.FAILED and error['code'] == 'correct.target_retired'


@pytest.mark.parametrize(('module', 'name', 'code'), [
    ('daecore.memory.records.revisions', 'MemoryRevisionError', 'memory_changed'),
    ('daecore.memory.records.revisions', 'MemoryRevisionError', 'replacement_exists'),
    ('daecore.memory.records.citations', 'CitationError', 'citation_lookup_failed'),
    ('daecore.memory.canonical.retry_outcomes', 'MutationRetryError', 'mutation_in_progress'),
], ids=['changed-target', 'replacement-saved-since', 'citation-lookup', 'retry-slot'])
def test_a_refusal_raised_while_applying_keeps_its_own_code(store, capsys, monkeypatch, module, name, code):
    """These errors are ValueErrors too, so the generic usage handler must not swallow them first."""
    import importlib

    from daecore.memory import correction_request

    raised = getattr(importlib.import_module(module), name)(code, 'It cannot apply now.')
    target = store.remember('The service listens on port 3001.').record

    def refuse(*_args, **_kwargs):
        raise raised

    monkeypatch.setattr(correction_request, 'apply_correction', refuse)
    returned, out = _run(capsys, _args(target.id, retire=True))

    error = json.loads(out)
    assert returned == exit_codes.FAILED and error['code'] == f'correct.{code}'
    assert store.get(target.id).is_current


def test_a_correction_undone_since_is_never_reported_as_applied(store, capsys):
    """Rerunning the command after its correction was reverted refuses instead of replaying success."""
    target = store.remember('The deploy runs on Fridays.').record
    first = json.loads(_run(capsys, _args(target.id, retire=True))[1])
    verbs.cmd_correction_revert(types.SimpleNamespace(correction_id=first['correction_id'], json=True))
    capsys.readouterr()
    assert store.get(target.id).is_current

    code, out = _run(capsys, _args(target.id, retire=True))

    error = json.loads(out)
    assert code == exit_codes.FAILED and error['code'] == 'correct.correction_no_longer_applies'
    assert store.get(target.id).is_current
    # A new reason makes a new command, which applies.
    code, out = _run(capsys, _args(target.id, retire=True, reason='the deploy day really moved'))
    assert code == exit_codes.OK and json.loads(out)['replayed'] is False
    assert not store.get(target.id).is_current


def test_a_missing_target_still_reports_the_identical_commands_earlier_result(store, capsys, monkeypatch):
    """After a committed correction, its target can go missing, as erasure does; a rerun
    naming the full id reports that result, and a command with no receipt refuses."""
    target = store.remember('The deploy runs on Fridays.').record
    first = json.loads(_run(capsys, _args(target.id, retire=True))[1])
    observe = store.observe
    monkeypatch.setattr(store, 'observe', lambda record_id: None if record_id == target.id else observe(record_id))

    code, out = _run(capsys, _args(target.id, retire=True))
    again = json.loads(out)
    assert code == exit_codes.OK and again['replayed'] is True
    assert again['correction_id'] == first['correction_id']

    code, out = _run(capsys, _args(target.id, retire=True, reason='a different command'))
    assert code == exit_codes.FAILED and json.loads(out)['code'] == 'correct.not_found'


def test_an_identity_refusal_naming_stored_ids_is_withheld_after_erasure(store, capsys, monkeypatch):
    from daecore.evidence_identity import resolve
    from daecore.memory import reference
    from daecore.memory.publication import PublicationStamp

    matches = ('mem_' + 'a' * 64, 'mem_' + 'a' * 63 + 'b')

    def ambiguous(*_args, **_kwargs):
        return resolve('mem_aaaaaaaa', matches)

    monkeypatch.setattr(reference, 'resolve_record_reference', ambiguous)
    monkeypatch.setattr(PublicationStamp, 'is_current', lambda _stamp: False)

    code, out = _run(capsys, _args('mem_aaaaaaaa', retire=True, json_mode=False))

    assert code == exit_codes.FAILED and 'no longer available' in out
    assert not any(match in out for match in matches)


@pytest.mark.parametrize('json_mode', [False, True])
@pytest.mark.parametrize(('prefix', 'description'), [
    ('imp', 'agent memory from Claude Code or Codex. Change it in the agent app it came from.'),
    ('corp', 'a passage from a workspace file. Change it in the source file.'),
    ('doc', 'a workspace file or one of its headings. Change it in the source file.'),
    ('evt', 'a memory history entry.'), ('corr', 'a correction.'), ('edge', 'a link between records.'),
])
def test_correct_explains_which_ids_it_takes(store, capsys, prefix, description, json_mode):
    ref = f'{prefix}_abcdef12'
    code, out = _run(capsys, _args(ref, retire=True, json_mode=json_mode))
    assert code == exit_codes.FAILED
    if json_mode:
        payload = json.loads(out)
        assert payload['code'] == 'correct.invalid_request'
        out = payload['error']
    assert f'{ref} is {description} `daecore memory correct` takes saved memories (mem_ IDs).' in ' '.join(out.split())


def test_correct_offers_exact_ids_for_an_ambiguous_prefix(store, capsys):
    ids = sorted(store.remember(text).record.id for text in MEMORIES_WITH_SHARED_PREFIX)
    code, out = _run(capsys, _args('mem_da682d06', retire=True))
    assert code == exit_codes.FAILED
    assert json.loads(out)['error'] == f'mem_da682d06 matches several IDs. Use one of these in full: {", ".join(ids)}.'


def test_new_text_is_kept_exactly_as_written(store, capsys):
    """New text is saved as given, as remember saves it: padding makes it other wording."""
    from daecore.memory.records.contracts import memory_id

    target = store.remember('The cache holds 256 entries.').record
    existing = store.remember('The cache holds 512 entries.').record
    padded = '  The cache holds 512 entries.' + chr(10)

    code, out = _run(capsys, _args(target.id, replace=padded))

    payload = json.loads(out)
    assert code == exit_codes.OK and payload['outcome'] == 'replaced'
    assert store.get(target.id).superseded_by == memory_id(padded) != existing.id
    assert store.get(memory_id(padded)).content == padded and store.get(existing.id).is_current


def test_text_erased_after_it_was_read_is_never_shown(store, capsys, monkeypatch):
    """The review is stamped before reading, so a later erasure withholds it and nothing applies."""
    from daecore.memory.publication import PublicationStamp

    target = store.remember('The staging password rotates weekly.').record
    monkeypatch.setattr(PublicationStamp, 'is_current', lambda _stamp: False)

    code, out = _run(capsys, _args(target.id, retire=True, json_mode=False))

    assert code == exit_codes.FAILED and 'changed before it could be shown' in out
    assert 'The staging password rotates weekly.' not in out
    assert store.get(target.id).is_current


def test_an_interrupted_prompt_releases_the_store(store, capsys, monkeypatch):
    target = store.remember('The service listens on port 3001.').record
    closes = []
    close = store.close

    def counted_close():
        closes.append(True)
        close()

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(store, 'close', counted_close)
    monkeypatch.setattr('daecore.approval.approve_binary', interrupt)
    code, _out = _run(capsys, _args(target.id, retire=True, yes=False, json_mode=False))

    assert code == exit_codes.INTERRUPTED and closes
    assert store.get(target.id).is_current


@pytest.mark.parametrize('failing', ['profile', 'roots'])
def test_an_unreadable_index_is_a_retryable_lookup_failure(tmp_path, monkeypatch, failing):
    """However the index fails to open, carried document citations are never judged stale."""
    import sqlite3

    from daecore.memory import citation_upkeep
    from daecore.memory.records.citations import CitationError
    from daecore.storage.index import profiles

    def fail(*_args, **_kwargs):
        raise PermissionError('denied') if failing == 'profile' else sqlite3.DatabaseError('malformed')

    if failing == 'profile':
        monkeypatch.setattr(profiles, 'read_index_profile', fail)
    else:
        monkeypatch.setattr(profiles, 'read_index_profile',
                            lambda _path: types.SimpleNamespace(exists=True, resolved_index_path=tmp_path / 'i.db'))
        monkeypatch.setattr(citation_upkeep, 'workspace_roots', fail)

    with pytest.raises(CitationError) as caught:
        citation_upkeep.index_document_judge(tmp_path / 'index.db')([{'target_id': 'doc_x'}])

    assert caught.value.code == 'citation_lookup_failed' and caught.value.retryable


def test_a_refusal_after_an_erasure_since_the_read_never_names_the_expanded_id(store, capsys, monkeypatch):
    """The write step stamps again for its own result. A refusal names what was read
    before that, so an erasure completed in between withholds the refusal's details."""
    from contextlib import contextmanager

    from daecore.memory import correction_request
    from daecore.memory.publication import PublicationStamp, current_stamp

    target = store.remember('The service listens on port 3001.').record
    stamps, erased = [], {'after_read': False}
    scope = verbs.preparation_scope

    @contextmanager
    def recorded_scope(config, store):
        with scope(config, store):
            stamps.append(current_stamp())
            yield

    # Only the stamp taken before reading predates the erasure; the write step's is fresh.
    monkeypatch.setattr(verbs, 'preparation_scope', recorded_scope)
    monkeypatch.setattr(PublicationStamp, 'is_current', lambda stamp: not (erased['after_read'] and stamp is stamps[0]))

    checked = correction_request.check_correction

    def erased_after_the_read(*args, **kwargs):
        # The last step between the read and the write.
        erased['after_read'] = True
        return checked(*args, **kwargs)

    def refuse(*_args, **_kwargs):
        raise correction_request.CorrectionRefused('not_found', f'memory record {target.id!r} not found.')

    monkeypatch.setattr(correction_request, 'check_correction', erased_after_the_read)
    monkeypatch.setattr(correction_request, 'apply_correction', refuse)

    code, out = _run(capsys, _args(target.id[:12], retire=True))

    error = json.loads(out)
    assert code == exit_codes.FAILED and 'no longer available' in error['error']
    assert target.id not in out


def test_one_memory_named_by_two_prefixes_is_refused_before_anything_applies(store, capsys):
    first = store.remember('The cache holds 256 entries.').record
    second = store.remember('The cache size is 256 entries.').record

    code, out = _run(capsys, _args(first.id[:12], first.id, second.id,
                                   merge='The cache holds 256 entries in total.'))

    error = json.loads(out)
    assert code == exit_codes.FAILED and error['code'] == 'correct.invalid_request'
    assert 'names the same memory' in error['error']
    assert store.get(first.id).is_current and store.get(second.id).is_current


def test_rerunning_a_committed_correction_reports_its_result_without_asking_again(store, capsys, monkeypatch):
    """A retired target leaves nothing to approve, so the rerun replays instead of prompting."""
    target = store.remember('The deploy runs on Fridays.').record
    first = json.loads(_run(capsys, _args(target.id, retire=True))[1])
    monkeypatch.setattr('daecore.term.prompts.confirm', lambda *_args, **_kwargs: pytest.fail('asked again'))

    code, out = _run(capsys, _args(target.id, retire=True, yes=False, json_mode=False))

    assert code == exit_codes.OK and first['correction_id'] in out


def test_a_correction_the_shared_checks_refuse_is_refused_before_the_prompt(store, capsys, monkeypatch):
    target = store.remember('The service listens on port 3001.').record
    monkeypatch.setattr('daecore.term.prompts.confirm', lambda *_args, **_kwargs: pytest.fail('asked first'))

    code, out = _run(capsys, _args(target.id, replace='The service listens on port 3001.', yes=False,
                                   json_mode=False))

    assert code == exit_codes.FAILED and 'identical' in out
    assert store.get(target.id).is_current


def test_a_refusal_inside_the_review_ends_the_correction_not_cancelled(store, capsys):
    """A refusal is told on its row, and the verdict says the correction did not finish; it is never
    mistaken for a no."""
    from tests.term.shape import closing_verdicts

    store.remember('The service listens on port 3001.')

    code, out = _run(capsys, _args('mem_' + '0' * 64, retire=True, json_mode=False))

    assert code == exit_codes.FAILED and '✗ Correction refused' in out
    assert closing_verdicts(out) == ['Correction did not finish — Nothing was corrected']
    assert 'Cancelled' not in out
